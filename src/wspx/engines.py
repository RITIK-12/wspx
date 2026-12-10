"""The engine installer: the vLLM build that fits this machine, in an environment wspx owns.

``pip install wspx`` never downloads vLLM: its PyPI wheels are Linux and CUDA only, and a
wheel cannot run install steps. ``wspx engines install`` (and ``wspx up`` on first start)
detects the machine and builds, in the data folder's ``engines/<engine>-<build>``:

=========================  ==============================================================
Linux, NVIDIA (CUDA 13)    vLLM from PyPI (``--torch-backend=auto``)
Linux, NVIDIA (CUDA 12)    vLLM 0.32.0, the last release with CUDA 12.9 wheels
Linux, AMD                 vLLM's ROCm wheels (Python 3.14, glibc 2.35 or newer)
Linux, no GPU              vLLM's CPU wheel from its GitHub release (glibc 2.39 or newer)
macOS 15+, Apple silicon   vLLM's macOS wheel and vLLM-Metal, by vLLM-Metal's own installer
Windows                    none natively: inside WSL2 it is the Linux row
=========================  ==============================================================

vLLM-Omni (image and video generation) is added in its own environment where it runs:
Linux with an NVIDIA GPU of compute capability 7.5 or newer and a CUDA 13 driver, or an AMD
GPU (validated on gfx942). Each release pins the versions below, as the cloud image pins its
build. vLLM pins its own torch and transformers, which clash with the lab's, so neither
engine ever goes into the lab's environment.

Nothing here imports torch: the CLI runs it.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, asdict, dataclass, field
from pathlib import Path
from typing import Any

from wspx.errors import WspxError
from wspx.paths import engines_dir

VLLM = "0.35.0"
VLLM_CUDA12 = "0.32.0"
"""The last vLLM with CUDA 12.9 wheels; later releases need a driver that supports CUDA 13."""
OMNI = "0.34.0"
"""vLLM-Omni, which needs the vLLM runtime of the same minor version."""
OMNI_ROCM = "0.30.0"
OMNI_ROCM_VLLM = "0.30.0+rocm723"
RELEASES = "https://github.com/vllm-project/vllm/releases/download"
METAL_INSTALLER = "https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh"
CLOUD_PYTHON = "/opt/vllm/bin/python"
"""Where the cloud's vLLM lab image keeps its vLLM."""
CLOUD_OMNI_PYTHON = "/opt/vllm-omni/bin/python"
"""And its vLLM-Omni, where that installed."""
MANIFEST = "engine.json"
OMNI_MIN_COMPUTE = (7, 5)
OMNI_ROCM_ARCHS = ("gfx942",)
ENV_PYTHON = {"vllm": "WSPX_VLLM_PYTHON", "vllm-omni": "WSPX_VLLM_OMNI_PYTHON"}
IMPORTS = {"vllm": "vllm", "vllm-omni": "vllm_omni"}

Runner = Callable[..., Any]


@dataclass(frozen=True)
class Machine:
    """What the installer needs to know about this machine."""

    system: str
    """``linux``, ``darwin`` or ``windows``."""
    arch: str
    """``x86_64`` or ``arm64`` (``aarch64`` is reported as ``arm64``)."""
    release: str = ""
    """macOS's version, or the kernel's."""
    wsl: bool = False
    glibc: tuple[int, int] | None = None
    gpu: str = "none"
    """``nvidia``, ``amd``, ``apple`` or ``none``."""
    gpu_name: str = ""
    cuda: tuple[int, int] | None = None
    """The newest CUDA the NVIDIA driver supports."""
    compute: tuple[int, int] | None = None
    """The NVIDIA GPU's compute capability."""
    rocm_arch: str = ""
    """The AMD GPU's architecture, such as ``gfx942``."""

    def describe(self) -> str:
        where = {"darwin": "macOS", "linux": "Linux", "windows": "Windows"}.get(
            self.system, self.system
        )
        parts = [f"{where} {self.release}".strip() + f" ({self.arch})"]
        if self.wsl:
            parts.append("inside WSL2")
        if self.gpu == "nvidia":
            extra = []
            if self.compute:
                extra.append(f"compute {self.compute[0]}.{self.compute[1]}")
            if self.cuda:
                extra.append(f"driver supports CUDA {self.cuda[0]}.{self.cuda[1]}")
            parts.append(f"NVIDIA {self.gpu_name}".strip() + (f" ({', '.join(extra)})"))
        elif self.gpu == "amd":
            parts.append(f"AMD {self.gpu_name or self.rocm_arch}".strip())
        elif self.gpu == "apple":
            parts.append(f"Apple GPU {self.gpu_name}".strip())
        else:
            parts.append("no GPU")
        return ", ".join(parts)


@dataclass(frozen=True)
class Build:
    engine: str
    """``vllm`` or ``vllm-omni``."""
    name: str
    """``cuda``, ``cuda12``, ``rocm``, ``metal`` or ``cpu``."""
    python: str
    """The Python version its environment gets."""
    packages: tuple[str, ...] = ()
    """What ``uv pip install`` installs, with its own options."""
    _: KW_ONLY
    script: str = ""
    """An installer script run instead (vLLM-Metal's)."""
    approx_gb: float = 0.0
    """About how much it downloads, PyTorch included."""
    after: tuple[str, ...] = ()
    """A command run with the environment's bin folder first on PATH, once installed."""

    @property
    def folder(self) -> str:
        return f"{self.engine}-{self.name}"

    def describe(self) -> str:
        return f"{self.engine} ({self.name}), about {self.approx_gb:g} GB"


@dataclass
class Choice:
    builds: list[Build] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    """Why an engine is not installed here, and what generates instead."""


def choose(machine: Machine) -> Choice:
    """The builds that fit ``machine``, by the table in this module's docstring."""
    out = Choice()
    m = machine
    if m.system == "windows":
        out.notes.append(
            "vLLM does not run natively on Windows: run wspx inside WSL2 to get vLLM "
            "(`wsl --install`, then install wspx there); transformers and Diffusers "
            "generate here instead"
        )
        return out
    if m.system == "darwin":
        major = _major(m.release)
        if m.arch != "arm64":
            out.notes.append(
                "vLLM-Metal needs Apple silicon; on an Intel Mac transformers generates"
            )
        elif major is not None and major < 15:
            out.notes.append(
                f"vLLM-Metal needs macOS 15 or newer (this is {m.release}); "
                "transformers generates until macOS is updated"
            )
        else:
            out.builds.append(Build("vllm", "metal", "3.12", script=METAL_INSTALLER, approx_gb=1.5))
        out.notes.append(
            "vLLM-Omni has no macOS build: diffusion models render with Diffusers on the GPU"
        )
        return out
    if m.system != "linux":
        out.notes.append(f"no vLLM build for {m.system}; transformers generates")
        return out
    if m.gpu == "nvidia":
        cuda13 = m.cuda is not None and m.cuda >= (13, 0)
        if cuda13:
            out.builds.append(
                Build(
                    "vllm",
                    "cuda",
                    "3.12",
                    (f"vllm=={VLLM}", "--torch-backend=auto"),
                    approx_gb=5,
                    after=("vllm", "download-kernels"),
                )
            )
        else:
            out.builds.append(
                Build(
                    "vllm",
                    "cuda12",
                    "3.12",
                    (
                        f"vllm=={VLLM_CUDA12}",
                        "--extra-index-url",
                        f"https://wheels.vllm.ai/{VLLM_CUDA12}/cu129",
                        "--torch-backend=cu129",
                    ),
                    approx_gb=5,
                )
            )
            out.notes.append(
                f"the driver supports CUDA {_version(m.cuda)}: vLLM {VLLM_CUDA12} is the last "
                f"release for it; update the driver for CUDA 13 to get vLLM {VLLM}"
            )
        if m.compute is not None and m.compute < OMNI_MIN_COMPUTE:
            out.notes.append(
                f"vLLM-Omni needs compute capability 7.5 or newer (this GPU has "
                f"{_version(m.compute)}): diffusion models render with Diffusers"
            )
        elif not cuda13:
            out.notes.append(
                f"vLLM-Omni {OMNI} needs a CUDA 13 driver: diffusion models render with "
                "Diffusers until the driver is updated"
            )
        else:
            out.builds.append(
                Build(
                    "vllm-omni",
                    "cuda",
                    "3.12",
                    (f"vllm=={OMNI}", f"vllm-omni=={OMNI}", "--torch-backend=cu130"),
                    approx_gb=6,
                )
            )
        return out
    if m.gpu == "amd":
        if m.glibc is not None and m.glibc < (2, 35):
            out.notes.append(
                f"vLLM's ROCm wheels need glibc 2.35 or newer (this has {_version(m.glibc)}); "
                "transformers generates"
            )
            return out
        out.builds.append(
            Build(
                "vllm",
                "rocm",
                "3.14",
                ("vllm", "--extra-index-url", "https://wheels.vllm.ai/rocm/"),
                approx_gb=8,
            )
        )
        if m.rocm_arch in OMNI_ROCM_ARCHS:
            out.builds.append(
                Build(
                    "vllm-omni",
                    "rocm",
                    "3.12",
                    (
                        f"vllm=={OMNI_ROCM_VLLM}",
                        f"vllm-omni=={OMNI_ROCM}",
                        "--extra-index-url",
                        "https://wheels.vllm.ai/rocm/0.30.0/rocm723",
                    ),
                    approx_gb=8,
                )
            )
        else:
            out.notes.append(
                f"vLLM-Omni is validated on {', '.join(OMNI_ROCM_ARCHS)} only (this GPU is "
                f"{m.rocm_arch or 'unknown'}): diffusion models render with Diffusers"
            )
        return out
    if m.gpu == "none":
        if m.glibc is not None and m.glibc < (2, 39):
            out.notes.append(
                f"vLLM {VLLM}'s CPU wheel needs glibc 2.39 or newer (this has "
                f"{_version(m.glibc)}); transformers generates"
            )
        else:
            arch = "aarch64" if m.arch == "arm64" else "x86_64"
            wheel = f"{RELEASES}/v{VLLM}/vllm-{VLLM}%2Bcpu-cp38-abi3-manylinux_2_39_{arch}.whl"
            out.builds.append(
                Build("vllm", "cpu", "3.12", (wheel, "--torch-backend=cpu"), approx_gb=1.5)
            )
        out.notes.append("vLLM-Omni needs a GPU: diffusion models render with Diffusers")
        return out
    out.notes.append(f"vLLM has no build for this GPU ({m.gpu_name}); transformers generates")
    return out


# ---------------------------------------------------------------------------- detection


def detect(run: Runner = subprocess.run) -> Machine:
    """This machine: its OS, CPU architecture, GPU and driver."""
    system = {"Darwin": "darwin", "Windows": "windows", "Linux": "linux"}.get(
        platform.system(), platform.system().lower()
    )
    arch = platform.machine().lower()
    arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(arch, arch)
    if system == "darwin":
        release = platform.mac_ver()[0]
        chip = _out(run, ["sysctl", "-n", "machdep.cpu.brand_string"])
        gpu = "apple" if arch == "arm64" else "none"
        return Machine(system, arch, release, gpu=gpu, gpu_name=chip.strip())
    release = platform.release()
    wsl = system == "linux" and "microsoft" in release.lower()
    glibc = None
    if system == "linux":
        name, version = platform.libc_ver()
        if name == "glibc" and version:
            glibc = _pair(version)
    found = _nvidia(run)
    if found is not None:
        name, compute, cuda = found
        return Machine(system, arch, release, wsl, glibc, "nvidia", name, cuda, compute)
    rocm = _amd(run)
    if rocm is not None:
        return Machine(system, arch, release, wsl, glibc, "amd", rocm[1], rocm_arch=rocm[0])
    return Machine(system, arch, release, wsl, glibc)


def _out(run: Runner, argv: Sequence[str]) -> str:
    try:
        done = run(list(argv), capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return str(done.stdout or "") if done.returncode == 0 else ""


def _nvidia(run: Runner) -> tuple[str, tuple[int, int] | None, tuple[int, int] | None] | None:
    query = _out(run, ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"])
    if not query.strip():
        return None
    first = query.strip().splitlines()[0]
    name, _, cap = first.rpartition(",")
    banner = _out(run, ["nvidia-smi"])
    cuda = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", banner)
    return (
        name.strip(),
        _pair(cap.strip()),
        (int(cuda.group(1)), int(cuda.group(2))) if cuda else None,
    )


def _amd(run: Runner) -> tuple[str, str] | None:
    info = _out(run, ["rocminfo"])
    arch = re.search(r"\b(gfx[0-9a-f]+)\b", info)
    if not arch:
        return None
    name = re.search(r"Marketing Name:\s*(.+)", info)
    return arch.group(1), (name.group(1).strip() if name else "")


def _pair(text: str) -> tuple[int, int] | None:
    found = re.match(r"(\d+)\.(\d+)", text)
    return (int(found.group(1)), int(found.group(2))) if found else None


def _major(text: str) -> int | None:
    found = re.match(r"(\d+)", text)
    return int(found.group(1)) if found else None


def _version(pair: tuple[int, int] | None) -> str:
    return f"{pair[0]}.{pair[1]}" if pair else "unknown"


# ---------------------------------------------------------------------------- environments


@dataclass
class Installed:
    """An environment the installer built, from its manifest."""

    engine: str
    build: str
    path: Path
    python: str
    version: str = ""
    verified: bool = False
    error: str = ""
    installed_at: float = 0.0

    def describe(self) -> str:
        state = "ready" if self.verified else f"failed its check ({self.error[:120]})"
        version = f" {self.version}" if self.version else ""
        return f"{self.engine}{version} ({self.build}) · {state} · {self.path}"


def python_of(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def installed(root: Path | None = None) -> list[Installed]:
    """Every environment the installer built, newest first."""
    root = root or engines_dir()
    out = []
    for manifest in sorted(root.glob(f"*/{MANIFEST}")):
        with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
            data = json.loads(manifest.read_text())
            out.append(
                Installed(
                    engine=data["engine"],
                    build=data["build"],
                    path=manifest.parent,
                    python=data["python"],
                    version=data.get("version", ""),
                    verified=bool(data.get("verified")),
                    error=data.get("error", ""),
                    installed_at=float(data.get("installed_at", 0)),
                )
            )
    return sorted(out, key=lambda e: -e.installed_at)


def find_python(engine: str = "vllm", *, root: Path | None = None) -> str | None:
    """The Python that runs ``engine``: ``WSPX_VLLM_PYTHON`` (or ``WSPX_VLLM_OMNI_PYTHON``),
    else an environment the installer built and checked, else the cloud image's."""
    override = os.environ.get(ENV_PYTHON[engine])
    if override:
        return override
    for env in installed(root):
        if env.engine == engine and env.verified and Path(env.python).exists():
            return env.python
    cloud = {"vllm": CLOUD_PYTHON, "vllm-omni": CLOUD_OMNI_PYTHON}[engine]
    if Path(cloud).exists():
        return cloud
    return None


def install(
    build: Build,
    *,
    root: Path | None = None,
    run: Runner = subprocess.run,
    log: Callable[[str], None] = print,
    fetch: Callable[[str], bytes] | None = None,
) -> Installed:
    """Build ``build``'s environment (replacing one there), then check it."""
    uv = shutil.which("uv")
    if uv is None:
        raise WspxError(
            "the engine installer needs uv (https://docs.astral.sh/uv/getting-started/"
            "installation/): it fetches the Python version vLLM needs"
        )
    root = root or engines_dir()
    venv = root / build.folder
    if venv.exists():
        shutil.rmtree(venv)
    venv.parent.mkdir(parents=True, exist_ok=True)
    python = python_of(venv)
    env = {**os.environ, "VIRTUAL_ENV": str(venv)}
    error = ""
    try:
        if build.script:
            script = venv.parent / f".{build.folder}-install.sh"
            script.write_bytes((fetch or _fetch)(build.script))
            log(f"running {build.script} into {venv}")
            _step(
                run,
                ["bash", str(script)],
                {**env, "VLLM_METAL_VENV": str(venv), "VLLM_METAL_PYTHON": build.python},
            )
            script.unlink(missing_ok=True)
        else:
            log(f"creating {venv} (Python {build.python})")
            _step(run, [uv, "venv", str(venv), "--python", build.python, "--seed"], env)
            log(f"installing {' '.join(build.packages)}")
            _step(run, [uv, "pip", "install", "--python", str(python), *build.packages], env)
        if build.after:
            bindir = python.parent
            _step(
                run,
                [str(bindir / build.after[0]), *build.after[1:]],
                {**env, "PATH": f"{bindir}{os.pathsep}{env.get('PATH', '')}"},
            )
    except WspxError as exc:
        error = str(exc)
    version = ""
    if not error:
        version, error = check(build.engine, str(python), run=run)
    result = Installed(
        engine=build.engine,
        build=build.name,
        path=venv,
        python=str(python),
        version=version,
        verified=not error,
        error=error,
        installed_at=time.time(),
    )
    venv.mkdir(parents=True, exist_ok=True)
    record = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(result).items()}
    (venv / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    return result


def check(engine: str, python: str, *, run: Runner = subprocess.run) -> tuple[str, str]:
    """``(version, "")`` when ``engine`` imports in ``python``, else ``("", why)``. Whether
    edits reach it is checked when a lab starts it (E111), which falls back to transformers
    with the reason when they do not."""
    module = IMPORTS[engine]
    code = f"import {module}, sys; sys.stdout.write(getattr({module}, '__version__', '?'))"
    try:
        done = run([python, "-c", code], capture_output=True, text=True, timeout=600, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return "", f"{python} did not run: {exc}"
    if done.returncode != 0:
        tail = (done.stderr or "").strip().splitlines()[-1:] or ["no output"]
        return "", f"import {module} failed: {tail[0][:300]}"
    return str(done.stdout).strip(), ""


def remove(name: str, *, root: Path | None = None) -> Path:
    """Delete one environment the installer built, by folder name (``vllm-cuda``)."""
    root = root or engines_dir()
    target = root / name
    if not (target / MANIFEST).is_file():
        known = ", ".join(e.path.name for e in installed(root)) or "none"
        raise WspxError(f"no engine environment {name!r} (installed: {known})")
    shutil.rmtree(target)
    return target


def _step(run: Runner, argv: list[str], env: dict[str, str]) -> None:
    try:
        done = run(argv, env=env, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise WspxError(f"{argv[0]} did not run: {exc}") from exc
    if getattr(done, "returncode", 0) != 0:
        raise WspxError(f"`{' '.join(argv[:4])} …` exited with {done.returncode}")


def _fetch(url: str) -> bytes:
    import httpx

    response = httpx.get(url, follow_redirects=True, timeout=60)
    response.raise_for_status()
    return response.content
