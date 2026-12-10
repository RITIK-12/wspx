"""The engine installer: what it detects, which build it picks for each platform, and the
environments it builds and finds (commands are recorded, never run)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from wspx import engines
from wspx.engines import Build, Machine, choose, detect, find_python, install, installed
from wspx.errors import WspxError


def names(machine: Machine) -> list[str]:
    return [b.folder for b in choose(machine).builds]


class TestChoose:
    def test_linux_nvidia_cuda13(self) -> None:
        m = Machine("linux", "x86_64", gpu="nvidia", cuda=(13, 0), compute=(9, 0), glibc=(2, 39))
        assert names(m) == ["vllm-cuda", "vllm-omni-cuda"]
        cuda = choose(m).builds[0]
        assert f"vllm=={engines.VLLM}" in cuda.packages
        assert cuda.after == ("vllm", "download-kernels")
        omni = choose(m).builds[1]
        assert f"vllm=={engines.OMNI}" in omni.packages  # Omni needs its own vLLM minor
        assert f"vllm-omni=={engines.OMNI}" in omni.packages

    def test_linux_nvidia_cuda12_gets_the_last_cuda12_release(self) -> None:
        m = Machine("linux", "x86_64", gpu="nvidia", cuda=(12, 8), compute=(8, 9))
        choice = choose(m)
        assert names(m) == ["vllm-cuda12"]
        assert f"vllm=={engines.VLLM_CUDA12}" in choice.builds[0].packages
        assert any("CUDA 13 driver" in n for n in choice.notes)

    def test_old_nvidia_gpus_get_no_omni(self) -> None:
        m = Machine("linux", "x86_64", gpu="nvidia", cuda=(13, 0), compute=(7, 0))
        assert names(m) == ["vllm-cuda"]
        assert any("compute capability 7.5" in n for n in choose(m).notes)

    def test_linux_amd(self) -> None:
        mi300 = Machine("linux", "x86_64", gpu="amd", rocm_arch="gfx942", glibc=(2, 35))
        assert names(mi300) == ["vllm-rocm", "vllm-omni-rocm"]
        assert choose(mi300).builds[0].python == "3.14"
        other = Machine("linux", "x86_64", gpu="amd", rocm_arch="gfx1100", glibc=(2, 39))
        assert names(other) == ["vllm-rocm"]
        old = Machine("linux", "x86_64", gpu="amd", rocm_arch="gfx942", glibc=(2, 31))
        assert names(old) == []

    def test_linux_cpu_wheel_from_the_release(self) -> None:
        m = Machine("linux", "arm64", glibc=(2, 39))
        (build,) = choose(m).builds
        assert build.folder == "vllm-cpu"
        assert build.packages[0].endswith("manylinux_2_39_aarch64.whl")
        assert "%2Bcpu" in build.packages[0]
        assert names(Machine("linux", "x86_64", glibc=(2, 35))) == []

    def test_apple_silicon(self) -> None:
        m = Machine("darwin", "arm64", "15.3", gpu="apple")
        (build,) = choose(m).builds
        assert build.folder == "vllm-metal"
        assert build.script == engines.METAL_INSTALLER
        assert any("no macOS build" in n for n in choose(m).notes)
        assert names(Machine("darwin", "arm64", "14.6", gpu="apple")) == []
        assert names(Machine("darwin", "x86_64", "15.0")) == []

    def test_windows_points_at_wsl2(self) -> None:
        m = Machine("windows", "x86_64", gpu="nvidia", cuda=(13, 0), compute=(9, 0))
        assert names(m) == []
        assert "WSL2" in choose(m).notes[0]
        inside = Machine("linux", "x86_64", wsl=True, gpu="nvidia", cuda=(13, 0), compute=(9, 0))
        assert names(inside) == ["vllm-cuda", "vllm-omni-cuda"]


class Fake:
    """``subprocess.run`` for the detector and the installer: answers by command."""

    def __init__(self, answers: dict[str, tuple[int, str]] | None = None) -> None:
        self.answers = answers or {}
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        for key, (code, out) in self.answers.items():
            if key in " ".join(argv):
                return subprocess.CompletedProcess(argv, code, out, "boom" if code else "")
        return subprocess.CompletedProcess(argv, 0, "", "")


class TestDetect:
    def test_nvidia(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(engines.platform, "system", lambda: "Linux")
        monkeypatch.setattr(engines.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(engines.platform, "release", lambda: "6.8.0-1015-gcp")
        monkeypatch.setattr(engines.platform, "libc_ver", lambda: ("glibc", "2.39"))
        fake = Fake(
            {
                "--query-gpu": (0, "NVIDIA H100 80GB HBM3, 9.0\n"),
                "nvidia-smi": (
                    0,
                    "| NVIDIA-SMI 580.95  Driver Version: 580.95  CUDA Version: 13.0 |",
                ),
            }
        )
        m = detect(fake)
        assert (m.gpu, m.gpu_name, m.compute, m.cuda, m.glibc) == (
            "nvidia",
            "NVIDIA H100 80GB HBM3",
            (9, 0),
            (13, 0),
            (2, 39),
        )
        assert not m.wsl

    def test_amd_inside_wsl(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(engines.platform, "system", lambda: "Linux")
        monkeypatch.setattr(engines.platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(engines.platform, "release", lambda: "5.15.167.4-microsoft-standard")
        monkeypatch.setattr(engines.platform, "libc_ver", lambda: ("glibc", "2.35"))
        fake = Fake(
            {
                "nvidia-smi": (127, ""),
                "rocminfo": (0, "  Name: gfx942\n  Marketing Name: AMD Instinct MI300X\n"),
            }
        )
        m = detect(fake)
        assert (m.gpu, m.rocm_arch, m.gpu_name, m.wsl) == (
            "amd",
            "gfx942",
            "AMD Instinct MI300X",
            True,
        )

    def test_mac(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(engines.platform, "system", lambda: "Darwin")
        monkeypatch.setattr(engines.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(engines.platform, "mac_ver", lambda: ("15.4", ("", "", ""), "arm64"))
        m = detect(Fake({"sysctl": (0, "Apple M3 Max\n")}))
        assert (m.system, m.gpu, m.gpu_name, m.release) == (
            "darwin",
            "apple",
            "Apple M3 Max",
            "15.4",
        )

    def test_missing_tools_mean_no_gpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(engines.platform, "system", lambda: "Linux")

        def missing(argv: list[str], **_: Any) -> Any:
            raise FileNotFoundError(argv[0])

        assert detect(missing).gpu == "none"


class TestInstall:
    @pytest.fixture(autouse=True)
    def _uv(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(engines.shutil, "which", lambda name: f"/usr/bin/{name}")
        monkeypatch.delenv("WSPX_VLLM_PYTHON", raising=False)

    def test_builds_checks_and_records_an_environment(self, tmp_path: Path) -> None:
        build = Build(
            "vllm",
            "cuda",
            "3.12",
            ("vllm==0.35.0", "--torch-backend=auto"),
            approx_gb=5,
            after=("vllm", "download-kernels"),
        )
        fake = Fake({"import vllm": (0, "0.35.0")})
        result = install(build, root=tmp_path, run=fake, log=lambda _: None)
        venv = tmp_path / "vllm-cuda"
        assert result.verified
        assert result.version == "0.35.0"
        assert fake.calls[0][:3] == ["/usr/bin/uv", "venv", str(venv)]
        assert fake.calls[0][3:] == ["--python", "3.12", "--seed"]
        assert fake.calls[1][:4] == ["/usr/bin/uv", "pip", "install", "--python"]
        assert fake.calls[1][-2:] == ["vllm==0.35.0", "--torch-backend=auto"]
        assert fake.calls[2] == [str(venv / "bin" / "vllm"), "download-kernels"]
        record = json.loads((venv / "engine.json").read_text())
        assert record["verified"] is True
        assert record["engine"] == "vllm"
        assert [e.path for e in installed(tmp_path)] == [venv]

    def test_a_failed_check_is_recorded_not_used(self, tmp_path: Path) -> None:
        build = Build("vllm", "cpu", "3.12", ("vllm.whl",), approx_gb=1)
        result = install(
            build, root=tmp_path, run=Fake({"import vllm": (1, "")}), log=lambda _: None
        )
        assert not result.verified
        assert "import vllm failed" in result.error
        assert find_python("vllm", root=tmp_path) in (None, engines.CLOUD_PYTHON)

    def test_a_failed_step_is_recorded(self, tmp_path: Path) -> None:
        build = Build("vllm", "cuda", "3.12", ("vllm",), approx_gb=5)
        result = install(
            build, root=tmp_path, run=Fake({"pip install": (1, "")}), log=lambda _: None
        )
        assert not result.verified
        assert "exited with 1" in result.error

    def test_metal_runs_its_own_installer_into_our_folder(self, tmp_path: Path) -> None:
        build = Build(
            "vllm", "metal", "3.12", script="https://example.test/install.sh", approx_gb=1.5
        )
        fake = Fake({"import vllm": (0, "0.35.0")})
        envs: list[dict[str, str]] = []
        real = fake.__call__

        def run(argv: list[str], **kw: Any) -> Any:
            envs.append(kw.get("env") or {})
            return real(argv, **kw)

        result = install(
            build, root=tmp_path, run=run, log=lambda _: None, fetch=lambda url: b"echo hi"
        )
        assert result.verified
        assert fake.calls[0][0] == "bash"
        assert envs[0]["VLLM_METAL_VENV"] == str(tmp_path / "vllm-metal")
        assert not list(tmp_path.glob(".*install.sh"))  # the script is not left behind

    def test_find_python_order(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        build = Build("vllm", "cuda", "3.12", ("vllm",), approx_gb=5)
        install(build, root=tmp_path, run=Fake({"import vllm": (0, "0.35.0")}), log=lambda _: None)
        python = engines.python_of(tmp_path / "vllm-cuda")
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("")
        assert find_python("vllm", root=tmp_path) == str(python)
        monkeypatch.setenv("WSPX_VLLM_PYTHON", "/elsewhere/python")
        assert find_python("vllm", root=tmp_path) == "/elsewhere/python"
        assert find_python("vllm-omni", root=tmp_path) is None

    def test_no_uv_is_a_clear_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(engines.shutil, "which", lambda name: None)
        with pytest.raises(WspxError, match="needs uv"):
            install(Build("vllm", "cpu", "3.12"), root=tmp_path, run=Fake())

    def test_remove(self, tmp_path: Path) -> None:
        install(
            Build("vllm", "cpu", "3.12", ("x",)),
            root=tmp_path,
            run=Fake({"import": (0, "1")}),
            log=lambda _: None,
        )
        engines.remove("vllm-cpu", root=tmp_path)
        assert not (tmp_path / "vllm-cpu").exists()
        with pytest.raises(WspxError, match="no engine environment"):
            engines.remove("vllm-cpu", root=tmp_path)


def test_the_cli_lists_this_machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import re

    from typer.testing import CliRunner

    from wspx.cli.main import app

    monkeypatch.setenv("WSPX_HOME", str(tmp_path))
    out = CliRunner().invoke(app, ["engines", "list"])
    assert out.exit_code == 0, out.output
    text = re.sub(r"\x1b\[[0-9;]*m", "", out.output)
    assert text.startswith("machine: ")
    assert "installed: none" in text
