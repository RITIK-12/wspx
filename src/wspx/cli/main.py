"""``wspx``: deploy, start sessions, call tools, set limits and stop everything."""

from __future__ import annotations

import json
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Annotated, Any

import typer

from wspx import __version__
from wspx.cli import config as cli_config
from wspx.cli.client import Control
from wspx.config import CONFIG_FILENAME, find_config
from wspx.errors import WspxError

app = typer.Typer(
    name="wspx",
    no_args_is_help=True,
    add_completion=False,
    help="Grep, edit, check, test and version-control model weights.",
)
keys_app = typer.Typer(
    help="Provider keys, stored as Modal secrets (never on local disk).", no_args_is_help=True
)
limits_app = typer.Typer(
    help="Optional spend, rate and compute limits. None are set by default.",
    invoke_without_command=True,
)
hook_app = typer.Typer(help="Hook adapters for external agents.", no_args_is_help=True)
evals_app = typer.Typer(
    help="Suite labels kept outside the lab, and results from scorers.", no_args_is_help=True
)
labels_app = typer.Typer(
    help="Labels the control plane holds (the lab never sees them).", no_args_is_help=True
)
evals_app.add_typer(labels_app, name="labels")
export_app = typer.Typer(
    help="Export the working tree or a commit (outside the lab), and download exports.",
    invoke_without_command=True,
)
sessions_app = typer.Typer(
    help="This project's sessions, and their full records.", invoke_without_command=True
)
app.add_typer(sessions_app, name="sessions")
app.add_typer(evals_app, name="evals")
app.add_typer(export_app, name="export")
app.add_typer(keys_app, name="keys")
app.add_typer(limits_app, name="limits")
app.add_typer(hook_app, name="hook")
engines_app = typer.Typer(
    help="The vLLM build that fits this machine, installed where wspx keeps its data.",
    no_args_is_help=True,
)
app.add_typer(engines_app, name="engines")
media_app = typer.Typer(help="Renders and files tools returned.", no_args_is_help=True)
app.add_typer(media_app, name="media")

Session = Annotated[
    str | None, typer.Option("--session", "-s", help="Session id (default: the last one used).")
]


def _control() -> Control:
    cfg = cli_config.require(cli_config.load())
    return Control(cfg.url, cfg.token)


def _project_root() -> str:
    """The enclosing project's root ("" outside any project); each has its own current session."""
    found = find_config()
    return str(found.parent) if found else ""


def _session(value: str | None) -> str:
    cfg = cli_config.load()
    root = _project_root()
    sid = value or cfg.current(root)
    if not sid:
        raise typer.BadParameter("no session: pass --session or start one with `wspx new`")
    if value and value != cfg.current(root):
        cfg.set_current(root, value)
        cli_config.save(cfg)
    return sid


def _fail(exc: Exception) -> None:
    typer.secho(f"error: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


def _tool(session: str | None, name: str, args: dict[str, Any]) -> None:
    try:
        result = _control().tool(
            _session(session), name, {k: v for k, v in args.items() if v is not None}
        )
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(result.get("summary", ""))
    for item in result.get("attachments") or []:
        typer.echo(f"  {item.get('name') or 'attachment'}: `wspx media get {item['oid']}`")
    if not result.get("ok", True):
        raise typer.Exit(1)


RenderOpt = Annotated[
    str | None,
    typer.Option(
        "--render",
        help='Diffusion models: the render to probe, as JSON, e.g. \'{"image": "examples/1.png", '
        '"preset": "loop", "steps": "0-9"}\'.',
    ),
]


def _render_opt(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    try:
        found = json.loads(value)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"--render takes a JSON object ({exc})") from exc
    if not isinstance(found, dict):
        raise typer.BadParameter("--render takes a JSON object")
    return found


@app.callback(invoke_without_command=True)
def _main(
    version: Annotated[bool, typer.Option("--version", help="Print the version.")] = False,
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit


# ---------------------------------------------------------------------- account and deployment


@app.command()
def login() -> None:
    """Link your Modal account (Modal's token flow)."""
    raise typer.Exit(subprocess.call([sys.executable, "-m", "modal", "token", "new"]))


PROVIDERS = "anthropic, openai, google (or gemini) or hf"
ALIASES = {"gemini": "google"}
"""Other names a provider's key goes by."""
SPEND_CAPS = {
    "anthropic": "https://platform.claude.com/settings/limits",
    "openai": "https://platform.openai.com/settings/organization/limits",
    "google": "https://aistudio.google.com/spend",
}


def _reload_keys() -> str:
    """Make a running deployment pick up changed keys; says what happened."""
    cfg = cli_config.load()
    local = cfg.use == "local"
    if not (cfg.url and cfg.token):
        return "it is used once you run " + ("`wspx up`" if local else "`wspx deploy`")
    try:
        reloaded = Control(cfg.url, cfg.token).reload_keys()
    except WspxError:
        if local:
            return "wspx is not running here; it is used when you next run `wspx up`"
        return "the deployment did not answer; it takes effect on the next `wspx deploy`"
    return "active now" if reloaded else "it takes effect when the gateway restarts"


LOCAL_NAMES = {"hf": "hf-router"}
"""The local keychain's name for a provider, where it differs."""


def _local_target() -> bool:
    return cli_config.load().use == "local"


def _keys_set_local(provider: str, url: str | None) -> None:
    from wspx import local_keys

    try:
        if provider.startswith("compat:"):
            name = provider.split(":", 1)[1]
            key = typer.prompt(
                f"{name} key (Enter for none)", default="", hide_input=True, show_default=False
            )
            where = local_keys.set_compat(name, url, key.strip() or None)
            typer.echo(
                f"saved the endpoint {name} at {where}; drive with "
                f"openai-compatible:{name}#<model>; {_reload_keys()}"
            )
            return
        if provider.startswith("mcp:"):
            raise WspxError("MCP servers' tokens are kept by the cloud deployment only")
        value = typer.prompt(f"{provider} key", hide_input=True).strip()
        if not value:
            raise WspxError("the key is empty")
        local_keys.set_key(LOCAL_NAMES.get(provider, provider), value)
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(f"stored the {provider} key in this machine's keychain; {_reload_keys()}")


@keys_app.command("set")
def keys_set(
    provider: Annotated[
        str, typer.Argument(help=PROVIDERS + "; locally also compat:<name> for an open model")
    ],
    url: Annotated[
        str | None,
        typer.Option(
            "--url",
            help="compat:<name>'s endpoint (default: the preset for ollama, lmstudio, "
            "llamacpp, vllm or sglang)",
        ),
    ] = None,
) -> None:
    """Store a provider key once; every session and project uses it: in your Modal account,
    or after `wspx use local` (or `wspx up`) in this machine's keychain."""
    provider = ALIASES.get(provider, provider)
    if _local_target():
        _keys_set_local(provider, url)
        return
    if provider.startswith("compat:"):
        _fail(WspxError("compat:<name> endpoints are for local mode: `wspx use local` first"))
        return
    from modal.exception import Error as ModalError

    from wspx.cloud.deploy import set_key

    if provider.startswith("mcp:"):  # a remote MCP server's token, for the control plane
        from wspx.cloud.deploy import set_mcp_token

        value = typer.prompt(f"{provider} token", hide_input=True)
        try:
            set_mcp_token(provider.split(":", 1)[1], value)
        except (ValueError, ModalError) as exc:
            _fail(exc)
        typer.echo(f"stored the token for MCP server {provider[4:]} in your Modal account")
        return
    value = typer.prompt(f"{provider} key", hide_input=True)
    try:
        set_key(provider, value)
    except (ValueError, subprocess.CalledProcessError, ModalError) as exc:
        _fail(exc)
    typer.echo(f"stored the {provider} key in your Modal account; {_reload_keys()}")
    if provider in SPEND_CAPS:
        typer.echo(f"tip: {provider} can also cap spend on its side: {SPEND_CAPS[provider]}")


@keys_app.command("rm")
def keys_rm(provider: Annotated[str, typer.Argument(help=PROVIDERS)]) -> None:
    """Remove a provider key."""
    provider = ALIASES.get(provider, provider)
    if _local_target():
        from wspx import local_keys

        try:
            if provider.startswith("compat:"):
                gone = local_keys.remove_compat(provider.split(":", 1)[1])
            else:
                gone = local_keys.remove_key(LOCAL_NAMES.get(provider, provider))
        except WspxError as exc:
            _fail(exc)
            return
        if gone:
            typer.echo(f"removed the {provider} key; {_reload_keys()}")
        else:
            typer.echo(f"no {provider} key is stored on this machine")
        return
    from modal.exception import Error as ModalError

    from wspx.cloud.deploy import remove_key

    try:
        if provider.startswith("mcp:"):
            from wspx.cloud.deploy import remove_mcp_token

            remove_mcp_token(provider.split(":", 1)[1])
        else:
            remove_key(provider)
    except (ValueError, subprocess.CalledProcessError, ModalError) as exc:
        _fail(exc)
    typer.echo(f"removed the {provider} key; {_reload_keys()}")


@keys_app.command("list")
def keys_list() -> None:
    """Which keys are set and whether each works (checked with a free API call)."""
    local = _local_target()
    try:
        keys = _control().keys()
    except WspxError as exc:
        if not local:
            _fail(exc)
            return
        from wspx import local_keys

        stored = local_keys.keys()
        keys = {
            p: {"set": p in stored, "ok": None, "detail": "wspx is not running"}
            for p in local_keys.PROVIDERS
        }
    names = {"hf-router": "hf"}
    for provider, state in keys.items():
        if not state.get("set"):
            status = "not set"
        elif state.get("ok"):
            status = "ok"
        elif state.get("ok") is None:
            status = f"set, not checked ({state.get('detail', '')})"
        else:
            status = f"rejected ({state.get('detail', '')})"
        typer.echo(f"{names.get(provider, provider):<10} {status}")
    if local:
        from wspx import local_keys

        for name, (where, key) in sorted(local_keys.compat().items()):
            typer.echo(f"compat:{name}  {where}" + ("  (with a key)" if key else ""))


@app.command()
def deploy(
    docker: Annotated[
        bool, typer.Option("--docker", help="Write a Docker Compose file instead.")
    ] = False,
) -> None:
    """Deploy wspx into your Modal account (or as Docker Compose on a GPU box)."""
    if docker:
        from wspx.cloud.compose import write_compose

        path = write_compose(Path.cwd())
        typer.echo(f"wrote {path}; start it with `docker compose up -d`")
        return
    from modal.exception import Error as ModalError

    from wspx.cloud.deploy import deploy as do_deploy

    try:
        result = do_deploy()
    except subprocess.CalledProcessError as exc:
        _fail(WspxError(exc.stderr or str(exc)))
        return
    except ModalError as exc:  # an image build failure's log is printed above this
        _fail(WspxError(f"deploy failed: {type(exc).__name__}: {exc}"))
        return
    cfg = cli_config.load()
    cli_config.set_cloud(cfg, result.control_url, result.api_token or None)
    path = cli_config.save(cfg)
    typer.echo(f"deployed: {result.control_url}\nconfig saved to {path}")
    if not cfg.token:
        typer.echo(
            "note: the API token was created by an earlier deploy; set WSPX_TOKEN if this machine lacks it"
        )


# ---------------------------------------------------------------------- sessions


@app.command()
def init(
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Hugging Face model id.")
    ] = None,
    driver: Annotated[
        str | None, typer.Option("--driver", "-d", help="e.g. anthropic:claude-opus-5-5")
    ] = None,
    gpu: Annotated[str | None, typer.Option("--gpu", help="e.g. L4, H100 or H100:8")] = None,
) -> None:
    """Make the current directory a wspx project (writes wspx.toml)."""
    path = Path.cwd() / CONFIG_FILENAME
    if path.exists():
        raise typer.BadParameter(f"{path} already exists")

    def entry(key: str, value: str | None, example: str) -> str:
        return f'{key} = "{value}"' if value else f'# {key} = "{example}"'

    path.write_text(
        "\n".join(
            [
                "[project]",
                f'name = "{Path.cwd().name}"',
                "",
                "[model]",
                entry("id", model, "Qwen/Qwen3-0.6B"),
                "",
                "[driver]",
                entry("model", driver, "anthropic:claude-opus-5-5"),
                "",
                "[lab]",
                entry("gpu", gpu, "L4"),
                "",
                "[tests]",
                'paths = ["wtests/"]',
                "",
            ]
        )
    )
    typer.echo(f'wrote {path}; start a session here with `wspx new "<task>"`')


@app.command()
def new(
    task: Annotated[
        str, typer.Argument(help="What the driver should do (omit for an interactive session).")
    ] = "",
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Hugging Face model id or path.")
    ] = None,
    driver: Annotated[
        str | None, typer.Option("--driver", "-d", help="e.g. anthropic:claude-opus-5-5")
    ] = None,
    effort: Annotated[
        str | None,
        typer.Option(
            "--effort",
            help="The driver's reasoning effort: minimal, low, medium, high, xhigh, max.",
        ),
    ] = None,
    gpu: Annotated[
        str | None, typer.Option("--gpu", help="e.g. L4, H100 or H100:8 (default: CPU)")
    ] = None,
    branch: Annotated[str | None, typer.Option("--branch")] = None,
    revision: Annotated[str | None, typer.Option("--revision")] = None,
    trust_remote_code: Annotated[bool, typer.Option("--trust-remote-code")] = False,
    deny_tool: Annotated[
        list[str] | None,
        typer.Option("--deny-tool", help="A tool the driver may not use (repeatable), e.g. run."),
    ] = None,
    max_gpu_time: Annotated[
        str | None,
        typer.Option("--max-gpu-time", help="GPU time for the session, load included, e.g. 100m."),
    ] = None,
    attach: Annotated[
        list[Path] | None,
        typer.Option("--attach", help="An image or file for the task (repeatable)."),
    ] = None,
    grace: Annotated[
        str | None,
        typer.Option("--grace", help="Release the GPU after this long idle, e.g. 5m."),
    ] = None,
    name: Annotated[str, typer.Option("--name", help="A name for the session.")] = "",
    experiment: Annotated[
        str,
        typer.Option("--experiment", help="The experiment it belongs to (the UI groups by it)."),
    ] = "",
    tag: Annotated[list[str] | None, typer.Option("--tag", help="A tag (repeatable).")] = None,
    hours: Annotated[
        float | None,
        typer.Option("--hours", help="The driver's wall-clock time: it is resumed until then."),
    ] = None,
) -> None:
    """Start a session. Inside a project, wspx.toml supplies the defaults and the lab gets its files."""
    from wspx.config import WspxConfig
    from wspx.project import Project

    try:
        project = Project.find()
        cfg = project.config if project else WspxConfig()
        model = model or cfg.model.id
        if not model:
            raise typer.BadParameter("pass --model, or set [model] id in wspx.toml (`wspx init`)")
        control = _control()
        snapshot = None
        if project:
            snapshot, chunks, sent = control.upload_files(project)
            if chunks:
                typer.echo(
                    f"uploaded {chunks} changed chunk(s), {sent / 2**20:.1f} MB; the rest is unchanged"
                )
        given = [control.upload(Path(f)) for f in attach or []]
        record = control.new(
            model=model,
            driver=driver or cfg.driver.model,
            task=task,
            gpu=gpu or cfg.lab.gpu,
            branch=branch,
            revision=revision or cfg.model.revision,
            dtype=cfg.model.dtype,
            trust_remote_code=trust_remote_code or cfg.model.trust_remote_code,
            engine=cfg.lab.engine,
            driver_images=cfg.driver.images,
            effort=effort or cfg.driver.effort,
            attachments=given,
            tools=[t.model_dump() for t in cfg.driver.tools],
            mcp=[m.model_dump() for m in cfg.driver.mcp],
            cpu=cfg.lab.cpu,
            memory=cfg.lab.memory,
            packages=cfg.lab.packages,
            grace_s=_duration(grace, "--grace") if grace else cfg.lab.grace,
            keep_warm=cfg.lab.keep_warm,
            project=project.name if project else "",
            snapshot=snapshot,
            tools_deny=sorted(set(deny_tool or []) | set(cfg.driver.deny_tools)),
            max_lab_s=(
                _duration(max_gpu_time, "--max-gpu-time") if max_gpu_time else cfg.lab.max_gpu_time
            ),
            name=name,
            experiment=experiment,
            tags=tag or [],
            hours=hours,
        )
    except WspxError as exc:
        _fail(exc)
        return
    state = cli_config.load()
    state.set_current(str(project.root) if project else "", record["id"])
    cli_config.save(state)
    where = f" in {project.name}" if project else ""
    driven = f" driven by {record['driver']}" if record.get("driver") else ""
    typer.echo(
        f"session {record['id']}{where} on {model}{driven}\n"
        "the lab is starting; `wspx open` to watch"
    )


@sessions_app.callback()
def sessions(
    ctx: typer.Context,
    all_: Annotated[bool, typer.Option("--all", help="Include other projects' sessions.")] = False,
) -> None:
    """List this project's sessions (or every session with --all)."""
    if ctx.invoked_subcommand is not None:
        return
    from wspx.project import Project

    try:
        rows = _control().sessions()
        project = None if all_ else Project.find()
    except WspxError as exc:
        _fail(exc)
        return
    if project is not None:
        rows = [r for r in rows if r.get("project") == project.name]
    current = cli_config.load().current(_project_root())
    for r in sorted(rows, key=lambda r: r.get("created", 0)):
        mark = "*" if r["id"] == current else " "
        label = r.get("name") or ""
        typer.echo(
            f"{mark} {r['id']}  {r['status']:<8} {r['tier']:<5} {r.get('project') or '-':<16} "
            f"{r['model']}  {r.get('driver') or ''}"
            + (f"  “{label}”" if label else "")
            + (f"  [{r['experiment']}]" if r.get("experiment") else "")
        )


@sessions_app.command("rename")
def sessions_rename(
    name: Annotated[str, typer.Argument(help="The new name.")],
    session: Session = None,
    experiment: Annotated[
        str | None, typer.Option("--experiment", help="The experiment it belongs to.")
    ] = None,
) -> None:
    """Name a session (and set its experiment)."""
    changes: dict[str, Any] = {"name": name}
    if experiment is not None:
        changes["experiment"] = experiment
    try:
        r = _control().update(_session(session), **changes)
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(f"{r['id']}: {r['name']}" + (f" · {r['experiment']}" if r.get("experiment") else ""))


@sessions_app.command("tag")
def sessions_tag(
    tags: Annotated[list[str], typer.Argument(help="Tags to add (or remove with --rm).")],
    session: Session = None,
    rm: Annotated[bool, typer.Option("--rm", help="Remove these tags.")] = False,
) -> None:
    """Tag a session."""
    try:
        control = _control()
        sid = _session(session)
        have = set(control.session(sid).get("tags") or [])
        have = have - set(tags) if rm else have | set(tags)
        r = control.update(sid, tags=sorted(have))
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(f"{r['id']}: {', '.join(r['tags']) or '(no tags)'}")


@sessions_app.command("continue")
def sessions_continue(
    session: Annotated[
        str | None, typer.Argument(help="Session id (default: the current one).")
    ] = None,
    start: Annotated[
        str | None,
        typer.Option("--from", help="Continue from this commit (on a branch of its own)."),
    ] = None,
    hours: Annotated[
        float | None,
        typer.Option(
            "--hours", help="More time: raises the GPU cap and sets the driver's deadline."
        ),
    ] = None,
    driver: Annotated[str | None, typer.Option("--driver", "-d", help="Another driver.")] = None,
    refresh: Annotated[
        bool, typer.Option("--refresh/--no-refresh", help="Upload the project's files again.")
    ] = True,
    task: Annotated[str | None, typer.Option("--task", help="A new task for the driver.")] = None,
) -> None:
    """Keep going in the same session: its commits, evals and traces stay one timeline, and
    the driver starts again with the previous run's final report."""
    from wspx.project import Project

    try:
        control = _control()
        sid = _session(session)
        snapshot = None
        project = Project.find() if refresh else None
        if project is not None:
            snapshot, chunks, sent = control.upload_files(project)
            if chunks:
                typer.echo(f"uploaded {chunks} changed chunk(s), {sent / 2**20:.1f} MB")
        out = control.action(
            sid,
            "continue",
            **{"from": start},
            hours=hours,
            driver=driver,
            snapshot=snapshot,
            task=task,
        )
    except WspxError as exc:
        _fail(exc)
        return
    r = out["session"]
    typer.echo(f"{r['id']} continues ({r['status']}), driven by {r.get('driver') or 'nobody'}")


@sessions_app.command("fork")
def sessions_fork(
    session: Annotated[
        str | None, typer.Argument(help="Session id (default: the current one).")
    ] = None,
    start: Annotated[str, typer.Option("--from", help="The commit the child starts at.")] = "HEAD",
    name: Annotated[str, typer.Option("--name", help="The child's name.")] = "",
    driver: Annotated[str | None, typer.Option("--driver", "-d", help="Another driver.")] = None,
) -> None:
    """A child session on a new branch at a commit, linked to its parent."""
    try:
        out = _control().action(
            _session(session), "fork", **{"from": start}, name=name, driver=driver
        )
    except WspxError as exc:
        _fail(exc)
        return
    r = out["session"]
    typer.echo(f"forked {r['parent']} at {start} into {r['id']} (branch {r['branch']})")


@labels_app.command("set")
def labels_set(
    suite: Annotated[str, typer.Argument(help="The suite (its name in the project).")],
    file: Annotated[
        Path, typer.Argument(help='JSONL rows of {"id", "label"}, or one JSON object id → label.')
    ],
) -> None:
    """Give the control plane a suite's labels. Benchmarks with labels = "external" are
    graded against them; the lab, and so any script, never sees them."""
    try:
        out = _control().set_labels(suite, file.read_text())
    except (WspxError, OSError) as exc:
        _fail(WspxError(str(exc)))
        return
    typer.echo(f"{out['suite']}: {out['items']} label(s) kept")


@labels_app.command("list")
def labels_list() -> None:
    """Suites whose labels the control plane holds (counts only)."""
    try:
        rows = _control().labels()
    except WspxError as exc:
        _fail(exc)
        return
    for r in rows:
        typer.echo(f"{r['suite']:<32} {r['items']} item(s)")


@labels_app.command("rm")
def labels_rm(suite: Annotated[str, typer.Argument()]) -> None:
    try:
        gone = _control().delete_labels(suite)
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(f"{suite}: {'removed' if gone else 'had no labels'}")


@evals_app.command("post")
def evals_post(
    file: Annotated[
        Path,
        typer.Argument(help="A run as JSON: suite, tree, checks [{item, passed, score?, group?}]."),
    ],
    session: Session = None,
) -> None:
    """Send results from a scorer outside wspx; they show in the Evals tab."""
    try:
        out = _control().post_run(_session(session), json.loads(file.read_text()))
    except (WspxError, OSError, json.JSONDecodeError) as exc:
        _fail(WspxError(str(exc)))
        return
    typer.echo(f"posted {out['id']}: {out['passed']}/{out['n']}")


@sessions_app.command("export")
def sessions_export(
    session: Annotated[
        str | None, typer.Argument(help="Session id (default: the current one).")
    ] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Folder to write into.")] = Path(
        "wspx-sessions"
    ),
) -> None:
    """Write a session's two traces, leader and open model (.jsonl and .md), and session.json."""
    from wspx import transcript

    try:
        folder = transcript.write(_control().export_session(_session(session)), out)
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(f"wrote {folder}/ ({', '.join(transcript.FILES)})")


@app.command("open")
def open_ui(session: Session = None) -> None:
    """Open the UI in a browser."""
    cfg = cli_config.require(cli_config.load())
    sid = session or cfg.current(_project_root())
    url = f"{cfg.url.rstrip('/')}/#token={cfg.token}" + (f"&session={sid}" if sid else "")
    webbrowser.open(url)
    typer.echo(f"{cfg.url}  (the token is in the URL fragment, not sent to the server in logs)")


@app.command()
def connect(
    client: Annotated[str, typer.Argument(help="claude, codex or gemini")], session: Session = None
) -> None:
    """Point a local Claude Code, Codex or Gemini CLI at the hosted MCP endpoint, with hooks
    and the skill."""
    from wspx.cli import connect as conn

    clients = {"claude": conn.claude, "codex": conn.codex, "gemini": conn.gemini}
    if client not in clients:
        raise typer.BadParameter("connect claude, codex or gemini")
    cfg = cli_config.require(cli_config.load())
    sid = _session(session)
    try:
        done = clients[client](cfg.url, cfg.token, sid, project=Path.cwd())
    except WspxError as exc:
        _fail(exc)
        return
    for line in done:
        typer.echo(f"✓ {line}")


for _action, _help in (
    ("pause", "Pause a session (state is kept)."),
    ("stop", "Stop a session's driver and lab."),
    ("start", "Start a session's driver."),
):

    def _make(action: str) -> Any:
        def command(session: Session = None) -> None:
            try:
                _control().action(_session(session), action)
            except WspxError as exc:
                _fail(exc)
            typer.echo(f"{action}: ok")

        return command

    app.command(_action, help=_help)(_make(_action))


@app.command()
def steer(
    text: Annotated[str, typer.Argument()],
    session: Session = None,
    attach: Annotated[
        list[Path] | None, typer.Option("--attach", help="An image or file (repeatable).")
    ] = None,
) -> None:
    """Send a message (and images or files) to the driver of a running session."""
    try:
        control = _control()
        given = [control.upload(Path(f)) for f in attach or []]
        control.action(_session(session), "inject", text=text, attachments=given)
    except WspxError as exc:
        _fail(exc)
    typer.echo("sent")


# ---------------------------------------------------------------------- tools (§4.2)


@app.command()
def arch(
    scope: Annotated[str | None, typer.Argument()] = None,
    session: Session = None,
    handles: Annotated[bool, typer.Option("--handles")] = False,
    limit: Annotated[int, typer.Option("--limit")] = 200,
) -> None:
    """The architecture map; with a scope (L9, a key or glob), the tensors it matches."""
    _tool(session, "arch", {"scope": scope, "handles": handles, "limit": limit})


@app.command()
def grep(
    expression: Annotated[str, typer.Argument()],
    session: Session = None,
    scope: Annotated[str | None, typer.Option("--in")] = None,
    axis: Annotated[str | None, typer.Option("--axis")] = None,
    top: Annotated[int, typer.Option("--top")] = 20,
    name: Annotated[str | None, typer.Option("--as")] = None,
) -> None:
    """Rank weight units by an expression (arithmetic on the weights, no forward pass)."""
    _tool(
        session,
        "grep",
        {"expression": expression, "in": scope, "axis": axis, "top": top, "name": name},
    )


@app.command()
def activations(
    prompts: Annotated[str, typer.Argument(help="A .jsonl prompt file or one prompt.")],
    session: Session = None,
    scope: Annotated[str | None, typer.Option("--in")] = None,
    top: Annotated[int, typer.Option("--top")] = 20,
    name: Annotated[str | None, typer.Option("--as")] = None,
    render: RenderOpt = None,
) -> None:
    """Rank the input features of matrices by activation on prompts (runs the model)."""
    _tool(
        session,
        "activations",
        {
            "prompts": prompts,
            "in": scope,
            "top": top,
            "name": name,
            "render": _render_opt(render),
        },
    )


@app.command()
def show(
    address: Annotated[str, typer.Argument()],
    session: Session = None,
    values: Annotated[int | None, typer.Option("--values")] = None,
    grid: Annotated[
        int | None,
        typer.Option("--grid", help="also compute a pooled magnitude map (in the JSON result)"),
    ] = None,
) -> None:
    """Summarise a slice of weights."""
    _tool(session, "show", {"address": address, "values": values, "grid": grid})


@app.command()
def contrast(
    positive: Annotated[str, typer.Argument(help=".jsonl of prompts with the behaviour")],
    negative: Annotated[str, typer.Argument(help=".jsonl of prompts without it")],
    name: Annotated[str, typer.Option("--name")],
    session: Session = None,
    layer: Annotated[
        str | None,
        typer.Option("--layer", help="a layer index, or L<n>@<k> for the k-th pass of a loop"),
    ] = None,
    position: Annotated[
        str, typer.Option("--position", help="last token, or the mean over tokens")
    ] = "last",
    render: RenderOpt = None,
) -> None:
    """Build a direction from two prompt sets."""
    _tool(
        session,
        "contrast",
        {
            "positive": positive,
            "negative": negative,
            "name": name,
            "layer": layer,
            "position": position,
            "render": _render_opt(render),
        },
    )


@app.command()
def generate(
    prompt: Annotated[str, typer.Argument()],
    session: Session = None,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 64,
    temperature: Annotated[float, typer.Option("--temperature")] = 0.0,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    """Sample from the current working tree."""
    _tool(
        session,
        "generate",
        {"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature, "seed": seed},
    )


@app.command()
def render(
    prompt: Annotated[str, typer.Argument(help="The scene, the action, the look.")],
    session: Session = None,
    image: Annotated[
        str | None, typer.Option("--image", help="A first image in the project.")
    ] = None,
    last_image: Annotated[
        str | None, typer.Option("--last-image", help="A last image in the project.")
    ] = None,
    negative: Annotated[str, typer.Option("--negative")] = "",
    preset: Annotated[str, typer.Option("--preset", help="loop, final or the project's.")] = "loop",
    seed: Annotated[int | None, typer.Option("--seed")] = None,
    out: Annotated[
        Path | None, typer.Option("--out", help="Save the video, sheet and keyframes here.")
    ] = None,
) -> None:
    """Render a diffusion model's working tree at a preset with a fixed seed."""
    sid = _session(session)
    args = {
        "prompt": prompt,
        "image": image,
        "last_image": last_image,
        "negative": negative,
        "preset": preset,
        "seed": seed,
    }
    try:
        control = _control()
        result = control.tool(sid, "render", {k: v for k, v in args.items() if v is not None})
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(result.get("summary", ""))
    if not result.get("ok", True):
        raise typer.Exit(1)
    for item in result.get("attachments") or []:
        if out is None:
            typer.echo(f"  {item.get('name')}: `wspx media get {item['oid']}`")
            continue
        out.mkdir(parents=True, exist_ok=True)
        data, _ = control.attachment(sid, item["oid"])
        (out / str(item.get("name") or item["oid"])).write_bytes(data)
        typer.echo(f"  wrote {out / str(item.get('name') or item['oid'])}")


@media_app.command("get")
def media_get(
    oid: Annotated[str, typer.Argument(help="An attachment's object id.")],
    session: Session = None,
    out: Annotated[Path | None, typer.Option("--out", "-o")] = None,
) -> None:
    """Save a render, image or file a tool returned."""
    sid = _session(session)
    try:
        data, media_type = _control().attachment(sid, oid)
    except WspxError as exc:
        _fail(exc)
        return
    suffix = {"video/mp4": ".mp4", "image/png": ".png", "image/jpeg": ".jpg"}.get(media_type, "")
    target = out or Path(oid[:16] + suffix)
    target.write_bytes(data)
    typer.echo(f"wrote {target} ({media_type}, {len(data) / 2**20:.1f} MB)")


@app.command()
def trace(
    prompt: Annotated[str, typer.Argument()],
    session: Session = None,
    vs: Annotated[str | None, typer.Option("--vs")] = None,
    reference: Annotated[str | None, typer.Option("--reference")] = None,
    target: Annotated[str | None, typer.Option("--target")] = None,
    top: Annotated[
        int, typer.Option("--top", help="Tokens per block in the logit lens, and units listed.")
    ] = 5,
    render: RenderOpt = None,
) -> None:
    """Forward, diff (--vs) or attribution (--reference) trace."""
    _tool(
        session,
        "trace",
        {
            "prompt": prompt,
            "vs": vs,
            "reference": reference,
            "target": target,
            "top": top,
            "render": _render_opt(render),
        },
    )


@app.command()
def edit(
    op: Annotated[str, typer.Argument()],
    args: Annotated[
        list[str] | None, typer.Argument(help="key=value; values are JSON when they parse")
    ] = None,
    session: Session = None,
    precision: Annotated[str, typer.Option("--precision")] = "merged",
    scope: Annotated[str | None, typer.Option("--scope")] = None,
) -> None:
    """Stage an edit op, e.g. `wspx edit project_out direction=dir:loop targets=L19.mlp.down cols=@r1`."""
    parsed: dict[str, Any] = {}
    for item in args or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"{item!r}: expected key=value")
        try:
            parsed[key] = json.loads(raw)
        except json.JSONDecodeError:
            parsed[key] = raw
    _tool(session, "edit", {"op": op, "args": parsed, "precision": precision, "scope": scope})


@app.command()
def check(
    session: Session = None,
    patch: Annotated[str | None, typer.Option("--patch")] = None,
    level: Annotated[str, typer.Option("--level")] = "smoke",
) -> None:
    """Diagnostics for staged edits."""
    _tool(session, "check", {"patch": patch, "level": level})


@app.command("test")
def run_suites(
    suite: Annotated[str | None, typer.Argument()] = None,
    session: Session = None,
    vs: Annotated[
        str | None, typer.Option("--vs", help="base, parent, a commit or a branch.")
    ] = None,
    size: Annotated[
        str | None, typer.Option("--size", help="small, subset, full or a number.")
    ] = None,
    samples: Annotated[int | None, typer.Option("--samples", help="Answers per item.")] = None,
    null: Annotated[int, typer.Option("--null", help="Placebo edits for the noise band.")] = 0,
) -> None:
    """Run suites (paired against --vs; --null N adds the noise band)."""
    _tool(
        session,
        "test",
        {"suite": suite, "vs": vs, "size": size, "samples": samples, "null": null or None},
    )


@app.command()
def compare(
    suite: Annotated[str, typer.Argument()],
    session: Session = None,
    a: Annotated[str | None, typer.Option("--a", help="Default: the working tree.")] = None,
    b: Annotated[str | None, typer.Option("--b", help="Default: the parent.")] = None,
    size: Annotated[str | None, typer.Option("--size")] = None,
    samples: Annotated[int | None, typer.Option("--samples")] = None,
    null: Annotated[int, typer.Option("--null", help="Placebo edits for the noise band.")] = 0,
) -> None:
    """Paired comparison of two weight states on a suite, with the null band."""
    _tool(
        session,
        "compare",
        {"suite": suite, "a": a, "b": b, "size": size, "samples": samples, "null": null or None},
    )


@app.command()
def vcs(
    action: Annotated[
        str,
        typer.Argument(
            help="status, discard, diff, commit, log, checkout, branch, revert, bisect, blame, "
            "merge"
        ),
    ],
    target: Annotated[str | None, typer.Argument(help="revision, branch, address or suite")] = None,
    other: Annotated[
        str | None, typer.Argument(help="diff: the second revision (default: working tree)")
    ] = None,
    session: Session = None,
    message: Annotated[str | None, typer.Option("--message", "-m")] = None,
    strategy: Annotated[
        list[str] | None,
        typer.Option(
            "--strategy",
            help="merge: ADDRESS=STRATEGY (sum, rebase, orthogonalize, ties, pick:ours, "
            "pick:theirs); repeatable.",
        ),
    ] = None,
    good: Annotated[str | None, typer.Option(help="bisect: a revision that passes.")] = None,
    bad: Annotated[str | None, typer.Option(help="bisect: a revision that fails.")] = None,
    count: Annotated[int | None, typer.Option("-n", help="log: how many commits.")] = None,
    force: Annotated[bool, typer.Option("--force")] = False,
    delete: Annotated[
        bool, typer.Option("--delete", help="branch: delete the named branch.")
    ] = False,
) -> None:
    """Version control of weight edits."""
    args: dict[str, Any] = {"action": action, "message": message, "force": force}
    if delete:
        args["delete"] = True
    key = {
        "checkout": "rev",
        "revert": "rev",
        "log": "rev",
        "branch": "name",
        "merge": "name",
        "blame": "address",
        "bisect": "suite",
        "diff": "a",
    }.get(action)
    if key and target:
        args[key] = target
    if other:
        args["rev" if action == "branch" else "b"] = other  # branch NAME REV starts it at REV
    if strategy:
        pairs = [s.partition("=") for s in strategy]
        if any(not address or not sep or not how for address, sep, how in pairs):
            _fail(WspxError("--strategy takes ADDRESS=STRATEGY, e.g. L12.mlp.down=orthogonalize"))
            return
        args["strategies"] = {address: how for address, _, how in pairs}
    extra = {"good": good, "bad": bad, "n": count}
    args.update({k: v for k, v in extra.items() if v is not None})
    _tool(session, "vcs", args)


@export_app.callback()
def export(
    ctx: typer.Context,
    kind: Annotated[
        str, typer.Option("--kind", "-k", help="patch (default), merged, peft, gguf or bundle")
    ] = "patch",
    name: Annotated[str | None, typer.Option("--name", help="The export's name.")] = None,
    rev: Annotated[
        str,
        typer.Option("--rev", help="HEAD (the working tree, staged patches included) or a commit."),
    ] = "HEAD",
    session: Session = None,
    hf_repo: Annotated[
        str | None,
        typer.Option("--hf-repo", help="Also push it to this Hugging Face repo (owner/name)."),
    ] = None,
    public: Annotated[
        bool, typer.Option("--public", help="Create the Hub repo public (default private).")
    ] = False,
    yes: Annotated[
        str | None,
        typer.Option("--confirm", help="The repo name again, to push without the prompt."),
    ] = None,
    base_model: Annotated[
        str | None, typer.Option("--base-model", help="peft: the base model id to record.")
    ] = None,
    max_rank: Annotated[int, typer.Option("--max-rank", help="peft: the highest LoRA rank.")] = 64,
) -> None:
    """Export outside the lab, onto the exports volume (and the Hub with --hf-repo)."""
    if ctx.invoked_subcommand is not None:
        return
    confirm = yes
    if hf_repo and confirm is None:
        confirm = typer.prompt(
            f"Type the repo name to push to {hf_repo} ({'public' if public else 'private'})"
        )
    try:
        out = _control().export(
            _session(session),
            kind=kind,
            name=name,
            rev=rev,
            hf_repo=hf_repo,
            private=not public,
            confirm=confirm,
            base_model=base_model,
            max_rank=max_rank,
        )
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(out.get("summary", ""))
    if not out.get("ok", True):
        raise typer.Exit(1)


@export_app.command("get")
def export_get(
    name: Annotated[str, typer.Argument(help="The export's name (`wspx export list`).")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Folder to write into.")] = Path("."),
    session: Session = None,
) -> None:
    """Download an export, streamed file by file."""
    try:
        control = _control()
        sid = _session(session)
        found = next((e for e in control.exports(sid) if e.get("name") == name), None)
        if found is None:
            raise WspxError(f"{sid} has no export named {name}")
        total = 0
        for f in found.get("files") or []:
            total += control.download(sid, name, f, out / name / f)
            typer.echo(f"  {f}")
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(f"wrote {out / name}/ ({total / 2**20:.1f} MB)")


@export_app.command("list")
def export_list(session: Session = None) -> None:
    """This session's exports."""
    try:
        rows = _control().exports(_session(session))
    except WspxError as exc:
        _fail(exc)
        return
    for e in rows:
        hub = f"  {e['hf']['url']}" if e.get("hf") else ""
        typer.echo(
            f"{e['name']:<32} {e.get('kind', ''):<7} {(e.get('bytes') or 0) / 2**20:9.1f} MB{hub}"
        )


@app.command("apply")
def apply_cmd(
    base: Annotated[Path, typer.Argument(help="The base checkpoint folder.")],
    patch: Annotated[
        Path, typer.Argument(help="A patch export (manifest.json and patch.safetensors).")
    ],
    out: Annotated[Path, typer.Argument(help="Folder to write the patched checkpoint into.")],
) -> None:
    """Write the base checkpoint with a patch in it (each patched tensor's hash checked)."""
    try:
        from wspx.lab.export import apply_patch
    except ImportError:
        _fail(WspxError("wspx apply needs torch and safetensors: pip install 'wspx[lab]'"))
        return
    try:
        info = apply_patch(base, patch, out)
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(
        f"wrote {info['path']}: {info['tensors']} tensor(s) patched in {info['shards']} shard(s)"
    )


@app.command()
def run(
    script: Annotated[str | None, typer.Argument()] = None,
    args: Annotated[list[str] | None, typer.Argument(help="Passed to the script.")] = None,
    session: Session = None,
    output: Annotated[
        str | None, typer.Option("--output", help="Read a page of an earlier run's saved output.")
    ] = None,
    page: Annotated[int, typer.Option("--page", help="With --output: the page, from 1.")] = 1,
) -> None:
    """Run a script in the lab with the SDK preloaded (or page through a saved output)."""
    if output:
        _tool(session, "run", {"output": output, "page": page})
        return
    _tool(session, "run", {"script": script, "args": args or []})


@app.command()
def attention(
    prompt: Annotated[str, typer.Argument(help="Text, or a JSON prompt.")],
    layer: Annotated[str, typer.Option("--layer", help="L9, or L9@2 for its second pass.")],
    session: Session = None,
    heads: Annotated[list[int] | None, typer.Option("--head", help="A head (repeatable).")] = None,
    query: Annotated[
        int, typer.Option("--query", help="Query position (negative from the end).")
    ] = -1,
    top: Annotated[int, typer.Option("--top", help="Keys per head.")] = 5,
    token: Annotated[
        str | None,
        typer.Option("--token", help="Diffusion models: the prompt word whose map to draw."),
    ] = None,
    render: RenderOpt = None,
) -> None:
    """Attention patterns on one pass of a layer."""
    _tool(
        session,
        "attention",
        {
            "prompt": prompt,
            "layer": layer,
            "heads": heads,
            "query": query,
            "top": top,
            "token": token,
            "render": _render_opt(render),
        },
    )


@app.command()
def patch(
    prompt: Annotated[str, typer.Argument(help="Text, or a JSON prompt.")],
    source: Annotated[
        str, typer.Option("--source", help="e.g. resid.L6@1 or L6@1.self_attn.q_proj")
    ],
    target: Annotated[str, typer.Option("--target", help="e.g. L6@3.self_attn.q_proj")],
    session: Session = None,
    source_prompt: Annotated[
        str | None, typer.Option("--source-prompt", help="Take the source from this prompt.")
    ] = None,
    positions: Annotated[
        list[int] | None, typer.Option("--position", help="A position (repeatable).")
    ] = None,
    token: Annotated[str | None, typer.Option("--token", help="Report this token's log p.")] = None,
    top: Annotated[int, typer.Option("--top")] = 5,
    render: RenderOpt = None,
) -> None:
    """Activation patching: replace one site's output with another's."""
    _tool(
        session,
        "patch",
        {
            "prompt": prompt,
            "source": source,
            "target": target,
            "source_prompt": source_prompt,
            "positions": positions,
            "token": token,
            "top": top,
            "render": _render_opt(render),
        },
    )


@app.command()
def jobs(
    action: Annotated[str, typer.Argument(help="start, status, collect or cancel")] = "status",
    tool: Annotated[
        str | None,
        typer.Option("--tool", help="For start: test, run, export, generate, check or trace."),
    ] = None,
    args: Annotated[
        str | None,
        typer.Option(
            "--args", help='For start: the tool\'s arguments as JSON, e.g. \'{"suite": "dev"}\'.'
        ),
    ] = None,
    job: Annotated[
        str | None, typer.Option("--job", help="For collect and cancel: the job id.")
    ] = None,
    session: Session = None,
) -> None:
    """Run a long call in the background, and see, collect or cancel it."""
    try:
        parsed = json.loads(args) if args else {}
    except json.JSONDecodeError as exc:
        _fail(WspxError(f"--args is not JSON: {exc}"))
        return
    body: dict[str, Any] = {"action": action, "args": parsed}
    if tool:
        body["tool"] = tool
    if job:
        body["job"] = job
    _tool(session, "jobs", body)


# ---------------------------------------------------------------------- spend and safety


@limits_app.callback()
def limits_list(ctx: typer.Context) -> None:
    """Show the limits you have set (none by default)."""
    if ctx.invoked_subcommand is not None:
        return
    try:
        rows = _control().limits()
    except WspxError as exc:
        _fail(exc)
        return
    if not rows:
        typer.echo("no limits are set (wspx never sets any by default)")
    for r in rows:
        typer.echo(f"{r['id']}  {r['describe']}")


@limits_app.command("set")
def limits_set(
    scope: Annotated[str, typer.Argument(help="call, session, day, month, rate or velocity")],
    metric: Annotated[
        str, typer.Argument(help="dollars, calls, turns, input_tokens, output_tokens …")
    ],
    value: Annotated[float, typer.Argument()],
    session: Annotated[str | None, typer.Option("--session")] = None,
    provider: Annotated[str | None, typer.Option("--provider")] = None,
    window: Annotated[
        float | None, typer.Option("--window", help="seconds (rate/velocity)")
    ] = None,
) -> None:
    """Set a limit, e.g. `wspx limits set day dollars 50`."""
    body = {
        "scope": scope,
        "metric": metric,
        "value": value,
        "session": session,
        "provider": provider,
        "window_s": window,
    }
    try:
        limit = _control().set_limit({k: v for k, v in body.items() if v is not None})
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(f"set {limit['id']}")


@limits_app.command("rm")
def limits_rm(limit_id: Annotated[str, typer.Argument()]) -> None:
    """Remove a limit."""
    try:
        removed = _control().remove_limit(limit_id)
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo("removed" if removed else "no such limit")


@limits_app.command("price")
def limits_price(
    model: Annotated[str, typer.Argument(help="provider:model")],
    input_price: Annotated[float, typer.Argument(help="$ per million input tokens")],
    output_price: Annotated[float, typer.Argument(help="$ per million output tokens")],
) -> None:
    """Set a model's price (needed for dollar limits on models wspx has no price for)."""
    try:
        _control().price(model, input_price, output_price)
    except WspxError as exc:
        _fail(exc)
    typer.echo("price saved")


@app.command()
def usage(session: Session = None) -> None:
    """Metered spend, per session, provider and model."""
    try:
        data = _control().usage(session)
    except WspxError as exc:
        _fail(exc)
        return
    for g in data.get("groups", []):
        cost = "unknown" if g.get("c") is None else f"${g['c']:.4f}"
        typer.echo(f"{g['session']:<12} {g['provider']}:{g['model']:<28} {g['n']:>5} calls  {cost}")
    typer.echo(
        f"total charged ${data.get('total_charged', 0):.4f} · held ${data.get('held', 0):.4f}"
    )


@engines_app.command("list")
def engines_list() -> None:
    """This machine, the builds that fit it, and what is installed."""
    from wspx import engines

    machine = engines.detect()
    choice = engines.choose(machine)
    typer.echo(f"machine: {machine.describe()}")
    for build in choice.builds:
        typer.echo(f"  fits: {build.describe()}")
    for note in choice.notes:
        typer.echo(f"  note: {note}")
    found = engines.installed()
    typer.echo("installed:" + ("" if found else " none (`wspx engines install`)"))
    for env in found:
        typer.echo(f"  {env.describe()}")


@engines_app.command("install")
def engines_install(
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Do not ask before downloading.")
    ] = False,
    repair: Annotated[
        bool, typer.Option("--repair", help="Build again, even what is installed and works.")
    ] = False,
    engine: Annotated[str | None, typer.Option("--engine", help="Only vllm or vllm-omni.")] = None,
) -> None:
    """Install the vLLM build (and vLLM-Omni, where it runs) that fits this machine."""
    from wspx import engines
    from wspx.paths import engines_dir

    machine = engines.detect()
    choice = engines.choose(machine)
    typer.echo(f"machine: {machine.describe()}")
    for note in choice.notes:
        typer.echo(f"  note: {note}")
    builds = [b for b in choice.builds if engine in (None, b.engine)]
    ready = {e.path.name for e in engines.installed() if e.verified}
    todo = [b for b in builds if repair or b.folder not in ready]
    if not builds:
        typer.echo("nothing to install here: transformers and Diffusers generate")
        return
    if not todo:
        typer.echo("already installed: " + ", ".join(b.folder for b in builds))
        return
    total = sum(b.approx_gb for b in todo)
    typer.echo(f"to install, about {total:g} GB in all, into {engines_dir()}:")
    for build in todo:
        typer.echo(f"  {build.describe()}")
    if not yes and not typer.confirm("Download and install?", default=True):
        raise typer.Exit(1)
    if _install_builds(todo):
        raise typer.Exit(1)


def _install_builds(todo: list[Any]) -> list[str]:
    """Install each build; the folders of those that failed (said on stderr)."""
    from wspx import engines

    failed = []
    for build in todo:
        try:
            result = engines.install(build, log=typer.echo)
        except WspxError as exc:
            typer.secho(f"error: {exc}", fg=typer.colors.RED, err=True)
            failed.append(build.folder)
            continue
        typer.echo(result.describe())
        if not result.verified:
            failed.append(build.folder)
    if failed:
        typer.secho(
            f"{', '.join(failed)} failed: transformers generates instead; "
            "`wspx engines install --repair` tries again",
            fg=typer.colors.RED,
            err=True,
        )
    return failed


def _engine_step(yes: bool) -> None:
    """`wspx up`'s engine check: install what fits this machine and is missing, asking first
    (without a terminal to ask on, it says how and goes on)."""
    from wspx import engines

    machine = engines.detect()
    choice = engines.choose(machine)
    if not choice.builds:
        typer.echo(f"engine: transformers and Diffusers ({machine.describe()})")
        for note in choice.notes:
            typer.echo(f"  note: {note}")
        return
    todo = [b for b in choice.builds if not engines.find_python(b.engine)]
    if not todo:
        typer.echo("engine: " + ", ".join(b.folder for b in choice.builds) + " (installed)")
        return
    total = sum(b.approx_gb for b in todo)
    wanted = ", ".join(b.describe() for b in todo)
    if not yes:
        if not sys.stdin.isatty():
            typer.echo(
                f"engine: {wanted} fits this machine and is not installed; transformers "
                "generates until `wspx engines install`"
            )
            return
        if not typer.confirm(f"Install {wanted}, about {total:g} GB?", default=True):
            typer.echo("engine: transformers generates until `wspx engines install`")
            return
    _install_builds(todo)


@engines_app.command("remove")
def engines_remove(name: Annotated[str, typer.Argument(help="e.g. vllm-cuda")]) -> None:
    """Delete an engine environment the installer built."""
    from wspx import engines

    try:
        typer.echo(f"removed {engines.remove(name)}")
    except WspxError as exc:
        _fail(exc)


def _doctor_endpoints() -> None:
    """Whether each local open-model endpoint (`wspx keys set compat:<name>`) answers, with
    which models, and whether each can lead: it calls a tool, and its context holds wspx's."""
    import httpx

    from wspx import leaders, local_keys

    for name, (where, key) in sorted(local_keys.compat().items()):
        try:
            ids, checks = leaders.check_endpoint(where, key)
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            typer.echo(f"compat:{name}: {where} did not answer ({type(exc).__name__})")
            continue
        typer.echo(f"compat:{name}: {where}, serving {', '.join(ids) or 'no models'}")
        for check in checks:
            typer.echo(f"  {'ok ' if check.ok else '!  '}{check.describe()}")
        if len(ids) > len(checks):
            typer.echo(f"  (the first {len(checks)} of {len(ids)} models checked)")


@app.command()
def doctor() -> None:
    """Which limits are set, what is running, and where each provider's own caps live."""
    from wspx import engines

    for name in ("vllm", "vllm-omni"):
        found = engines.find_python(name)
        typer.echo(f"{name}: {found or 'not installed here (`wspx engines install`)'}")
    cfg = cli_config.load()
    if cfg.use == "local":
        typer.echo(f"using: this machine, {cfg.url or 'not started (run `wspx up`)'}")
        _doctor_endpoints()
    else:
        modal_ok = (Path.home() / ".modal.toml").exists()
        typer.echo(f"modal token: {'found' if modal_ok else 'missing (run `wspx login`)'}")
        typer.echo(f"deployment: {cfg.url or 'none (run `wspx deploy`)'}")
    if not cfg.url:
        return
    try:
        data = _control().doctor()
    except WspxError as exc:
        if cfg.use == "local":
            typer.echo("wspx is not running here (`wspx up`)")
            return
        _fail(exc)
        return
    limits = data["limits"]
    typer.echo(
        "limits: "
        + (
            "none set"
            if limits == []
            else json.dumps(limits)
            if isinstance(limits, str)
            else "; ".join(lim["describe"] for lim in limits)
        )
    )
    typer.echo(f"active sessions: {len(data['active'])}" + (" · HALTED" if data["halted"] else ""))
    for provider, url in data["provider_caps"].items():
        typer.echo(f"  {provider} spend caps: {url}")


@app.command()
def kill(
    session: Annotated[str | None, typer.Argument()] = None,
    all_: Annotated[
        bool, typer.Option("--all", help="Stop everything and set the halt flag.")
    ] = False,
    hard: Annotated[bool, typer.Option("--hard", help="Use only your Modal token.")] = False,
) -> None:
    """Kill switch: stop sessions and release every GPU."""
    if hard:
        from wspx.safety.kill import hard_kill

        report = hard_kill()
        typer.echo(
            f"terminated {len(report.terminated)} sandbox(es); app stopped: {report.app_stopped}"
        )
        for err in report.errors:
            typer.secho(f"  {err}", fg=typer.colors.YELLOW)
        return
    if not session and not all_:
        raise typer.BadParameter("name a session or pass --all")
    try:
        n = _control().kill(None if all_ else session)
    except WspxError as exc:
        _fail(exc)
        return
    typer.echo(
        f"stopped {n} session(s)" + (" and halted wspx; `wspx resume` to continue" if all_ else "")
    )


@app.command()
def resume(session: Annotated[str | None, typer.Argument()] = None) -> None:
    """Resume after a halt, a limit or a loop stop. Human only."""
    try:
        _control().resume(session)
    except WspxError as exc:
        _fail(exc)
    typer.echo("resumed")


# ---------------------------------------------------------------------- stores on the Hub


@app.command()
def push(
    repo: Annotated[str, typer.Argument(help="hf://user/repo")],
    store: Annotated[Path, typer.Option("--store")] = Path("wspx-store"),
) -> None:
    """Share a store (objects, refs, IR and index) through a Hugging Face Hub repo."""
    from huggingface_hub import HfApi

    name = repo.removeprefix("hf://")
    api = HfApi()
    api.create_repo(name, repo_type="dataset", exist_ok=True, private=True)
    api.upload_folder(
        folder_path=str(store),
        repo_id=name,
        repo_type="dataset",
        allow_patterns=["objects/**", "refs/heads/**", "models/**"],
    )
    typer.echo(f"pushed {store} to {repo}")


@app.command()
def clone(
    repo: Annotated[str, typer.Argument(help="hf://user/repo")],
    store: Annotated[Path, typer.Option("--store")] = Path("wspx-store"),
) -> None:
    """Fetch a store from a Hugging Face Hub repo."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo.removeprefix("hf://"), repo_type="dataset", local_dir=str(store))
    typer.echo(f"cloned {repo} into {store}")


# ---------------------------------------------------------------------- local serving and adapters


StoreOpt = Annotated[
    Path | None, typer.Option("--store", help="default: the platform's data folder")
]
PortOpt = Annotated[int, typer.Option("--port")]
GatewayPortOpt = Annotated[
    int | None, typer.Option("--gateway-port", help="default: the port after --port")
]
TokenOpt = Annotated[str | None, typer.Option("--token", envvar="WSPX_TOKEN")]
AllowRunOpt = Annotated[
    bool,
    typer.Option(
        "--allow-run",
        help="Let drivers use `run` and sessions bring project tools: code that runs on "
        "this machine.",
    ),
]


def _run_local(
    store: Path | None,
    port: int,
    gateway_port: int | None,
    token: str | None,
    *,
    allow_run: bool,
    open_ui: bool,
) -> None:
    import secrets

    from wspx.control.app import create_app
    from wspx.control.backend import ProcessBackend
    from wspx.control.local import local_stack, serve, serve_in_thread
    from wspx.gateway.app import create_app as create_gateway
    from wspx.paths import local_store

    store = store or local_store()
    token = token or "wspx_" + secrets.token_urlsafe(18)
    gateway_port = gateway_port or port + 1
    settings, gateway = local_stack(
        store, port=port, token=token, gateway_port=gateway_port, allow_run=allow_run
    )
    try:
        serve_in_thread(create_gateway(gateway), gateway_port, name="gateway")
    except WspxError as exc:
        _fail(exc)
        return
    held = [*sorted(gateway.keys), *(f"compat:{n}" for n in sorted(gateway.compat))]
    keys = ", ".join(held) or "none (`wspx keys set anthropic`, or ANTHROPIC_API_KEY and the like)"
    typer.echo(f"wspx gateway on {settings.gateway_url} (provider keys: {keys})")
    cfg = cli_config.load()
    cli_config.set_local(cfg, settings.public_url, token)
    cli_config.save(cfg)
    typer.echo(f"wspx control plane on {settings.public_url} (token saved to {cli_config.path()})")
    typer.echo(f"store: {store}")
    if not allow_run:
        typer.echo("drivers cannot use `run` or project tools here (--allow-run allows them)")
    ui = f"{settings.public_url}/#token={token}"

    def ready() -> None:
        typer.echo(f"UI: {settings.public_url} (`wspx open`); stop with Ctrl-C")
        if open_ui:
            webbrowser.open(ui)

    serve(create_app(settings, ProcessBackend(store)), port, on_ready=ready)


@app.command()
def up(
    store: StoreOpt = None,
    port: PortOpt = 8765,
    gateway_port: GatewayPortOpt = None,
    token: TokenOpt = None,
    allow_run: AllowRunOpt = False,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Install the engine without asking.")
    ] = False,
    engine_check: Annotated[
        bool, typer.Option("--engine-check/--no-engine-check", help="Check the engine first.")
    ] = True,
    browser: Annotated[
        bool, typer.Option("--browser/--no-browser", help="Open the UI once it is up.")
    ] = True,
) -> None:
    """Run wspx on this machine: install the vLLM build that fits it if missing (asking
    first), start the control plane and the gateway, and open the UI. Keys come from this
    machine's keychain (`wspx keys set`) and the environment."""
    if engine_check:
        _engine_step(yes)
    _run_local(store, port, gateway_port, token, allow_run=allow_run, open_ui=browser)


@app.command()
def serve(
    store: StoreOpt = None,
    port: PortOpt = 8765,
    gateway_port: GatewayPortOpt = None,
    token: TokenOpt = None,
    allow_run: AllowRunOpt = False,
) -> None:
    """Run the control plane and the gateway locally, each session's lab in its own process
    (needs the lab extra): `wspx up` without the engine check or the browser."""
    _run_local(store, port, gateway_port, token, allow_run=allow_run, open_ui=False)


@app.command("use")
def use_target(target: Annotated[str, typer.Argument(help="local or cloud")]) -> None:
    """Choose the control plane the CLI talks to: this machine's (`wspx up`) or the cloud
    deployment (`wspx deploy`)."""
    cfg = cli_config.load()
    try:
        cli_config.use(cfg, target)
    except WspxError as exc:
        _fail(exc)
        return
    cli_config.save(cfg)
    how = "`wspx up`" if target == "local" else "`wspx deploy`"
    typer.echo(f"using {target}: {cfg.url or f'nothing recorded yet; run {how}'}")


@app.command()
def mcp() -> None:
    """A local stdio MCP server that forwards to the hosted control plane (for Codex)."""
    from wspx.control.mcp_server import run_stdio

    cfg = cli_config.require(cli_config.load())
    control = Control(cfg.url, cfg.token)
    root = _project_root()

    def call(
        session: str | None, name: str, args: dict[str, Any], meta: Any = None
    ) -> dict[str, Any]:
        del meta
        sid = session or cfg.current(root)
        try:
            return {**control.tool(sid, name, args), "session": sid}
        except WspxError as exc:
            return {"summary": str(exc), "ok": False}

    run_stdio(call, fetch=control.attachment)


@hook_app.command("claude-code")
def hook_claude_code() -> None:
    """Forward a Claude Code hook payload (stdin) to the wspx trace, with the agent's messages
    since the last hook read from its transcript (text, thinking, tool calls and usage)."""
    cfg = cli_config.load()
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        transcript = payload.get("transcript_path")
        if transcript:
            payload["assistant"] = _transcript_tail(Path(transcript))
            payload["_wspx_transcript"] = True
        if cfg.url and cfg.token:
            Control(cfg.url, cfg.token).ingest(
                "claude-code", payload, cfg.current(_project_root()) or None
            )
    except (WspxError, json.JSONDecodeError, OSError):
        pass  # a hook must never break the agent; the call log stays authoritative


def _transcript_tail(path: Path) -> list[dict[str, Any]]:
    """Assistant lines of a Claude Code transcript written since the last hook read it."""
    offsets_file = cli_config.path().parent / "hook-offsets.json"
    try:
        offsets = json.loads(offsets_file.read_text())
    except (OSError, json.JSONDecodeError):
        offsets = {}
    start = int(offsets.get(str(path), 0))
    with path.open("rb") as fh:
        fh.seek(start)
        data = fh.read()
    end = data.rfind(b"\n") + 1
    offsets[str(path)] = start + end
    offsets_file.parent.mkdir(parents=True, exist_ok=True)
    offsets_file.write_text(json.dumps(offsets))
    out = []
    for raw in data[:end].splitlines():
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        if line.get("type") in ("assistant", "user"):
            out.append(line)
    return out[-200:]


@hook_app.command("codex")
def hook_codex() -> None:
    """Forward a Codex hook payload (stdin) to the wspx trace."""
    cfg = cli_config.load()
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        if cfg.url and cfg.token:
            Control(cfg.url, cfg.token).ingest(
                "codex", payload, cfg.current(_project_root()) or None
            )
    except (WspxError, json.JSONDecodeError):
        pass  # a hook must never break the agent; the call log stays authoritative


@hook_app.command("gemini-cli")
def hook_gemini_cli() -> None:
    """Forward a Gemini CLI hook payload (stdin) to the wspx trace: the prompt, the answer
    and wspx's tool calls. Calls to its other tools stay on this machine."""
    from wspx.driver.streams import tool_name

    cfg = cli_config.load()
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        tool = str(payload.get("tool_name") or "")
        if tool and tool_name(tool) == tool:  # not one of wspx's tools
            return
        if cfg.url and cfg.token:
            Control(cfg.url, cfg.token).ingest(
                "gemini-cli", payload, cfg.current(_project_root()) or None
            )
    except (WspxError, json.JSONDecodeError):
        pass  # a hook must never break the agent; the call log stays authoritative


if __name__ == "__main__":
    app()


def _duration(text: str, flag: str) -> float:
    from wspx.config import parse_duration

    try:
        return parse_duration(text)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint=flag) from None
