"""wspx on Modal: the app, its images and the backend that runs labs as sandboxes (§5.12).

Everything is deployed into the user's own account, in a dedicated Modal
environment (``wspx``), so a Modal environment budget can cap it if wanted.
"""

APP_NAME = "wspx"
ENVIRONMENT = "wspx"
MODELS_VOLUME = "wspx-models"
STORE_VOLUME = "wspx-store"
LEDGER_VOLUME = "wspx-ledger"
PRIVATE_VOLUME = "wspx-private"
"""The control plane's own folder: the trace database, suite labels kept outside the
project, graded runs, the open model's full records and exports. Mounted in the control
plane only, never in a lab (which mounts the store), so no lab script can read it."""
EXPORTS_VOLUME = "wspx-exports"
"""Exports written by the export function, read back by ``wspx export get``."""
CONTROL_SECRET = "wspx-control"
KEY_SECRETS = {
    "anthropic": ("wspx-key-anthropic", "ANTHROPIC_API_KEY"),
    "openai": ("wspx-key-openai", "OPENAI_API_KEY"),
    "google": ("wspx-key-google", "GEMINI_API_KEY"),
    "hf": ("wspx-key-hf", "HF_TOKEN"),
}
"""One secret per provider, so setting one key never touches the others."""
MCP_TOKENS = "wspx-mcp-tokens"
"""Remote MCP servers' tokens (a Modal Dict): read by the control plane, out of reach of
labs (no network) and runners (no Modal access)."""
LAB_PORT = 8080
