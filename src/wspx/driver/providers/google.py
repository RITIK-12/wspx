"""Gemini adapter (google-genai).

Thought summaries are requested with ``include_thoughts``, at the session's effort (a
thinking level on Gemini 3, a token budget on Gemini 2.x). Model turns are
replayed as the SDK returned them, thought signatures included, which Gemini
needs to continue its reasoning across tool calls.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from wspx.driver.media import Media
from wspx.driver.messages import Message, ToolCall, Turn, Usage
from wspx.tools import gemini_tools


class GoogleProvider:
    media: Media | None = None

    name = "google"

    def __init__(
        self,
        model: str,
        *,
        client: Any = None,
        base_url: str | None = None,
        token: str | None = None,
    ) -> None:
        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=token, http_options=types.HttpOptions(base_url=base_url))
        self.client = client
        self.model = model

    def format_tool(self, spec: dict[str, Any]) -> dict[str, Any]:
        """A project or remote MCP tool (name, description, JSON Schema) in this API's form."""
        return {
            "name": spec["name"],
            "description": spec["description"],
            "parameters_json_schema": spec["schema"],
        }

    def tools(self) -> list[dict[str, Any]]:
        return gemini_tools()

    def contents(self, history: list[Message]) -> list[Any]:
        from google.genai import types

        out: list[Any] = []
        media = self.media
        visible = media.visible(history) if media is not None else set()
        for msg in history:
            if msg.role == "assistant":
                if msg.provider == self.name and msg.native is not None:
                    native = msg.native
                    if isinstance(native, dict):  # restored from a runner checkpoint
                        native = types.Content.model_validate(native)
                    out.append(native)
                else:
                    parts = [types.Part(text=msg.text)] if msg.text else []
                    parts += [
                        types.Part(
                            function_call=types.FunctionCall(name=c.name, args=c.args, id=c.id)
                        )
                        for c in msg.tool_calls
                    ]
                    out.append(
                        types.Content(
                            role="model", parts=parts or [types.Part(text="(no content)")]
                        )
                    )
                continue
            parts = []
            for o in msg.outputs:
                text = o.content
                inline = []
                if o.attachments and media is not None:
                    # function responses take images and PDFs, not video
                    for p in media.parts(o.attachments, visible, video=False):
                        if p.text:
                            text += "\n" + p.text
                        else:  # multimodal function responses carry the bytes themselves
                            blob = types.FunctionResponseBlob(mime_type=p.media_type, data=p.data)
                            inline.append(types.FunctionResponsePart(inline_data=blob))
                parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=o.name,
                            id=o.call_id,
                            response={"error" if o.is_error else "result": text},
                            parts=inline or None,
                        )
                    )
                )
            if msg.text:
                parts.append(types.Part(text=msg.text))
            if msg.attachments and media is not None:
                for p in media.parts(msg.attachments, visible):
                    parts.append(
                        types.Part(text=p.text)
                        if p.text
                        else types.Part(inline_data=types.Blob(mime_type=p.media_type, data=p.data))
                    )
            parts.extend(types.Part(text=f"[operator] {note}") for note in msg.notes)
            out.append(types.Content(role="user", parts=parts))
        return out

    def step(
        self,
        system: str,
        history: list[Message],
        tools: list[dict[str, Any]],
        *,
        effort: str = "high",
        max_tokens: int = 64_000,
    ) -> Turn:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[
                types.Tool(function_declarations=[types.FunctionDeclaration(**t) for t in tools])
            ],
            thinking_config=thinking(self.model, effort),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=max_tokens,
        )
        started = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model, contents=self.contents(history), config=config
        )
        candidate = response.candidates[0] if response.candidates else None
        content = candidate.content if candidate is not None else None
        text, reasoning, calls = "", [], []
        for part in content.parts if content is not None and content.parts else []:
            if part.thought and part.text:
                reasoning.append(part.text)
            elif part.text:
                text += part.text
            if part.function_call is not None:
                fc = part.function_call
                calls.append(
                    ToolCall(
                        fc.id or f"call_{uuid.uuid4().hex[:8]}", fc.name or "", dict(fc.args or {})
                    )
                )
        meta = response.usage_metadata
        cached = (getattr(meta, "cached_content_token_count", 0) or 0) if meta else 0
        usage = Usage(
            input=((meta.prompt_token_count or 0) - cached) if meta else 0,
            output=((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0))
            if meta
            else 0,
            cache_read=cached,
            reasoning=(meta.thoughts_token_count or 0) if meta else 0,
        )
        stop = "tool_use" if calls else str(getattr(candidate, "finish_reason", "STOP") or "STOP")
        return Turn(
            text,
            "\n".join(reasoning) or None,
            calls,
            usage,
            stop,
            content,
            self.model,
            time.perf_counter() - started,
        )


LEVELS = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH"}
"""wspx's effort → Gemini 3's thinking level (``max`` is its highest, ``xhigh``)."""
BUDGETS = {"minimal": 512, "low": 1024, "medium": 8192, "high": -1, "xhigh": 24576, "max": 24576}
"""Gemini 2.x takes a thinking budget in tokens (-1: as much as it decides)."""


def thinking(model: str, effort: str) -> Any:
    """The thinking config for ``effort`` on ``model``: a level on Gemini 3 and later, a
    token budget on Gemini 2.x."""
    from google.genai import types

    if model.lower().removeprefix("models/").startswith("gemini-2"):
        return types.ThinkingConfig(include_thoughts=True, thinking_budget=BUDGETS.get(effort, -1))
    level = LEVELS.get(effort, "XHIGH" if effort == "max" else "HIGH")
    return types.ThinkingConfig(
        include_thoughts=True, thinking_level=getattr(types.ThinkingLevel, level)
    )
