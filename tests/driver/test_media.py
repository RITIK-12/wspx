"""Images and files from tools (and with the task) reach every provider in its own form."""

from __future__ import annotations

import base64
import io
from typing import Any

import pytest

from wspx.driver.media import KEEP_MESSAGES, Attachment, Media, fit_image
from wspx.driver.messages import Message, ToolCall, ToolOutput, dump_message, load_message

PIL = pytest.importorskip("PIL.Image")


def png(w: int = 4, h: int = 3) -> bytes:
    buf = io.BytesIO()
    PIL.new("RGB", (w, h), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


BLOBS = {"sha256:img": png(), "sha256:pdf": b"%PDF-1.4 tiny", "sha256:csv": b"a,b\n1,2\n"}
IMG = Attachment("sha256:img", "image/png", "attn.png", width=4, height=3)
PDF = Attachment("sha256:pdf", "application/pdf", "paper.pdf")
CSV = Attachment("sha256:csv", "text/csv", "scores.csv")


def history(*extra: Message) -> list[Message]:
    return [
        Message("user", text="study the map", attachments=[PDF]),
        Message("assistant", tool_calls=[ToolCall("c1", "run", {"script": "plot.py"})]),
        Message("tool", outputs=[ToolOutput("c1", "run", "ran plot.py", attachments=[IMG, CSV])]),
        *extra,
    ]


def media(provider: str, **kw: Any) -> Media:
    return Media(BLOBS.__getitem__, provider=provider, **kw)


def test_anthropic_puts_images_and_documents_in_the_tool_result() -> None:
    from wspx.driver.providers.anthropic import AnthropicProvider

    p = AnthropicProvider("claude-opus-5-5", client=object())
    p.media = media("anthropic")
    msgs = p.messages(history())
    task = msgs[0]["content"]
    assert task[-1]["type"] == "document"
    assert task[-1]["source"]["media_type"] == "application/pdf"
    (result,) = msgs[2]["content"]
    kinds = [b["type"] for b in result["content"]]
    assert kinds == ["text", "image", "text"]
    assert base64.b64decode(result["content"][1]["source"]["data"]) == BLOBS["sha256:img"]
    assert result["content"][2]["text"].startswith("[file scores.csv]\na,b")


def test_openai_puts_them_in_the_function_call_output() -> None:
    from wspx.driver.providers.openai import OpenAIProvider

    p = OpenAIProvider("gpt-5", client=object())
    p.media = media("openai")
    items = p.items(history())
    out = next(i for i in items if i.get("type") == "function_call_output")
    assert [x["type"] for x in out["output"]] == ["input_text", "input_image", "input_text"]
    assert out["output"][1]["image_url"].startswith("data:image/png;base64,")
    task = items[0]
    assert task["content"][1] == {
        "type": "input_file",
        "filename": "paper.pdf",
        "file_data": "data:application/pdf;base64,"
        + base64.b64encode(BLOBS["sha256:pdf"]).decode(),
    }


def test_gemini_carries_the_bytes_in_the_function_response() -> None:
    pytest.importorskip("google.genai")
    from wspx.driver.providers.google import GoogleProvider

    p = GoogleProvider("gemini-3-pro", client=object())
    p.media = media("google")
    contents = p.contents(history())
    response = contents[2].parts[0].function_response
    assert response.parts[0].inline_data.mime_type == "image/png"
    assert response.parts[0].inline_data.data == BLOBS["sha256:img"]
    assert "[file scores.csv]" in response.response["result"]


def test_openai_compatible_servers_get_a_user_message_after_the_tool_message() -> None:
    from wspx.driver.providers.compat import ChatProvider

    p = ChatProvider("qwen", name="openai-compatible:local#qwen", client=object())
    p.media = media("compat")
    msgs = p.messages("system", history())
    tool = next(m for m in msgs if m["role"] == "tool")
    assert tool["content"] == "ran plot.py"
    follow = msgs[msgs.index(tool) + 1]
    assert follow["role"] == "user"
    assert [c["type"] for c in follow["content"]] == ["text", "image_url", "text"]


def test_old_attachments_become_placeholders_and_no_vision_degrades() -> None:
    later = [
        Message(
            "tool",
            outputs=[
                ToolOutput(
                    f"c{i}", "run", "x", attachments=[Attachment(f"sha256:img{i}", "image/png")]
                )
            ],
        )
        for i in range(KEEP_MESSAGES)
    ]
    m = Media(lambda oid: png(), provider="anthropic")
    visible = m.visible(history(*later))
    assert "sha256:img" not in visible  # pushed out by newer messages
    assert m.part(IMG, visible="sha256:img" in visible).text.startswith("[attachment attn.png")
    blind = Media(BLOBS.__getitem__, provider="anthropic", vision=False)
    assert "does not take images" in blind.part(IMG, True).text


def test_large_images_are_fitted_to_the_provider() -> None:
    _kind, data = fit_image(png(4000, 1000), "image/png", 1568, 5 * 2**20)
    with PIL.open(io.BytesIO(data)) as im:
        assert max(im.size) == 1568


def test_the_transcript_keeps_ids_not_bytes() -> None:
    msg = history()[2]
    dumped = dump_message(msg)
    saved = dumped["outputs"][0]["attachments"][0]
    assert saved["oid"] == "sha256:img"
    assert set(saved) <= {"oid", "media_type", "name", "size", "width", "height", "caption"}
    assert load_message(dumped).outputs[0].attachments[0] == IMG


def test_each_provider_formats_a_project_tool_its_own_way() -> None:
    from wspx.driver.providers.anthropic import AnthropicProvider
    from wspx.driver.providers.compat import ChatProvider
    from wspx.driver.providers.google import GoogleProvider
    from wspx.driver.providers.openai import OpenAIProvider

    spec = {"name": "score", "description": "Score answers", "schema": {"type": "object"}}
    assert (
        AnthropicProvider("m", client=object()).format_tool(spec)["input_schema"] == spec["schema"]
    )
    assert OpenAIProvider("m", client=object()).format_tool(spec)["parameters"] == spec["schema"]
    assert "parameters_json_schema" in GoogleProvider("m", client=object()).format_tool(spec)
    assert (
        ChatProvider("m", name="hf:m", client=object()).format_tool(spec)["function"]["name"]
        == "score"
    )


VIDEO = Attachment("sha256:mp4", "video/mp4", "render-ab.mp4", size=2000)


def test_video_goes_only_where_the_provider_takes_it() -> None:
    blobs = {**BLOBS, "sha256:mp4": b"\0\0\0\x18ftypisom"}
    for provider in ("anthropic", "openai", "compat"):
        part = Media(blobs.__getitem__, provider=provider).part(VIDEO, True)
        assert part.text.startswith("[video render-ab.mp4")
        assert "contact sheet and keyframes" in part.text
    gemini = Media(blobs.__getitem__, provider="google", video=True)
    assert gemini.part(VIDEO, True).data == blobs["sha256:mp4"]
    assert gemini.part(VIDEO, True, video=False).text.startswith("[video")
    big = Attachment("sha256:mp4", "video/mp4", "big.mp4", size=30 * 2**20)
    assert "too large" in gemini.part(big, True).text
    blind = Media(blobs.__getitem__, provider="google", video=True, vision=False)
    assert blind.part(VIDEO, True).text.startswith("[video")


def test_gemini_tool_results_carry_the_sheet_not_the_video() -> None:
    pytest.importorskip("google.genai")
    from wspx.driver.providers.google import GoogleProvider

    blobs = {**BLOBS, "sha256:mp4": b"\0\0\0\x18ftypisom"}
    p = GoogleProvider("gemini-3-pro", client=object())
    p.media = Media(blobs.__getitem__, provider="google", video=True)
    out = ToolOutput("c1", "render", "rendered", attachments=[IMG, VIDEO])
    msgs = [
        Message("user", text="render it"),
        Message("assistant", tool_calls=[ToolCall("c1", "render", {"prompt": "a cat"})]),
        Message("tool", outputs=[out]),
    ]
    response = p.contents(msgs)[2].parts[0].function_response
    assert [x.inline_data.mime_type for x in response.parts] == ["image/png"]
    assert "[video render-ab.mp4" in response.response["result"]
