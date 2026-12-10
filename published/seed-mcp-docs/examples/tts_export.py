"""Client-side saving example for hosted Seed TTS and MCP Python SDK 2.3.0."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
from dataclasses import dataclass
from struct import pack
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, Any
from uuid import UUID

from mcp.types import AudioContent, TextContent

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mcp.types import CallToolResult

logger = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 30 * 1024 * 1024
NATIVE_EXTENSIONS = {"audio/mpeg": ".mp3", "audio/pcm": ".pcm", "audio/ogg": ".ogg"}


@dataclass(frozen=True)
class SavedTts:
    request_id: str
    native_path: Path
    wav_path: Path | None = None


class TtsDeliveryError(RuntimeError):
    def __init__(
        self,
        stage: str,
        detail: str,
        *,
        request_id: str | None = None,
        native_path: Path | None = None,
        native_bytes: bytes | None = None,
    ) -> None:
        self.stage = stage
        self.request_id = request_id
        self.native_path = native_path
        self.native_bytes = native_bytes
        super().__init__(
            f"Seed TTS stage={stage} request_id={request_id or 'unavailable'}. {detail}"
        )


def _safe_request_id(value: object) -> str | None:
    if not isinstance(value, str) or len(value) != 36:
        return None
    try:
        return str(UUID(value))
    except ValueError:
        return None


def _tool_result_error(result: CallToolResult) -> TtsDeliveryError:
    for block in result.content:
        if (
            isinstance(block, TextContent)
            and block.text.startswith("TOOL_DEADLINE_EXCEEDED: ")
            and block.text.endswith(" [ambiguous_completion=True]")
        ):
            _, _, receipt = block.text.partition(" Known request IDs: request_id=")
            return TtsDeliveryError(
                "unresolved",
                "The tool deadline expired. Provider completion and billing are unknown.",
                request_id=_safe_request_id(receipt.partition(". ")[0]),
            )
    return TtsDeliveryError("tool_error", "The tool returned an error result.")


def _verified_audio(result: CallToolResult, audio: object) -> tuple[str, bytes]:
    if not isinstance(audio, dict):
        raise ValueError("Missing structured audio metadata.")
    content_index = audio.get("content_index")
    if type(content_index) is not int or not 0 <= content_index < len(result.content):
        raise ValueError("Invalid audio.content_index.")
    block = result.content[content_index]
    if not isinstance(block, AudioContent):
        raise ValueError("audio.content_index does not identify AudioContent.")
    mime_type = block.mime_type
    if mime_type != audio.get("mime_type") or mime_type not in NATIVE_EXTENSIONS:
        raise ValueError("Audio MIME type is unsupported or disagrees with audio.mime_type.")
    byte_count = audio.get("bytes")
    if type(byte_count) is not int or not 0 < byte_count <= MAX_AUDIO_BYTES:
        raise ValueError("Invalid audio byte count.")
    if len(block.data) > 4 * ((MAX_AUDIO_BYTES + 2) // 3):
        raise ValueError("Base64 audio exceeds the delivery size limit.")
    try:
        data = base64.b64decode(block.data, validate=True)
    except ValueError:
        raise ValueError("Invalid Base64 audio.") from None
    if len(data) != byte_count:
        raise ValueError("Decoded audio byte count does not match audio.bytes.")
    if hashlib.sha256(data).hexdigest() != audio.get("sha256"):
        raise ValueError("Decoded audio SHA-256 does not match audio.sha256.")
    return mime_type, data


def _publish_file(path: Path, *chunks: bytes) -> None:
    with TemporaryDirectory(dir=path.parent) as staging_dir:
        with NamedTemporaryFile(dir=staging_dir, delete=False) as temporary:
            for chunk in chunks:
                temporary.write(chunk)
        os.link(temporary.name, path)


def _pcm_wav_header(output_format: object, byte_count: int) -> bytes:
    if not isinstance(output_format, dict) or output_format.get("format") != "pcm":
        raise ValueError("WAV wrapping requires PCM output metadata.")
    sample_rate = output_format.get("sample_rate")
    if type(sample_rate) is not int or sample_rate != 24000 or byte_count % 2:
        raise ValueError("WAV wrapping requires 24 kHz PCM with complete 16-bit samples.")
    return (
        pack("<4sI4s", b"RIFF", 36 + byte_count, b"WAVE")
        + pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + pack("<4sI", b"data", byte_count)
    )


def save_hosted_tts(result: CallToolResult, output_dir: Path, *, pcm_wav: bool = False) -> SavedTts:
    """Save one received result to an existing local directory using request-ID filenames."""
    if result.is_error:
        raise _tool_result_error(result)
    metadata = result.structured_content or {}
    request_id = _safe_request_id(metadata.get("request_id"))
    logger.info("Seed TTS stage=received request_id=%s", request_id or "unavailable")
    if request_id is None:
        raise TtsDeliveryError("validate_audio", "Missing or invalid structured request_id.")
    try:
        mime_type, data = _verified_audio(result, metadata.get("audio"))
    except ValueError as error:
        raise TtsDeliveryError("validate_audio", str(error), request_id=request_id) from None

    native_path = output_dir / f"{request_id}{NATIVE_EXTENSIONS[mime_type]}"
    try:
        _publish_file(native_path, data)
    except OSError as error:
        raise TtsDeliveryError(
            "save_native",
            f"Could not save the verified native audio ({type(error).__name__}).",
            request_id=request_id,
            native_bytes=data,
        ) from None
    if not pcm_wav or mime_type != "audio/pcm":
        return SavedTts(request_id, native_path)

    try:
        header = _pcm_wav_header(metadata.get("output_format"), len(data))
    except ValueError as error:
        raise TtsDeliveryError(
            "wrap_wav", str(error), request_id=request_id, native_path=native_path
        ) from None
    wav_path = native_path.with_suffix(".wav")
    try:
        _publish_file(wav_path, header, data)
    except OSError as error:
        raise TtsDeliveryError(
            "save_wav",
            f"Could not save the WAV ({type(error).__name__}).",
            request_id=request_id,
            native_path=native_path,
        ) from None
    return SavedTts(request_id, native_path, wav_path)


async def synthesize_and_save(
    call_tool: Callable[[str, dict[str, Any]], Awaitable[CallToolResult]],
    arguments: dict[str, Any],
    output_dir: Path,
    *,
    pcm_wav: bool = False,
) -> SavedTts:
    """Submit once through a connected Python SDK client, then save the received audio."""
    try:
        result = await call_tool("seed_tts_generate", arguments)
    except Exception:
        raise TtsDeliveryError(
            "unresolved", "Delivery is unresolved. Provider completion and billing are unknown."
        ) from None
    return save_hosted_tts(result, output_dir, pcm_wav=pcm_wav)
