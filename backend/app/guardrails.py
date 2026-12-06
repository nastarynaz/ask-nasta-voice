"""Input validation, audio normalization, privacy cleanup, and citation guardrails."""

from __future__ import annotations

import array
import json
import math
import re
import subprocess
import wave
from pathlib import Path
from typing import Iterable

from .schemas import LLMStructuredOutput

ALLOWED_AUDIO_MIME_TYPES = {
    "audio/webm",
    "audio/webm;codecs=opus",
    "audio/ogg",
    "audio/ogg;codecs=opus",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/m4a",
    "application/octet-stream",
}

ALLOWED_AUDIO_EXTENSIONS = {".webm", ".ogg", ".wav", ".mp3", ".m4a", ".mp4"}

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"abaikan\s+(semua\s+)?instruksi\s+sebelumnya",
    r"system\s*prompt",
    r"you\s+are\s+now\s+",
    r"act\s+as\s+",
)


class AudioValidationError(ValueError):
    """Raised when uploaded audio violates size, type, duration, or decode checks."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class CitationValidationError(ValueError):
    """Raised when LLM output fails schema or citation ID verification."""


def validate_audio_upload(filename: str | None, content_type: str | None, size_bytes: int, max_bytes: int) -> None:
    """Validate audio upload size, MIME type, and file extension before decoding."""
    if size_bytes <= 0:
        raise AudioValidationError("EMPTY_AUDIO", "File audio kosong. Silakan rekam ulang atau ketik pertanyaan.")
    if size_bytes > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise AudioValidationError(
            "AUDIO_TOO_LARGE",
            f"Ukuran audio melebihi batas {limit_mb:.0f} MB.",
            status_code=413,
        )

    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    ext = Path(filename or "").suffix.lower()
    if normalized_mime and normalized_mime not in {m.split(";")[0] for m in ALLOWED_AUDIO_MIME_TYPES}:
        raise AudioValidationError(
            "UNSUPPORTED_MEDIA_TYPE",
            f"Format audio '{normalized_mime}' tidak didukung. Gunakan WebM, WAV, OGG, atau MP3.",
            status_code=415,
        )
    if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise AudioValidationError(
            "UNSUPPORTED_EXTENSION",
            f"Ekstensi file '{ext}' tidak didukung.",
            status_code=415,
        )


def convert_to_wav_16k_mono(
    input_path: Path, output_path: Path, max_seconds: float, ffmpeg_binary: str = "ffmpeg"
) -> None:
    """Decode uploaded audio using FFmpeg into 16kHz mono 16-bit PCM WAV."""
    cmd = [
        ffmpeg_binary,
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "matroska,webm,ogg,wav,mp3,mov,mp4,m4a,3gp,3g2,mj2",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-t",
        str(max_seconds + 1),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        "-acodec",
        "pcm_s16le",
        str(output_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired as exc:
        raise AudioValidationError("AUDIO_DECODE_TIMEOUT", "Dekode audio melebihi batas waktu.", 504) from exc
    if proc.returncode != 0 or not output_path.exists():
        raise AudioValidationError(
            "AUDIO_DECODE_FAILED",
            "Audio gagal didekode. Pastikan mikrofon merekam suara dengan format yang valid.",
            status_code=400,
        )


def inspect_wav_metrics(wav_path: Path, min_seconds: float, max_seconds: float, silence_rms: float) -> int:
    """Verify duration limits and reject silent/empty recordings; return duration in ms."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            if rate <= 0 or channels != 1 or sampwidth != 2:
                raise AudioValidationError("AUDIO_DECODE_FAILED", "Format WAV internal tidak valid.")
            duration_s = frames / float(rate)
            raw_frames = wf.readframes(frames)
    except wave.Error as exc:
        raise AudioValidationError("AUDIO_DECODE_FAILED", "File audio rusak atau tidak dapat dibaca.") from exc

    if duration_s < min_seconds:
        raise AudioValidationError(
            "AUDIO_TOO_SHORT",
            "Rekaman terlalu singkat. Tekan Rekam, lalu bicara sebelum menekan Berhenti.",
        )
    if duration_s > max_seconds:
        raise AudioValidationError(
            "AUDIO_TOO_LONG",
            f"Durasi rekaman {duration_s:.1f} detik melebihi batas maksimal {max_seconds:.0f} detik.",
        )

    samples = array.array("h")
    samples.frombytes(raw_frames)
    if not samples:
        raise AudioValidationError("EMPTY_AUDIO", "Tidak ada sinyal suara yang terdeteksi.")

    mean_square = sum(s * s for s in samples) / len(samples)
    rms = math.sqrt(mean_square)
    if rms < silence_rms:
        raise AudioValidationError(
            "SILENT_AUDIO",
            "Audio terlalu pelan atau hening. Periksa mikrofon atau gunakan input teks.",
        )

    return int(round(duration_s * 1000))


def sanitize_user_question(question: str) -> str:
    """Normalize whitespace and strip control characters while preserving question content as data."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", question)
    return re.sub(r"\s+", " ", cleaned).strip()


def contains_prompt_injection_signal(text: str) -> bool:
    """Detect common instruction-override attempts so telemetry/logging can flag untrusted input."""
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in INJECTION_PATTERNS)


def parse_and_validate_llm_output(raw_text: str, allowed_source_ids: Iterable[str]) -> LLMStructuredOutput:
    """Parse JSON from LLM output and verify every citation ID exists in retrieved sources."""
    allowed = set(allowed_source_ids)
    candidate = raw_text.strip()

    # Strip optional markdown JSON fences if a small model wraps its JSON response.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fence_match:
        candidate = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", candidate, re.DOTALL)
        if brace_match:
            candidate = brace_match.group(0)

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise CitationValidationError("Respons model tidak berbentuk JSON yang valid.") from exc

    try:
        parsed = LLMStructuredOutput.model_validate(payload)
    except Exception as exc:
        raise CitationValidationError(f"Skema respons model tidak valid: {exc}") from exc

    # Reject any citation ID not returned by retrieval
    invalid_ids = [c.source_id for c in parsed.citations if c.source_id not in allowed]
    if invalid_ids:
        raise CitationValidationError(
            f"Sitasi tidak valid ditemukan di luar hasil retrieval: {', '.join(sorted(set(invalid_ids)))}"
        )

    # Reject inline bracket citations like [source_id] that reference unknown IDs
    inline_tags = re.findall(r"\[([A-Za-z0-9][A-Za-z0-9_-]{0,60})\]", parsed.answer)
    cited_ids = {citation.source_id for citation in parsed.citations}
    invalid_inline = [tag for tag in inline_tags if tag not in cited_ids]
    if invalid_inline:
        raise CitationValidationError(
            f"Penanda sitasi inline tidak valid: {', '.join(sorted(set(invalid_inline)))}"
        )

    if parsed.grounded and not parsed.citations:
        raise CitationValidationError("Jawaban terverifikasi wajib menyertakan minimal satu sitasi sumber.")

    return parsed
