from pathlib import Path
import re
import time
from xml.sax.saxutils import escape, quoteattr

import httpx

from .stt import DOMAIN_INITIAL_PROMPT, STTProviderError, STTTimeoutError
from .tts import TTSSynthesisError, normalize_text_for_speech

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class GroqSTT:
    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key.strip()
        self.model_name = model

    @property
    def is_ready(self) -> bool:
        return bool(self._api_key)

    async def transcribe(self, wav_path: Path, timeout_seconds: float) -> tuple[str, float]:
        if not self.is_ready:
            raise STTProviderError("Layanan transkripsi belum dikonfigurasi.")

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                response = await client.post(
                    f"{GROQ_BASE_URL}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    data={
                        "model": self.model_name,
                        "language": "id",
                        "prompt": DOMAIN_INITIAL_PROMPT,
                        "response_format": "json",
                        "temperature": "0",
                    },
                    files={"file": ("recording.wav", wav_path.read_bytes(), "audio/wav")},
                )
                response.raise_for_status()
                transcript = response.json()["text"]
                if not isinstance(transcript, str):
                    raise ValueError("Invalid transcript")
        except httpx.TimeoutException as exc:
            raise STTTimeoutError("Transkripsi melebihi batas waktu.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                raise STTProviderError("Kuota transkripsi sedang penuh. Kamu bisa mengetik pertanyaan.", 429) from exc
            raise STTProviderError("Layanan transkripsi sedang tidak dapat digunakan.") from exc
        except (httpx.RequestError, KeyError, TypeError, ValueError) as exc:
            raise STTProviderError("Layanan transkripsi gagal merespons.") from exc

        return transcript.strip(), (time.perf_counter() - started) * 1000


class AzureSpeechTTS:
    media_type = "audio/mpeg"

    def __init__(self, api_key: str, region: str, voice: str) -> None:
        self._api_key = api_key.strip()
        self._region = region.strip().lower()
        self.model_name = voice.strip()

    @property
    def is_ready(self) -> bool:
        return bool(self._api_key and re.fullmatch(r"[a-z0-9-]+", self._region) and self.model_name)

    async def synthesize(self, text: str, timeout_seconds: float) -> tuple[bytes, float]:
        if not self.is_ready:
            raise TTSSynthesisError("Layanan suara belum dikonfigurasi.")

        spoken_text = normalize_text_for_speech(text)
        if not spoken_text:
            raise TTSSynthesisError("Teks untuk audio kosong.", 400)

        ssml = (
            '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="id-ID">'
            f"<voice name={quoteattr(self.model_name)}>{escape(spoken_text)}</voice></speak>"
        )
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                response = await client.post(
                    f"https://{self._region}.tts.speech.microsoft.com/cognitiveservices/v1",
                    headers={
                        "Ocp-Apim-Subscription-Key": self._api_key,
                        "Content-Type": "application/ssml+xml",
                        "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3",
                    },
                    content=ssml.encode("utf-8"),
                )
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise TTSSynthesisError("Sintesis audio melebihi batas waktu.", 504) from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 429:
                raise TTSSynthesisError("Kuota audio sedang penuh. Jawaban teks tetap tersedia.", 429) from exc
            raise TTSSynthesisError("Layanan suara sedang tidak dapat digunakan.") from exc
        except httpx.RequestError as exc:
            raise TTSSynthesisError("Layanan suara gagal merespons.") from exc

        audio = response.content
        if len(audio) <= 32 or not (audio.startswith(b"ID3") or audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0):
            raise TTSSynthesisError("Layanan suara tidak mengembalikan audio yang valid.")
        return audio, (time.perf_counter() - started) * 1000
