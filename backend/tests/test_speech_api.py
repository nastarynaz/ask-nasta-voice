import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import GroqEvidenceProvider, SYSTEM_PROMPT
from app.main import ServiceRegistry, create_app, get_registry
from app.speech_api import AzureSpeechTTS, GroqSTT
from app.stt import STTProviderError
from app.tts import TTSSynthesisError


def mock_http(monkeypatch, respond):
    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_type(
        transport=httpx.MockTransport(respond), **kwargs
    ))


def test_public_audio_works_without_azure_or_a_browser_voice():
    pytest.importorskip("espeakng_loader")
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    settings = Settings(
        tts_provider="auto", azure_speech_key="", azure_speech_region="",
        ffmpeg_binary=ffmpeg.get_ffmpeg_exe(),
    )
    registry = ServiceRegistry(settings)
    app = create_app()
    app.dependency_overrides[get_registry] = lambda: registry
    response = TestClient(app).post("/api/tts", json={"text": "Kapanin membandingkan empat opsi diskon."})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert response.headers["x-tts-model"] == "espeak-ng-id"
    assert response.headers["cache-control"] == "no-store"
    assert response.content.startswith(b"ID3")
    assert len(response.content) > 10000


@pytest.mark.asyncio
async def test_groq_stt_uploads_normalized_audio_and_returns_text(monkeypatch, tmp_path):
    wav = tmp_path / "input.wav"
    wav.write_bytes(b"RIFF test fixture")

    def respond(request):
        assert request.url.path == "/openai/v1/audio/transcriptions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert b'filename="recording.wav"' in request.content
        assert b"RIFF test fixture" in request.content
        return httpx.Response(200, json={"text": " Apa kontribusi Nasta? "})

    mock_http(monkeypatch, respond)
    text, elapsed = await GroqSTT("test-key", "whisper-large-v3-turbo").transcribe(wav, 5)
    assert text == "Apa kontribusi Nasta?"
    assert elapsed >= 0


@pytest.mark.asyncio
async def test_cloud_speech_reports_provider_quota_without_echoing_errors(monkeypatch, tmp_path):
    wav = tmp_path / "input.wav"
    wav.write_bytes(b"test")
    mock_http(monkeypatch, lambda request: httpx.Response(429, text="internal detail"))
    with pytest.raises(STTProviderError) as stt:
        await GroqSTT("test-key", "whisper-large-v3-turbo").transcribe(wav, 5)
    with pytest.raises(TTSSynthesisError) as tts:
        await AzureSpeechTTS("test-key", "southeastasia", "id-ID-GadisNeural").synthesize("Tes", 5)
    assert stt.value.status_code == tts.value.status_code == 429
    assert "internal detail" not in str(stt.value) + str(tts.value)


@pytest.mark.asyncio
async def test_azure_speech_escapes_text_and_preserves_playable_format(monkeypatch):
    mp3 = b"ID3" + b"x" * 64

    def respond(request):
        assert request.url.host == "southeastasia.tts.speech.microsoft.com"
        assert request.headers["x-microsoft-outputformat"] == "audio-24khz-48kbitrate-mono-mp3"
        assert b"PCA" not in request.content
        assert b"&amp;" in request.content
        return httpx.Response(200, content=mp3)

    mock_http(monkeypatch, respond)
    tts = AzureSpeechTTS("test-key", "southeastasia", "id-ID-GadisNeural")
    audio, duration = await tts.synthesize("PCA & metode", 5)
    assert audio == mp3 and duration >= 0
    assert tts.media_type == "audio/mpeg"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["1:method", "5:made_up"])
async def test_groq_answer_only_renders_known_evidence(monkeypatch, key):
    def respond(request):
        payload = json.loads(request.content)
        config = payload["response_format"]["json_schema"]
        assert config["strict"] is True
        assert "1:method" in config["schema"]["properties"]["evidence"]["items"]["enum"]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"evidence": [key]})}}]})

    mock_http(monkeypatch, respond)
    prompt = json.dumps({"question": "Bagaimana Kapanin bekerja?", "sources": [{
        "source_id": "kapanin",
        "method": "Kapanin membandingkan opsi diskon.",
        "personal_contribution": "Nasta ikut mengembangkan prototipe.",
        "results": "Prototipe selesai.",
        "interpretation_limits": "Data simulasi.",
    }]})
    raw = await GroqEvidenceProvider("test-key", "openai/gpt-oss-20b", 5).generate_raw(SYSTEM_PROMPT, prompt)
    if key == "1:method":
        assert json.loads(raw)["answer"] == "Kapanin membandingkan opsi diskon. [kapanin]"
    else:
        assert raw == ""
