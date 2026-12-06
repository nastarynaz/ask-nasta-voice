"""FastAPI application entrypoint for Ask Nasta Voice."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import time

logger = logging.getLogger("ask_nasta_voice")

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from .config import Settings, get_settings
from .espeak_tts import ESpeakTTS
from .guardrails import (
    AudioValidationError,
    CitationValidationError,
    convert_to_wav_16k_mono,
    inspect_wav_metrics,
    parse_and_validate_llm_output,
    sanitize_user_question,
    validate_audio_upload,
)
from .llm import LLMProvider, LLMProviderError, SYSTEM_PROMPT, build_grounded_user_prompt, create_llm_provider
from .retrieval import PortfolioRetriever
from .schemas import (
    AskRequest,
    AskResponse,
    AskTimings,
    HealthResponse,
    PortfolioSourceItem,
    STTResponse,
    TTSRequest,
)
from .speech_api import AzureSpeechTTS, GroqSTT
from .stt import LocalWhisperSTT, STTProviderError, STTTimeoutError
from .tts import LocalPiperTTS, TTSSynthesisError, normalize_text_for_speech

ABSTENTION_TEXT = (
    "Informasi ini belum tersedia di sumber portofolio Nasta."
)


class ServiceRegistry:
    """Holds singleton service instances bound to app lifecycle."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.retriever = PortfolioRetriever(settings.portfolio_data_path)
        if settings.stt_provider == "groq":
            self.stt = GroqSTT(settings.groq_api_key, settings.groq_stt_model)
        else:
            self.stt = LocalWhisperSTT(
                model_size=settings.whisper_model,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
                cache_dir=settings.whisper_cache_dir,
            )
        if settings.tts_provider in {"azure", "auto"}:
            azure = AzureSpeechTTS(
                settings.azure_speech_key, settings.azure_speech_region, settings.azure_speech_voice
            )
            self.tts = azure if settings.tts_provider == "azure" or azure.is_ready else ESpeakTTS(settings.ffmpeg_binary)
        else:
            self.tts = LocalPiperTTS(
                model_name=settings.piper_model_name,
                cache_dir=settings.piper_cache_dir,
            )
        self.llm: LLMProvider = create_llm_provider(settings)


_registry: ServiceRegistry | None = None


def get_registry(settings: Settings = Depends(get_settings)) -> ServiceRegistry:
    global _registry
    if _registry is None:
        _registry = ServiceRegistry(settings)
    return _registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    reg = get_registry(settings)
    # Non-blocking background preload on startup so /health responds immediately during first-run downloads
    if os.getenv("PRELOAD_MODELS", "0") == "1":
        def _preload_bg() -> None:
            try:
                if isinstance(reg.stt, LocalWhisperSTT):
                    reg.stt.preload()
            except Exception as exc:
                logger.warning("STT preload failed (will lazy-load on request): %s", exc)
            if settings.tts_enabled and isinstance(reg.tts, LocalPiperTTS):
                try:
                    reg.tts.preload()
                except Exception as exc:
                    logger.warning("TTS preload failed (will lazy-load on request): %s", exc)

        threading.Thread(target=_preload_bg, daemon=True).start()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-TTS-Latency-Ms", "X-TTS-Model"],
    )

    @app.middleware("http")
    async def prevent_response_caching(request: Request, call_next):
        response = await call_next(request)
        if request.method == "POST":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health", response_model=HealthResponse)
    async def health(reg: ServiceRegistry = Depends(get_registry)) -> HealthResponse:
        llm_ready = await reg.llm.is_ready()
        if isinstance(reg.tts, LocalPiperTTS):
            ready_to_speak = reg.tts.is_loaded
        else:
            ready_to_speak = not isinstance(reg.tts, AzureSpeechTTS) or reg.tts.is_ready
        tts_ready = reg.settings.tts_enabled and ready_to_speak
        stt_ready = reg.stt.is_ready if isinstance(reg.stt, GroqSTT) else reg.stt.is_loaded
        overall = "ok" if (llm_ready and reg.retriever.count > 0) else "degraded"
        return HealthResponse(
            status=overall,
            stt_model=reg.stt.model_name,
            stt_ready=stt_ready,
            tts_model=reg.tts.model_name,
            tts_ready=tts_ready,
            llm_provider=reg.llm.provider_name,
            llm_model=reg.llm.model_name,
            llm_ready=llm_ready,
            sources_count=reg.retriever.count,
        )

    @app.get("/api/sources", response_model=list[PortfolioSourceItem])
    async def list_sources(reg: ServiceRegistry = Depends(get_registry)) -> list[PortfolioSourceItem]:
        return reg.retriever.list_sources()

    @app.post("/api/stt", response_model=STTResponse)
    async def transcribe_audio(
        file: UploadFile = File(...),
        reg: ServiceRegistry = Depends(get_registry),
    ) -> STTResponse:
        try:
            raw_bytes = await file.read(reg.settings.max_audio_bytes + 1)
        finally:
            await file.close()
        try:
            validate_audio_upload(
                filename=file.filename,
                content_type=file.content_type,
                size_bytes=len(raw_bytes),
                max_bytes=reg.settings.max_audio_bytes,
            )
        except AudioValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc

        suffix = Path(file.filename or "recording.webm").suffix or ".webm"
        # Use ephemeral temp directory and always delete temporary audio immediately in finally
        with tempfile.TemporaryDirectory(prefix="ask_nasta_stt_") as tmpdir:
            raw_path = Path(tmpdir) / f"input{suffix}"
            wav_path = Path(tmpdir) / "normalized.wav"
            try:
                raw_path.write_bytes(raw_bytes)
                await run_in_threadpool(
                    convert_to_wav_16k_mono, raw_path, wav_path,
                    reg.settings.max_audio_seconds, reg.settings.ffmpeg_binary
                )
                duration_ms = inspect_wav_metrics(
                    wav_path,
                    min_seconds=reg.settings.min_audio_seconds,
                    max_seconds=reg.settings.max_audio_seconds,
                    silence_rms=reg.settings.silence_rms_threshold,
                )
                transcript, stt_ms = await reg.stt.transcribe(
                    wav_path, timeout_seconds=reg.settings.whisper_timeout_seconds
                )
            except AudioValidationError as exc:
                raise HTTPException(
                    status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}
                ) from exc
            except STTTimeoutError as exc:
                raise HTTPException(
                    status_code=504, detail={"code": "STT_TIMEOUT", "message": str(exc)}
                ) from exc
            except STTProviderError as exc:
                raise HTTPException(
                    status_code=exc.status_code, detail={"code": "STT_UNAVAILABLE", "message": str(exc)}
                ) from exc
            finally:
                for p in (raw_path, wav_path):
                    if p.exists():
                        p.unlink(missing_ok=True)

        if not transcript.strip():
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "EMPTY_TRANSCRIPT",
                    "message": "Suara tidak menghasilkan kata yang dapat dikenali. Coba bicara lebih jelas atau ketik pertanyaan.",
                },
            )

        return STTResponse(
            transcript=transcript,
            duration_ms=duration_ms,
            stt_latency_ms=round(stt_ms, 2),
            model=reg.stt.model_name,
        )

    def retrieve_question(req: AskRequest, reg: ServiceRegistry) -> tuple[str, list[PortfolioSourceItem], float]:
        clean_question = sanitize_user_question(req.question)
        if len(clean_question) < 2:
            raise HTTPException(status_code=400, detail={"code": "EMPTY_QUESTION", "message": "Pertanyaan terlalu pendek."})

        # Retrieval stage
        t_ret0 = time.perf_counter()
        sources = reg.retriever.retrieve(
            clean_question,
            top_k=reg.settings.retrieval_top_k,
            min_score=reg.settings.retrieval_min_score,
        )
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0
        return clean_question, sources, retrieval_ms

    async def answer_question(
        reg: ServiceRegistry, clean_question: str, sources: list[PortfolioSourceItem], retrieval_ms: float
    ) -> AskResponse:
        if not sources:
            return AskResponse(
                answer=ABSTENTION_TEXT,
                spoken_preview=normalize_text_for_speech(ABSTENTION_TEXT),
                grounded=False,
                abstention_reason="INSUFFICIENT_EVIDENCE",
                citations=[],
                sources=[],
                provider=reg.llm.provider_name,
                model=reg.llm.model_name,
                timings=AskTimings(retrieval_ms=round(retrieval_ms, 2), llm_ms=0.0),
            )

        user_prompt = build_grounded_user_prompt(clean_question, sources)

        t_llm0 = time.perf_counter()
        try:
            raw_llm = await reg.llm.generate_raw(SYSTEM_PROMPT, user_prompt)
        except LLMProviderError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"code": "LLM_UNAVAILABLE", "message": str(exc)},
            ) from exc
        llm_ms = (time.perf_counter() - t_llm0) * 1000.0

        allowed_ids = [s.id for s in sources]
        try:
            validated = parse_and_validate_llm_output(raw_llm, allowed_ids)
        except CitationValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INVALID_CITATIONS",
                    "message": "Jawaban model gagal diverifikasi. Coba ajukan ulang pertanyaan.",
                },
            ) from exc

        if not validated.grounded:
            return AskResponse(
                answer=ABSTENTION_TEXT,
                spoken_preview=normalize_text_for_speech(ABSTENTION_TEXT),
                grounded=False,
                abstention_reason="MODEL_ABSTAINED_INSUFFICIENT_SOURCE",
                citations=[],
                sources=sources,
                provider=reg.llm.provider_name,
                model=reg.llm.model_name,
                timings=AskTimings(retrieval_ms=round(retrieval_ms, 2), llm_ms=round(llm_ms, 2)),
            )

        return AskResponse(
            answer=validated.answer,
            spoken_preview=normalize_text_for_speech(validated.answer),
            grounded=True,
            citations=validated.citations,
            sources=sources,
            provider=reg.llm.provider_name,
            model=reg.llm.model_name,
            timings=AskTimings(retrieval_ms=round(retrieval_ms, 2), llm_ms=round(llm_ms, 2)),
        )

    @app.post("/api/ask", response_model=AskResponse)
    async def ask_portfolio(
        req: AskRequest, request: Request, reg: ServiceRegistry = Depends(get_registry)
    ):
        question, sources, retrieval_ms = retrieve_question(req, reg)
        if "application/x-ndjson" not in request.headers.get("accept", ""):
            return await answer_question(reg, question, sources, retrieval_ms)

        async def events():
            if sources:
                yield '{"stage":"answering"}\n'
            try:
                result = await answer_question(reg, question, sources, retrieval_ms)
            except HTTPException as exc:
                yield json.dumps({"error": exc.detail["message"]}) + "\n"
                return
            yield json.dumps({"result": result.model_dump()}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})

    @app.post("/api/tts")
    async def synthesize_speech(
        req: TTSRequest,
        reg: ServiceRegistry = Depends(get_registry),
    ) -> Response:
        if not reg.settings.tts_enabled:
            raise HTTPException(
                status_code=503,
                detail={"code": "TTS_DISABLED", "message": "Layanan TTS sedang dinonaktifkan di server."},
            )
        try:
            audio_bytes, tts_ms = await reg.tts.synthesize(
                req.text, timeout_seconds=reg.settings.tts_timeout_seconds
            )
        except TTSSynthesisError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"code": "TTS_FAILED", "message": str(exc)},
            ) from exc

        return Response(
            content=audio_bytes,
            media_type=reg.tts.media_type,
            headers={
                "X-TTS-Latency-Ms": f"{tts_ms:.2f}",
                "X-TTS-Model": reg.tts.model_name,
                "Cache-Control": "no-store",
            },
        )

    return app


app = create_app()
