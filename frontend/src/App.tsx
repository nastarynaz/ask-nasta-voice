import { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  ExternalLink,
  Loader2,
  Mic,
  Pause,
  Play,
  RotateCcw,
  Send,
  ShieldCheck,
  Square,
  Volume2,
} from 'lucide-react'
import { askPortfolio, fetchHealth, synthesizeSpeech, transcribeAudio } from './api'
import type { AskResponse, HealthResponse, LatencyMetrics, PipelineStage } from './types'

const SAMPLE_QUESTIONS = [
  'Bagaimana model Kapanin memilih diskon?',
  'Apa metode yang digunakan pada proyek Alberta Wildfire?',
  'Bagaimana alur kerja Keras dan OpenCV di Drowsiness Detection?',
  'Ceritakan kontribusi Nasta di TIBA Protocol dan hasil hackathon-nya.',
]

const PIPELINE_STEPS: { id: PipelineStage; label: string }[] = [
  { id: 'recording', label: 'Merekam' },
  { id: 'transcribing', label: 'Mentranskripsi' },
  { id: 'retrieving', label: 'Mencari sumber' },
  { id: 'answering', label: 'Menyusun jawaban' },
  { id: 'synthesizing_audio', label: 'Menyiapkan audio' },
]

function formatDuration(seconds: number): string {
  const m = Math.floor(seconds / 60)
  const s = seconds % 60
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

function getMicErrorMessage(err: unknown): string {
  if (err instanceof DOMException) {
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      return 'Izin mikrofon ditolak oleh browser. Aktifkan izin mikrofon di pengaturan situs, atau ketik pertanyaan langsung di kotak teks di bawah.'
    }
    if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      return 'Perangkat mikrofon tidak ditemukan. Kamu tetap bisa mengetik pertanyaan tanpa mikrofon.'
    }
    if (err.name === 'NotReadableError') {
      return 'Mikrofon sedang digunakan aplikasi lain. Tutup aplikasi tersebut atau gunakan mode ketik.'
    }
  }
  return 'Gagal mengakses mikrofon. Kamu tetap bisa mengetik pertanyaan di kotak teks.'
}

export default function App() {
  const [stage, setStage] = useState<PipelineStage>('idle')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)

  const [transcript, setTranscript] = useState('')
  const [inputMode, setInputMode] = useState<'voice' | 'text'>('text')
  const [recordingSeconds, setRecordingSeconds] = useState(0)

  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [ttsWarning, setTtsWarning] = useState<string | null>(null)
  const [answerData, setAnswerData] = useState<AskResponse | null>(null)
  const [highlightedSourceId, setHighlightedSourceId] = useState<string | null>(null)

  const [audioUrl, setAudioUrl] = useState<string | null>(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const [metrics, setMetrics] = useState<LatencyMetrics>({
    sttMs: null,
    retrievalMs: null,
    llmMs: null,
    ttsMs: null,
  })

  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const audioChunksRef = useRef<BlobPart[]>([])
  const timerRef = useRef<number | null>(null)
  const audioElRef = useRef<HTMLAudioElement | null>(null)

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h)
        setHealthError(null)
      })
      .catch(() => {
        setHealthError(
          'Backend belum terhubung. Buka demo lokal untuk merekam, bertanya, dan memutar jawaban.',
        )
      })
  }, [])

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current)
      mediaStreamRef.current?.getTracks().forEach((t) => t.stop())
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
  }, [audioUrl])

  function resetAudioPlayback() {
    if (audioElRef.current) {
      audioElRef.current.pause()
      audioElRef.current.currentTime = 0
    }
    setIsPlaying(false)
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl)
      setAudioUrl(null)
    }
  }

  async function handleStartRecording() {
    setErrorMsg(null)
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setErrorMsg('Browser ini tidak mendukung perekaman audio. Silakan ketik pertanyaan di bawah.')
      return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      mediaStreamRef.current = stream
      audioChunksRef.current = []

      const preferredMime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : ''

      const recorder = preferredMime
        ? new MediaRecorder(stream, { mimeType: preferredMime })
        : new MediaRecorder(stream)

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          audioChunksRef.current.push(ev.data)
        }
      }

      recorder.onstop = async () => {
        if (timerRef.current !== null) {
          window.clearInterval(timerRef.current)
          timerRef.current = null
        }
        stream.getTracks().forEach((t) => t.stop())
        mediaStreamRef.current = null

        const mime = recorder.mimeType || 'audio/webm'
        const blob = new Blob(audioChunksRef.current, { type: mime })
        if (blob.size === 0) {
          setStage('error')
          setErrorMsg('Rekaman audio kosong. Silakan rekam ulang atau ketik pertanyaan.')
          return
        }

        setStage('transcribing')
        try {
          const ext = mime.includes('mp4') ? 'mp4' : mime.includes('ogg') ? 'ogg' : mime.includes('wav') ? 'wav' : 'webm'
          const sttResult = await transcribeAudio(blob, `recording.${ext}`)
          setTranscript(sttResult.transcript)
          setInputMode('voice')
          setMetrics((prev) => ({
            ...prev,
            sttMs: Math.round(sttResult.stt_latency_ms),
          }))
          setStage('transcript_ready')
        } catch (err) {
          setStage('error')
          setErrorMsg(err instanceof Error ? err.message : 'Gagal mentranskripsikan suara.')
        }
      }

      mediaRecorderRef.current = recorder
      setRecordingSeconds(0)
      setStage('recording')
      recorder.start(250)
      const startedAt = performance.now()
      timerRef.current = window.setInterval(() => {
        const elapsed = performance.now() - startedAt
        setRecordingSeconds(Math.floor(elapsed / 1000))
        if (elapsed >= 44_500) handleStopRecording()
      }, 100)
    } catch (err) {
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop())
      mediaStreamRef.current = null
      setStage('error')
      setErrorMsg(getMicErrorMessage(err))
    }
  }

  function handleStopRecording() {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop()
    }
  }

  async function handleSubmitQuestion(overrideText?: string) {
    const query = (overrideText ?? transcript).trim()
    if (query.length < 2) {
      setErrorMsg('Masukkan atau rekam pertanyaan minimal 2 karakter sebelum mengirim.')
      return
    }
    if (overrideText !== undefined) {
      setTranscript(overrideText)
      setInputMode('text')
    }

    setErrorMsg(null)
    setTtsWarning(null)
    setAnswerData(null)
    setHighlightedSourceId(null)
    resetAudioPlayback()

    setStage('retrieving')
    try {
      const qaResult = await askPortfolio(query, inputMode, () => setStage('answering'))
      setAnswerData(qaResult)
      setMetrics((prev) => ({
        ...prev,
        retrievalMs: Math.round(qaResult.timings.retrieval_ms),
        llmMs: Math.round(qaResult.timings.llm_ms),
        ttsMs: null,
      }))

      // Stage 5: TTS synthesis (non-blocking for answer readability)
      setStage('synthesizing_audio')
      try {
        const { blob, ttsLatencyMs } = await synthesizeSpeech(qaResult.answer)
        const url = URL.createObjectURL(blob)
        setAudioUrl(url)
        setMetrics((prev) => ({
          ...prev,
          ttsMs: ttsLatencyMs !== null ? Math.round(ttsLatencyMs) : null,
        }))
        setStage('ready')
      } catch (ttsErr) {
        setTtsWarning(
          ttsErr instanceof Error
            ? `${ttsErr.message} Kamu tetap bisa membaca jawaban lengkap di bawah.`
            : 'Audio TTS gagal disiapkan. Jawaban tetap tersedia dalam format teks.',
        )
        setStage('ready')
      }
    } catch (err) {
      setStage('error')
      setErrorMsg(err instanceof Error ? err.message : 'Terjadi kesalahan saat memproses pertanyaan.')
    }
  }

  function handlePlayAudio() {
    if (!audioElRef.current || !audioUrl) return
    audioElRef.current.play().then(
      () => setIsPlaying(true),
      () => setTtsWarning('Browser memblokir pemutaran otomatis. Tekan Putar lagi untuk mendengarkan.'),
    )
  }

  function handlePauseAudio() {
    if (!audioElRef.current) return
    audioElRef.current.pause()
    setIsPlaying(false)
  }

  function handleReplayAudio() {
    if (!audioElRef.current || !audioUrl) return
    audioElRef.current.currentTime = 0
    handlePlayAudio()
  }

  const isBusy =
    stage === 'recording' ||
    stage === 'transcribing' ||
    stage === 'retrieving' ||
    stage === 'answering' ||
    stage === 'synthesizing_audio'

  return (
    <div className="min-h-screen bg-white text-[#3f2227]">
      {/* Top Navbar matching nasta.dev minimalist white + maroon accent */}
      <header className="border-b border-[#d3c3c6] bg-white/95 backdrop-blur-sm sticky top-0 z-20">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="inline-flex h-9 w-9 items-center justify-center rounded-lg bg-[#723d46] text-sm font-extrabold tracking-tight text-white">
              RR
            </span>
            <div>
              <h1 className="text-base font-bold tracking-tight text-[#3f2227] sm:text-lg">
                Ask Nasta Voice
              </h1>
              <p className="text-xs text-[#a17d83]">
                Asisten Suara Portofolio Terverifikasi · Referensi{' '}
                <a
                  href="https://nasta.dev"
                  target="_blank"
                  rel="noreferrer"
                  className="font-semibold text-[#723d46] underline decoration-[#d3c3c6] hover:text-[#683840]"
                >
                  nasta.dev
                </a>
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-medium ${
                health?.status === 'ok'
                  ? 'border-[#d3c3c6] bg-[#f1eced] text-[#3f2227]'
                  : 'border-[#d3c3c6] bg-white text-[#a17d83]'
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5 text-[#723d46]" />
              {health ? `${health.sources_count} sumber · ${health.llm_model}` : healthError ? 'Backend offline' : 'Menghubungkan...'}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-6 px-4 py-8 sm:px-6">
        {healthError && (
          <div
            role="status"
            className="flex items-start gap-3 rounded-xl border border-[#d3c3c6] bg-[#f1eced] p-4 text-sm text-[#3f2227]"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#723d46]" />
            <div>
              <p className="font-semibold">Demo lokal</p>
              <p className="text-[#683840]">{healthError}</p>
              {location.hostname !== 'localhost' && location.hostname !== '127.0.0.1' && (
                <a className="mt-1 inline-block font-semibold underline" href="http://localhost:3000">
                  Buka localhost:3000
                </a>
              )}
            </div>
          </div>
        )}

        {/* Pipeline Status Strip */}
        <section
          aria-label="Status pipeline"
          className="rounded-2xl border border-[#d3c3c6] bg-[#f1eced]/60 p-4"
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-[#723d46]">
              Status Proses
            </span>
            <span role="status" className="text-xs font-medium text-[#683840]" data-testid="pipeline-status">
              {stage === 'idle' && 'Siap merekam atau menerima teks'}
              {stage === 'recording' && `Merekam (${formatDuration(recordingSeconds)} / 00:45)`}
              {stage === 'transcribing' && 'Mentranskripsi suara (faster-whisper lokal)...'}
              {stage === 'transcript_ready' && 'Transkrip siap — periksa atau edit sebelum mengirim'}
              {stage === 'retrieving' && 'Mencari sumber portofolio terverifikasi...'}
              {stage === 'answering' && 'Menyusun jawaban bersitasi...'}
              {stage === 'synthesizing_audio' && 'Menyiapkan audio bahasa Indonesia (Piper TTS)...'}
              {stage === 'ready' && (audioUrl ? 'Jawaban siap dibaca dan diputar' : 'Jawaban siap dibaca')}
              {stage === 'error' && 'Terjadi kendala — periksa pesan di bawah'}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
            {PIPELINE_STEPS.map((step) => {
              const active = stage === step.id
              return (
                <div
                  key={step.id}
                  className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs font-semibold transition ${
                    active
                      ? 'border-[#723d46] bg-[#723d46] text-white shadow-sm'
                      : 'border-[#d3c3c6] bg-white text-[#683840]'
                  }`}
                >
                  {active ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" />
                  ) : (
                    <span className="h-2 w-2 rounded-full bg-[#d3c3c6] shrink-0" />
                  )}
                  <span className="truncate">{step.label}</span>
                </div>
              )
            })}
          </div>
        </section>

        {/* Panel 1: Voice Capture + Editable Transcript (Separate Element) */}
        <section
          aria-labelledby="transcript-heading"
          className="rounded-2xl border border-[#d3c3c6] bg-white p-5 shadow-xs sm:p-6"
        >
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 id="transcript-heading" className="text-lg font-bold text-[#3f2227]">
                1. Pertanyaan & Transkrip (Dapat Diedit)
              </h2>
              <p className="text-sm text-[#683840]">
                Rekam pertanyaan bahasa Indonesia lalu koreksi transkrip bila perlu, atau ketik langsung tanpa mikrofon.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleStartRecording}
                disabled={isBusy || Boolean(healthError)}
                className="inline-flex items-center gap-2 rounded-xl bg-[#723d46] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-[#683840] disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Mic className="h-4 w-4" />
                Rekam
              </button>

              <button
                type="button"
                onClick={handleStopRecording}
                disabled={stage !== 'recording'}
                className="inline-flex items-center gap-2 rounded-xl border border-[#723d46] bg-white px-4 py-2.5 text-sm font-semibold text-[#723d46] transition hover:bg-[#f1eced] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Square className="h-4 w-4 fill-current" />
                Berhenti
              </button>
            </div>
          </div>

          <div className="mt-4">
            <label htmlFor="transcript-input" className="mb-1.5 block text-xs font-semibold text-[#723d46]">
              Transkrip Pertanyaan ({inputMode === 'voice' ? 'hasil STT — silakan koreksi bila ada salah eja' : 'mode teks'})
            </label>
            <textarea
              id="transcript-input"
              rows={3}
              maxLength={600}
              value={transcript}
              onChange={(e) => {
                setTranscript(e.target.value)
                if (stage === 'idle' || stage === 'ready' || stage === 'error') {
                  setInputMode('text')
                }
              }}
              placeholder="Contoh: Bagaimana model Kapanin memilih diskon?"
              className="w-full rounded-xl border border-[#d3c3c6] bg-[#f1eced]/35 p-3.5 text-sm text-[#3f2227] placeholder:text-[#a17d83] focus:border-[#723d46] focus:bg-white focus:outline-none"
            />
          </div>

          <div className="mt-3 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex flex-wrap gap-1.5">
              {SAMPLE_QUESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  disabled={isBusy}
                  onClick={() => {
                    setTranscript(q)
                    setInputMode('text')
                  }}
                  className="rounded-lg border border-[#d3c3c6] bg-[#f1eced]/70 px-2.5 py-1 text-xs font-medium text-[#3f2227] transition hover:border-[#723d46] hover:bg-[#f1eced] disabled:opacity-50"
                >
                  {q}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => handleSubmitQuestion()}
              disabled={isBusy || Boolean(healthError) || transcript.trim().length < 2}
              className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-[#723d46] px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-[#683840] disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Send className="h-4 w-4" />
              Kirim
            </button>
          </div>

          {errorMsg && (
            <div
              role="alert"
              className="mt-4 flex items-start gap-2.5 rounded-xl border border-[#723d46]/40 bg-[#f1eced] p-3.5 text-sm text-[#3f2227]"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#723d46]" />
              <span>{errorMsg}</span>
            </div>
          )}
        </section>

        {/* Panel 2: Grounded Answer & Audio Controls (Separate Element) */}
        <section
          aria-labelledby="answer-heading"
          className="rounded-2xl border border-[#d3c3c6] bg-white p-5 shadow-xs sm:p-6"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-2.5">
              <h2 id="answer-heading" className="text-lg font-bold text-[#3f2227]">
                2. Jawaban & Pemutar Suara
              </h2>
              {answerData && (
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                    answerData.grounded
                      ? 'bg-[#f1eced] text-[#723d46]'
                      : 'border border-[#d3c3c6] bg-white text-[#683840]'
                  }`}
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {answerData.grounded ? 'Terverifikasi dengan Sitasi' : 'Bukti Belum Cukup'}
                </span>
              )}
            </div>

            {/* Audio controls: Putar, Jeda, Putar Ulang */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handlePlayAudio}
                disabled={!audioUrl || isPlaying}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#723d46] px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-[#683840] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Play className="h-3.5 w-3.5" />
                Putar
              </button>
              <button
                type="button"
                onClick={handlePauseAudio}
                disabled={!audioUrl || !isPlaying}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#d3c3c6] bg-white px-3.5 py-2 text-xs font-semibold text-[#3f2227] transition hover:bg-[#f1eced] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Pause className="h-3.5 w-3.5" />
                Jeda
              </button>
              <button
                type="button"
                onClick={handleReplayAudio}
                disabled={!audioUrl}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#d3c3c6] bg-white px-3.5 py-2 text-xs font-semibold text-[#3f2227] transition hover:bg-[#f1eced] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Putar Ulang
              </button>
            </div>
          </div>

          {audioUrl && (
            <audio
              ref={audioElRef}
              src={audioUrl}
              onEnded={() => setIsPlaying(false)}
              onPause={() => setIsPlaying(false)}
              onPlay={() => setIsPlaying(true)}
              className="hidden"
            />
          )}

          {ttsWarning && (
            <div
              role="status"
              className="mt-3 flex items-start gap-2 rounded-xl border border-[#d3c3c6] bg-[#f1eced] p-3 text-xs text-[#683840]"
            >
              <Volume2 className="mt-0.5 h-4 w-4 shrink-0 text-[#723d46]" />
              <span>{ttsWarning}</span>
            </div>
          )}

          <div className="mt-4 rounded-xl border border-[#d3c3c6] bg-[#f1eced]/40 p-4">
            {answerData ? (
              <>
                <p className="whitespace-pre-line text-base leading-relaxed text-[#3f2227]">
                  {answerData.answer}
                </p>

                {answerData.citations.length > 0 && (
                  <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-[#d3c3c6] pt-3">
                    <span className="text-xs font-semibold text-[#683840]">Sitasi:</span>
                    {answerData.citations.map((cit) => (
                      <button
                        key={cit.source_id}
                        type="button"
                        onClick={() => setHighlightedSourceId(cit.source_id)}
                        className="rounded-full border border-[#723d46]/30 bg-white px-3 py-1 text-xs font-semibold text-[#723d46] transition hover:bg-[#723d46] hover:text-white"
                        title={cit.evidence_note}
                      >
                        [{cit.source_id}]
                      </button>
                    ))}
                  </div>
                )}

                <div className="mt-3 flex flex-wrap gap-3 text-xs text-[#a17d83]">
                  <span>Provider: {answerData.provider} ({answerData.model})</span>
                  {metrics.sttMs !== null && <span>STT: {metrics.sttMs} ms</span>}
                  {metrics.retrievalMs !== null && <span>Retrieval: {metrics.retrievalMs} ms</span>}
                  {metrics.llmMs !== null && <span>LLM: {metrics.llmMs} ms</span>}
                  {metrics.ttsMs !== null && <span>TTS: {metrics.ttsMs} ms</span>}
                </div>
              </>
            ) : (
              <p className="text-sm text-[#a17d83]">
                Jawaban portofolio bersitasi akan tampil di sini setelah pertanyaan dikirim.
              </p>
            )}
          </div>
        </section>

        {/* Panel 3: Retrieved Sources & Interpretation Limits (Separate Element) */}
        <section
          aria-labelledby="sources-heading"
          className="rounded-2xl border border-[#d3c3c6] bg-white p-5 shadow-xs sm:p-6"
        >
          <div className="flex items-center gap-2">
            <BookOpen className="h-5 w-5 text-[#723d46]" />
            <h2 id="sources-heading" className="text-lg font-bold text-[#3f2227]">
              3. Sumber Portofolio Terambil & Batas Interpretasi
            </h2>
          </div>

          {answerData && answerData.sources.length > 0 ? (
            <div className="mt-4 grid gap-4 md:grid-cols-2">
              {answerData.sources.map((src) => {
                const isHighlighted = highlightedSourceId === src.id
                return (
                  <article
                    key={src.id}
                    className={`rounded-xl border p-4 transition ${
                      isHighlighted
                        ? 'border-[#723d46] bg-[#f1eced]'
                        : 'border-[#d3c3c6] bg-white'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <span className="inline-block rounded bg-[#f1eced] px-2 py-0.5 text-[11px] font-bold text-[#723d46]">
                          ID: {src.id}
                        </span>
                        <h3 className="mt-1 text-base font-bold text-[#3f2227]">{src.title}</h3>
                      </div>
                      <span className="shrink-0 text-xs font-semibold text-[#a17d83]">
                        Skor {src.score.toFixed(2)}
                      </span>
                    </div>

                    <dl className="mt-3 space-y-2 text-xs leading-relaxed text-[#3f2227]">
                      <div>
                        <dt className="font-bold text-[#723d46]">Kontribusi Pribadi</dt>
                        <dd>{src.personal_contribution}</dd>
                      </div>
                      <div>
                        <dt className="font-bold text-[#723d46]">Metode</dt>
                        <dd>{src.method}</dd>
                      </div>
                      <div>
                        <dt className="font-bold text-[#723d46]">Hasil</dt>
                        <dd>{src.results}</dd>
                      </div>
                      <div className="rounded-lg bg-[#f1eced] p-2.5">
                        <dt className="font-bold text-[#723d46]">Batas Interpretasi</dt>
                        <dd className="text-[#683840]">{src.interpretation_limits}</dd>
                      </div>
                    </dl>

                    <div className="mt-3 flex flex-wrap gap-3 text-xs font-semibold">
                      <a
                        href={src.url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-[#723d46] hover:text-[#683840] underline"
                      >
                        Sumber nasta.dev <ExternalLink className="h-3 w-3" />
                      </a>
                      {src.repo_url && (
                        <a
                          href={src.repo_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 text-[#683840] hover:text-[#3f2227] underline"
                        >
                          GitHub Repo <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
          ) : (
            <p className="mt-3 text-sm text-[#a17d83]">
              Potongan sumber terverifikasi dari nasta.dev beserta batas interpretasinya akan ditampilkan di sini.
            </p>
          )}
        </section>
      </main>
    </div>
  )
}
