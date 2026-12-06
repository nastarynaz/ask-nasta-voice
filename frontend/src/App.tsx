import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  ArrowUpRight,
  AudioLines,
  ExternalLink,
  Loader2,
  Mic,
  Pause,
  Play,
  RotateCcw,
  Send,
  Square,
  Volume2,
} from 'lucide-react'
import { askPortfolio, fetchHealth, synthesizeSpeech, transcribeAudio } from './api'
import { useDeviceSpeech } from './useDeviceSpeech'
import type { AskResponse, HealthResponse, LatencyMetrics, PipelineStage } from './types'

const SAMPLE_QUESTIONS = [
  'Bagaimana model Kapanin memilih diskon?',
  'Apa metode yang digunakan pada proyek Alberta Wildfire?',
  'Bagaimana alur kerja Keras dan OpenCV di Drowsiness Detection?',
  'Ceritakan kontribusi Nasta di TIBA Protocol dan hasil hackathon-nya.',
]

const STATUS: Record<PipelineStage, string> = {
  idle: 'Siap menerima pertanyaan',
  requesting_mic: 'Menunggu izin mikrofon',
  recording: 'Merekam',
  transcribing: 'Mentranskripsi suara',
  transcript_ready: 'Periksa transkrip sebelum mengirim',
  retrieving: 'Mencari sumber',
  answering: 'Menyusun jawaban',
  synthesizing_audio: 'Menyiapkan audio',
  ready: 'Jawaban siap dibaca',
  error: 'Periksa pesan di bawah',
}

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
  const [connection, setConnection] = useState<'checking' | 'online' | 'offline'>('checking')

  const [transcript, setTranscript] = useState('')
  const [inputMode, setInputMode] = useState<'voice' | 'text'>('text')
  const [recordingSeconds, setRecordingSeconds] = useState(0)

  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [ttsWarning, setTtsWarning] = useState<string | null>(null)
  const [deviceAudio, setDeviceAudio] = useState(false)
  const deviceSpeech = useDeviceSpeech(setTtsWarning)
  const [answerData, setAnswerData] = useState<AskResponse | null>(null)
  const [highlightedSourceId, setHighlightedSourceId] = useState<string | null>(null)

  const [audioUrl, setAudioUrl] = useState<string | null>(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [metrics, setMetrics] = useState<LatencyMetrics>({
    sttMs: null,
    retrievalMs: null,
    llmMs: null,
    ttsMs: null,
  })

  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const timerRef = useRef<number | null>(null)
  const audioElRef = useRef<HTMLAudioElement | null>(null)
  const transcriptRef = useRef<HTMLTextAreaElement | null>(null)
  const mountedRef = useRef(false)

  const checkConnection = useCallback(async () => {
    setConnection('checking')
    try {
      const status = await fetchHealth()
      if (!mountedRef.current) return
      setHealth(status)
      setConnection('online')
    } catch {
      if (!mountedRef.current) return
      setHealth(null)
      setConnection('offline')
    }
  }, [])

  useEffect(() => {
    mountedRef.current = true
    void checkConnection()
    return () => {
      mountedRef.current = false
      if (timerRef.current !== null) window.clearInterval(timerRef.current)
      const recorder = mediaRecorderRef.current
      if (recorder && recorder.state !== 'inactive') {
        recorder.onstop = null
        recorder.stop()
      }
      mediaStreamRef.current?.getTracks().forEach((t) => t.stop())
    }
  }, [checkConnection])

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl)
    }
  }, [audioUrl])

  function resetAudioPlayback() {
    deviceSpeech.reset()
    setDeviceAudio(false)
    audioElRef.current?.pause()
    setIsPlaying(false)
    setCurrentTime(0)
    setDuration(0)
    setAudioUrl(null)
  }

  async function handleStartRecording() {
    setErrorMsg(null)
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setStage('error')
      setErrorMsg('Browser ini tidak mendukung perekaman audio. Silakan ketik pertanyaan di bawah.')
      return
    }

    audioElRef.current?.pause()
    deviceSpeech.pause()
    setStage('requesting_mic')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      if (!mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      mediaStreamRef.current = stream
      const audioChunks: BlobPart[] = []

      const preferredMime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : ''

      const recorder = new MediaRecorder(stream, {
        audioBitsPerSecond: 64_000,
        ...(preferredMime ? { mimeType: preferredMime } : {}),
      })

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          audioChunks.push(ev.data)
        }
      }

      recorder.onstop = async () => {
        if (timerRef.current !== null) {
          window.clearInterval(timerRef.current)
          timerRef.current = null
        }
        stream.getTracks().forEach((t) => t.stop())
        mediaStreamRef.current = null
        mediaRecorderRef.current = null

        const mime = recorder.mimeType || 'audio/webm'
        const blob = new Blob(audioChunks, { type: mime })
        audioChunks.length = 0
        if (blob.size === 0) {
          setStage('error')
          setErrorMsg('Rekaman audio kosong. Silakan rekam ulang atau ketik pertanyaan.')
          return
        }

        setStage('transcribing')
        try {
          const ext = mime.includes('mp4') ? 'mp4' : mime.includes('ogg') ? 'ogg' : mime.includes('wav') ? 'wav' : 'webm'
          const sttResult = await transcribeAudio(blob, `recording.${ext}`)
          if (!mountedRef.current) return
          setTranscript(sttResult.transcript)
          setInputMode('voice')
          setMetrics((prev) => ({
            ...prev,
            sttMs: Math.round(sttResult.stt_latency_ms),
          }))
          setStage('transcript_ready')
          transcriptRef.current?.focus({ preventScroll: true })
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

  async function handleSubmitQuestion() {
    if (isBusy || !canAsk) return
    const query = transcript.trim()
    if (query.length < 2 || query.length > 600) {
      setErrorMsg('Tulis pertanyaan antara 2 dan 600 karakter.')
      return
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
        sttMs: inputMode === 'voice' ? prev.sttMs : null,
        retrievalMs: Math.round(qaResult.timings.retrieval_ms),
        llmMs: Math.round(qaResult.timings.llm_ms),
        ttsMs: null,
      }))

      await prepareAudio(qaResult.answer)
    } catch (err) {
      setStage('error')
      setErrorMsg(err instanceof Error ? err.message : 'Terjadi kesalahan saat memproses pertanyaan.')
    }
  }

  async function prepareAudio(answer: string) {
    setTtsWarning(null)
    if (health?.llm_provider === 'groq-api' && !health.tts_ready) {
      setDeviceAudio(true)
      setStage('ready')
      return
    }
    setStage('synthesizing_audio')
    try {
      const { blob, ttsLatencyMs } = await synthesizeSpeech(answer)
      if (!mountedRef.current) return
      setAudioUrl(URL.createObjectURL(blob))
      setMetrics((prev) => ({
        ...prev,
        ttsMs: ttsLatencyMs !== null ? Math.round(ttsLatencyMs) : null,
      }))
    } catch (error) {
      if (!mountedRef.current) return
      if (health?.llm_provider === 'groq-api') setDeviceAudio(true)
      setTtsWarning(error instanceof Error ? error.message : 'Audio gagal disiapkan.')
    }
    setStage('ready')
  }

  function handlePlayAudio() {
    if (canPlayDevice && answerData) {
      deviceSpeech.play(answerData.spoken_preview)
      return
    }
    if (!audioElRef.current || !audioUrl) return
    setTtsWarning(null)
    audioElRef.current.play().catch(
      () => setTtsWarning('Audio gagal diputar. Tekan Putar untuk mencoba lagi.'),
    )
  }

  function handlePauseAudio() {
    if (canPlayDevice) {
      deviceSpeech.pause()
      return
    }
    if (!audioElRef.current) return
    audioElRef.current.pause()
    setIsPlaying(false)
  }

  function handleReplayAudio() {
    if (canPlayDevice && answerData) {
      deviceSpeech.play(answerData.spoken_preview, true)
      return
    }
    if (!audioElRef.current || !audioUrl) return
    audioElRef.current.currentTime = 0
    handlePlayAudio()
  }

  const isBusy =
    stage === 'requesting_mic' ||
    stage === 'recording' ||
    stage === 'transcribing' ||
    stage === 'retrieving' ||
    stage === 'answering' ||
    stage === 'synthesizing_audio'

  const canAsk = connection === 'online' && Boolean(health?.llm_ready)
  const canPlayDevice = deviceAudio && Boolean(deviceSpeech.voice)
  const canPlay = Boolean(audioUrl) || canPlayDevice
  const playing = isPlaying || deviceSpeech.playing
  const publicPreview = connection === 'offline' && !['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)
  const status = stage === 'ready' && canPlay ? 'Jawaban siap dibaca dan diputar' : STATUS[stage]

  return (
    <div className="min-h-screen">
      <header className="border-b border-maroon-border/65 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-6 gap-y-2 px-5 py-4 sm:px-8">
          <div className="inline-flex items-center gap-3 font-bold">
            <span className="grid size-10 place-items-center rounded-xl bg-maroon text-white">
              <AudioLines size={20} aria-hidden="true" />
            </span>
            Ask Nasta Voice
          </div>
          <a className="portfolio-link" href="https://nasta.dev" target="_blank" rel="noreferrer">
            nasta.dev <ArrowUpRight size={15} aria-hidden="true" />
          </a>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-5 pb-14 sm:px-8">
        <div className="max-w-3xl pb-7 pt-9 sm:pb-9 sm:pt-13">
          <h1 className="text-4xl font-extrabold leading-[1.12] tracking-[-0.055em] sm:text-5xl">
            Tanya portofolio Nasta
          </h1>
          <p className="mt-3 max-w-2xl text-sm leading-relaxed text-maroon-muted sm:text-base">
            Rekam atau ketik pertanyaan tentang proyek, kontribusi, dan hasilnya. Baca sumbernya, lalu putar jawabannya.
          </p>
        </div>

        {publicPreview ? (
          <section aria-labelledby="preview-heading" className="panel max-w-3xl">
            <h2 id="preview-heading" className="section-title">Contoh dari demo lokal</h2>
            <p className="mt-2 text-sm leading-relaxed text-maroon-muted">
              Percakapan ini berasal dari uji lokal. Untuk bertanya dan memutar jawaban, buka aplikasi setelah menjalankan Docker Compose.
            </p>
            <div className="mt-5 rounded-xl bg-maroon-surface p-4 sm:p-5">
              <p className="font-bold">{SAMPLE_QUESTIONS[0]}</p>
              <p className="mt-3 leading-relaxed">
                Kapanin melatih satu model T-Learner scikit-learn untuk tiap opsi diskon 0%, 5%, 10%, dan 15%. Model
                mempertimbangkan stok, sisa waktu penjualan, dan estimasi penjualan, lalu memilih opsi dengan estimasi
                laba tertinggi yang memenuhi margin minimal 5% dari harga normal. Demo memakai data simulasi.
              </p>
              <a className="portfolio-link mt-3" href="https://nasta.dev/projects/kapanin" target="_blank" rel="noreferrer">
                Sumber: Kapanin <ArrowUpRight size={15} aria-hidden="true" />
              </a>
            </div>
            <div className="mt-5 flex flex-wrap items-center gap-3">
              <a className="control primary" href="http://localhost:3000">Buka demo lokal</a>
              <button className="control secondary" type="button" onClick={checkConnection}>Cek koneksi</button>
            </div>
          </section>
        ) : (
          <>
            {connection === 'offline' || (health && !health.llm_ready) ? (
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl bg-maroon-surface p-4">
                <p role="status" className="text-sm">
                  {connection === 'offline' ? 'Backend belum terhubung.' : 'Model jawaban sedang disiapkan.'}
                </p>
                <button type="button" className="control secondary" onClick={checkConnection}>Cek koneksi</button>
              </div>
            ) : null}

            <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_19rem]">
              <form
                className="panel"
                aria-labelledby="transcript-heading"
                onSubmit={(event) => { event.preventDefault(); void handleSubmitQuestion() }}
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 id="transcript-heading" className="section-title">Pertanyaan</h2>
                    <p className="mt-1 text-sm text-maroon-muted">Periksa transkrip sebelum kamu mengirimnya.</p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {stage === 'recording' ? (
                      <button type="button" onClick={handleStopRecording} className="control primary">
                        <Square size={16} fill="currentColor" aria-hidden="true" /> Berhenti
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={handleStartRecording}
                        disabled={isBusy || connection !== 'online'}
                        className="control secondary"
                      >
                        <Mic size={17} aria-hidden="true" /> Rekam
                      </button>
                    )}
                  </div>
                </div>

                <label htmlFor="transcript-input" className="mt-5 block text-sm font-semibold">
                  Transkrip Pertanyaan
                </label>
                <textarea
                  ref={transcriptRef}
                  id="transcript-input"
                  rows={3}
                  maxLength={600}
                  value={transcript}
                  readOnly={isBusy}
                  onChange={(event) => {
                    setTranscript(event.target.value)
                    if (stage !== 'transcript_ready' || !event.target.value.trim()) setInputMode('text')
                  }}
                  placeholder={SAMPLE_QUESTIONS[0]}
                  className="mt-2 w-full rounded-xl border border-maroon-border bg-[#fbf8f8] p-3.5 text-base leading-relaxed placeholder:text-maroon-muted focus:border-maroon"
                />
                {transcript.length > 600 && (
                  <p className="mt-2 text-sm font-semibold text-maroon" role="status">
                    Ringkas transkrip ke paling banyak 600 karakter.
                  </p>
                )}

                <div className="mt-2 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2 text-sm font-medium text-maroon-muted">
                    {isBusy && stage !== 'recording' && (
                      <Loader2 size={15} className="motion-safe:animate-spin" aria-hidden="true" />
                    )}
                    <span role="status" data-testid="pipeline-status">
                      {connection === 'checking' ? 'Menghubungkan ke backend' : status}
                    </span>
                    {stage === 'recording' && (
                      <span className="font-semibold tabular-nums text-maroon" aria-label="Durasi rekaman">
                        {formatDuration(recordingSeconds)} / 00:45
                      </span>
                    )}
                  </div>
                  <button
                    type="submit"
                    disabled={isBusy || !canAsk || transcript.trim().length < 2 || transcript.length > 600}
                    className="control primary"
                  >
                    Kirim <Send size={16} aria-hidden="true" />
                  </button>
                </div>

                {errorMsg && (
                  <div role="alert" className="notice mt-4">
                    <AlertCircle size={17} aria-hidden="true" /> <span>{errorMsg}</span>
                  </div>
                )}
                {health?.llm_provider === 'groq-api' && (
                  <p className="mt-3 text-xs leading-relaxed text-maroon-muted">
                    Groq memproses rekaman dan pertanyaan untuk transkripsi dan jawaban.
                    {health.tts_ready && health.tts_model !== 'espeak-ng-id' &&
                      ' Azure Speech memproses teks jawaban untuk pemutaran audio.'}
                  </p>
                )}
              </form>

              <aside aria-labelledby="examples-heading" className="rounded-2xl bg-maroon-surface p-4 sm:p-5">
                <h2 id="examples-heading" className="text-sm font-bold">Contoh pertanyaan</h2>
                <ul className="mt-2 divide-y divide-maroon-border">
                  {SAMPLE_QUESTIONS.map((question) => (
                    <li key={question}>
                      <button
                        type="button"
                        disabled={isBusy}
                        className="example-button"
                        onClick={() => {
                          setTranscript(question)
                          setInputMode('text')
                          setErrorMsg(null)
                          setStage('idle')
                          transcriptRef.current?.focus()
                        }}
                      >
                        <span>{question}</span><ArrowUpRight size={15} aria-hidden="true" />
                      </button>
                    </li>
                  ))}
                </ul>
                {health && (
                  <p className="mt-3 border-t border-maroon-border pt-3 text-xs font-semibold text-maroon-muted">
                    {health.sources_count} sumber portofolio
                  </p>
                )}
              </aside>
            </div>

            {answerData && (
              <div className="mt-4 grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(18rem,0.62fr)]">
                <section className="panel" aria-labelledby="answer-heading">
                  <h2 id="answer-heading" className="section-title">Jawaban</h2>
                  {answerData.grounded === false && (
                    <p className="mt-2 text-sm font-bold text-maroon">Bukti belum cukup</p>
                  )}
                  <p className="mt-3 whitespace-pre-line break-words text-base leading-[1.8]">{answerData.answer}</p>

                  {answerData.citations.length > 0 && (
                    <div aria-label="Sitasi" className="mt-3 flex flex-wrap gap-2">
                      {answerData.citations.map((citation) => {
                        const source = answerData.sources.find((item) => item.id === citation.source_id)
                        return (
                          <button
                            key={citation.source_id}
                            type="button"
                            className="control secondary text-sm"
                            aria-controls={`source-${citation.source_id}`}
                            onClick={() => {
                              setHighlightedSourceId(citation.source_id)
                              document.getElementById(`source-${citation.source_id}`)?.focus()
                            }}
                          >
                            {source?.title ?? citation.source_id}
                            <span className="sr-only"> [{citation.source_id}]</span>
                            <ArrowUpRight size={15} aria-hidden="true" />
                          </button>
                        )
                      })}
                    </div>
                  )}

                  <div className="mt-5 border-t border-maroon-border pt-4">
                    {audioUrl && (
                      <>
                        <audio
                          ref={audioElRef}
                          src={audioUrl}
                          preload="metadata"
                          onLoadedMetadata={(event) => setDuration(event.currentTarget.duration)}
                          onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
                          onEnded={() => setIsPlaying(false)}
                          onPause={() => setIsPlaying(false)}
                          onPlay={() => setIsPlaying(true)}
                          onError={() => setTtsWarning('Audio gagal dimuat. Kamu bisa membaca jawabannya di atas.')}
                          className="hidden"
                        />
                        {Number.isFinite(duration) && duration > 0 && (
                          <div className="mb-3 flex items-center gap-3 text-xs font-semibold tabular-nums text-maroon-muted">
                            <span>{formatDuration(Math.floor(currentTime))}</span>
                            <input
                              type="range"
                              min={0}
                              max={duration}
                              step={0.1}
                              value={Math.min(currentTime, duration)}
                              aria-label="Posisi pemutaran"
                              aria-valuetext={`${formatDuration(Math.floor(currentTime))} dari ${formatDuration(Math.floor(duration))}`}
                              className="h-7 min-w-0 flex-1 accent-maroon"
                              onChange={(event) => {
                                const seconds = event.currentTarget.valueAsNumber
                                if (audioElRef.current) audioElRef.current.currentTime = seconds
                                setCurrentTime(seconds)
                              }}
                            />
                            <span>{formatDuration(Math.floor(duration))}</span>
                          </div>
                        )}
                      </>
                    )}
                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={playing ? handlePauseAudio : handlePlayAudio}
                        disabled={!canPlay || stage === 'recording' || stage === 'requesting_mic'}
                        className="control primary"
                      >
                        {playing ? <Pause size={16} aria-hidden="true" /> : <Play size={16} aria-hidden="true" />}
                        {playing ? 'Jeda' : 'Putar'}
                      </button>
                      <button
                        type="button"
                        onClick={handleReplayAudio}
                        disabled={!canPlay || stage === 'recording' || stage === 'requesting_mic'}
                        className="control secondary"
                      >
                        <RotateCcw size={16} aria-hidden="true" /> Putar Ulang
                      </button>
                    </div>
                    {deviceAudio && (
                      <p role="status" className="mt-3 text-sm text-maroon-muted">
                        {canPlayDevice
                          ? 'Jawaban dibacakan dengan suara bahasa Indonesia dari browser.'
                          : 'Suara bahasa Indonesia belum tersedia di browser ini. Jawaban bisa dibaca di atas.'}
                      </p>
                    )}
                    {ttsWarning && (
                      <>
                        <div role="status" className="notice mt-3">
                          <Volume2 size={17} aria-hidden="true" /> <span>{ttsWarning}</span>
                        </div>
                        {!audioUrl && (
                          <button
                            type="button"
                            className="control secondary mt-2"
                            onClick={() => prepareAudio(answerData.answer)}
                            disabled={isBusy}
                          >
                            Coba audio lagi
                          </button>
                        )}
                      </>
                    )}
                  </div>

                  <details className="mt-4 text-xs text-maroon-muted">
                    <summary className="cursor-pointer py-2 font-semibold">Waktu pemrosesan</summary>
                    <div className="mt-1 flex flex-wrap gap-x-4 gap-y-2">
                      <span>{answerData.model}</span>
                      {metrics.sttMs !== null && <span>STT {metrics.sttMs} ms</span>}
                      {metrics.retrievalMs !== null && <span>Retrieval {metrics.retrievalMs} ms</span>}
                      {metrics.llmMs !== null && metrics.llmMs > 0 && <span>LLM {metrics.llmMs} ms</span>}
                      {metrics.ttsMs !== null && <span>TTS {metrics.ttsMs} ms</span>}
                    </div>
                  </details>
                </section>

                {answerData.sources.length > 0 && (
                  <section className="panel" aria-labelledby="sources-heading">
                    <h2 id="sources-heading" className="section-title">Sumber portofolio</h2>
                    <div className="mt-3 space-y-3">
                      {answerData.sources.map((source) => (
                        <article
                          key={source.id}
                          id={`source-${source.id}`}
                          tabIndex={-1}
                          className={`source-card ${highlightedSourceId === source.id ? 'border-maroon bg-maroon-surface' : 'border-maroon-border'}`}
                        >
                          <h3 className="font-bold">{source.title}</h3>
                          <p className="mt-1 text-sm leading-relaxed text-maroon-muted">{source.interpretation_limits}</p>
                          <details className="mt-2 text-sm leading-relaxed" open={highlightedSourceId === source.id || undefined}>
                            <summary className="cursor-pointer py-2 font-semibold text-maroon">Kontribusi, metode, dan hasil</summary>
                            <dl className="mt-2 space-y-3">
                              <div><dt className="font-semibold">Kontribusi</dt><dd>{source.personal_contribution}</dd></div>
                              <div><dt className="font-semibold">Metode</dt><dd>{source.method}</dd></div>
                              <div><dt className="font-semibold">Hasil</dt><dd>{source.results}</dd></div>
                            </dl>
                          </details>
                          <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1">
                            <a className="portfolio-link" href={source.url} target="_blank" rel="noreferrer">
                              Lihat sumber <ExternalLink size={13} aria-hidden="true" />
                            </a>
                            {source.repo_url && (
                              <a className="portfolio-link" href={source.repo_url} target="_blank" rel="noreferrer">
                                GitHub <ExternalLink size={13} aria-hidden="true" />
                              </a>
                            )}
                          </div>
                        </article>
                      ))}
                    </div>
                  </section>
                )}
              </div>
            )}
          </>
        )}
      </main>
    </div>
  )
}
