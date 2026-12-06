import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'

afterEach(() => {
  vi.restoreAllMocks()
})

describe('Ask Nasta Voice UI', () => {
  it('supports typed question flow and keeps answer readable even when TTS fails', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            stt_model: 'faster-whisper-base',
            stt_ready: true,
            tts_model: 'id_ID-news_tts-medium',
            tts_ready: true,
            llm_provider: 'ollama-local',
            llm_model: 'qwen2.5:1.5b',
            llm_ready: true,
            sources_count: 21,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      if (url.endsWith('/api/ask')) {
        return new Response(
          '{"stage":"answering"}\n' + JSON.stringify({ result: {
            answer: 'Kapanin membandingkan empat opsi diskon menggunakan T-Learner [kapanin].',
            spoken_preview: 'Kapanin membandingkan empat opsi diskon menggunakan ti lerner.',
            grounded: true,
            citations: [{ source_id: 'kapanin', evidence_note: 'T-Learner 0/5/10/15%' }],
            sources: [
              {
                id: 'kapanin',
                title: 'Kapanin',
                url: 'https://nasta.dev/projects/kapanin',
                repo_url: 'https://github.com/nastarynaz/Kapanin',
                tech_stack: ['Python', 'scikit-learn'],
                summary: 'AI discount tool',
                personal_contribution: 'Anggota 1 Kelompok SeDuTi',
                method: 'T-Learner scikit-learn',
                results: 'IPS mean profit -1734,36',
                interpretation_limits: 'Data simulasi sintetis.',
                score: 0.91,
              },
            ],
            provider: 'ollama-local',
            model: 'qwen2.5:1.5b',
            timings: { retrieval_ms: 4.1, llm_ms: 820.5 },
          } }) + '\n',
          { status: 200, headers: { 'Content-Type': 'application/x-ndjson' } },
        )
      }
      if (url.endsWith('/api/tts')) {
        return new Response(JSON.stringify({ detail: { message: 'Piper gagal' } }), { status: 503 })
      }
      throw new Error(`Unexpected fetch URL: ${url}`)
    })
    vi.stubGlobal('fetch', fetchMock)

    const user = userEvent.setup()
    render(<App />)

    const textarea = screen.getByLabelText(/Transkrip Pertanyaan/i)
    await user.type(textarea, 'Bagaimana model Kapanin memilih diskon?')
    await user.click(screen.getByRole('button', { name: /Kirim/i }))

    await waitFor(() => {
      expect(screen.getByText(/Kapanin membandingkan empat opsi diskon/i)).toBeInTheDocument()
    })

    // TTS failed, yet answer & sources remain visible and warning is displayed
    expect(screen.getByText(/Piper gagal/i)).toBeInTheDocument()
    expect(screen.getByText(/Data simulasi sintetis\./i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /\[kapanin\]/i })).toBeInTheDocument()
  })

  it('shows clear Indonesian error when microphone permission is denied', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            status: 'ok',
            stt_model: 'faster-whisper-base',
            stt_ready: true,
            tts_model: 'id_ID-news_tts-medium',
            tts_ready: true,
            llm_provider: 'ollama-local',
            llm_model: 'qwen2.5:1.5b',
            llm_ready: true,
            sources_count: 21,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
      ),
    )

    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockRejectedValue(new DOMException('Denied', 'NotAllowedError')),
      },
    })
    vi.stubGlobal('MediaRecorder', vi.fn())

    const user = userEvent.setup()
    render(<App />)

    await user.click(screen.getByRole('button', { name: /^Rekam$/i }))
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/Izin mikrofon ditolak/i)
    })
  })
})
