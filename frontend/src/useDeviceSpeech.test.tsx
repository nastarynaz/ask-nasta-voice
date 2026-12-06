import { act, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { useDeviceSpeech } from './useDeviceSpeech'

afterEach(() => vi.unstubAllGlobals())

it('selects Indonesian speech and supports pause and replay', () => {
  const voice = { name: 'Damayanti', lang: 'id-ID', localService: true }
  const speech = {
    paused: false,
    getVoices: () => [{ lang: 'en-US' }, voice],
    speak: vi.fn((utterance: SpeechSynthesisUtterance) => utterance.onstart?.(new Event('start') as SpeechSynthesisEvent)),
    pause: vi.fn(() => { speech.paused = true }),
    resume: vi.fn(() => { speech.paused = false }),
    cancel: vi.fn(() => { speech.paused = false }),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }
  vi.stubGlobal('speechSynthesis', speech)
  vi.stubGlobal('SpeechSynthesisUtterance', class {
    constructor(public text: string) {}
  })
  const { result } = renderHook(() => useDeviceSpeech(vi.fn()))

  act(() => result.current.play('Jawaban berbahasa Indonesia.'))
  expect(speech.speak.mock.calls[0][0]).toMatchObject({ voice, lang: 'id-ID' })
  expect(result.current.playing).toBe(true)
  act(() => result.current.pause())
  expect(result.current.playing).toBe(false)
  act(() => result.current.play('Jawaban berbahasa Indonesia.'))
  expect(speech.resume).toHaveBeenCalledOnce()
  act(() => result.current.play('Jawaban berbahasa Indonesia.', true))
  expect(speech.speak).toHaveBeenCalledTimes(2)
})
