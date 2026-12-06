import { useEffect, useRef, useState } from 'react'

export function useDeviceSpeech(onError: (message: string) => void) {
  const [voice, setVoice] = useState<SpeechSynthesisVoice | null>(null)
  const [playing, setPlaying] = useState(false)
  const utterance = useRef<SpeechSynthesisUtterance | null>(null)

  useEffect(() => {
    const speech = window.speechSynthesis
    if (!speech) return

    const updateVoices = () => {
      const indonesian = speech.getVoices().filter((item) => /^id(?:-|_|$)/i.test(item.lang))
      setVoice(indonesian.find((item) => item.localService) ?? indonesian[0] ?? null)
    }
    updateVoices()
    speech.addEventListener('voiceschanged', updateVoices)
    return () => {
      speech.removeEventListener('voiceschanged', updateVoices)
      if (utterance.current) {
        utterance.current = null
        speech.cancel()
      }
    }
  }, [])

  function reset() {
    if (utterance.current) {
      utterance.current = null
      window.speechSynthesis.cancel()
    }
    setPlaying(false)
  }

  function play(text: string, restart = false) {
    if (!voice || !text.trim()) return
    const speech = window.speechSynthesis
    if (!restart && utterance.current && speech.paused) {
      speech.resume()
      setPlaying(true)
      return
    }
    reset()
    const next = new SpeechSynthesisUtterance(text)
    next.voice = voice
    next.lang = voice.lang
    next.onstart = () => {
      if (utterance.current === next) setPlaying(true)
    }
    next.onend = () => {
      if (utterance.current === next) {
        utterance.current = null
        setPlaying(false)
      }
    }
    next.onerror = () => {
      if (utterance.current === next) {
        utterance.current = null
        setPlaying(false)
        onError('Suara dari perangkat gagal diputar.')
      }
    }
    utterance.current = next
    speech.speak(next)
  }

  function pause() {
    if (!utterance.current) return
    window.speechSynthesis.pause()
    setPlaying(false)
  }

  return { voice, playing, play, pause, reset }
}
