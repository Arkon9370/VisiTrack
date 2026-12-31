import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Camera, CheckCircle2, LogIn, LogOut, Maximize, X } from 'lucide-react'
import { send, type Result } from './api'
import { captureFrame, qualityHint, useCamera, VideoPreview } from './camera'
import { Brand, Notice, Theme } from './ui'

type Direction = 'check-in' | 'check-out'
type Session = { token: string; challenge: string | null; fps: number; timezone?: string }

export function Kiosk() {
  const camera = useCamera()
  const [action, setAction] = useState<Direction>()
  const [result, setResult] = useState<Result>()
  const [error, setError] = useState('')
  const socket = useRef<WebSocket>()
  const timer = useRef<number>()
  const attempt = useRef(0)
  const audio = useRef<AudioContext>()
  const zone = useRef<string>()
  const busy = useRef(false)

  useEffect(() => () => {
    attempt.current++
    socket.current?.close()
    window.clearTimeout(timer.current)
    void audio.current?.close()
  }, [])

  function stop() {
    attempt.current++
    window.clearTimeout(timer.current)
    socket.current?.close()
    busy.current = false
    setAction(undefined)
  }

  function chime() {
    const context = audio.current
    if (!context || context.state !== 'running') return
    const oscillator = context.createOscillator()
    const volume = context.createGain()
    oscillator.frequency.value = 680
    volume.gain.value = 0.08
    volume.gain.exponentialRampToValueAtTime(0.001, context.currentTime + 0.25)
    oscillator.connect(volume).connect(context.destination)
    oscillator.start()
    oscillator.stop(context.currentTime + 0.25)
  }

  async function begin(direction: Direction) {
    if (busy.current) return
    busy.current = true
    const serial = ++attempt.current
    setError('')
    setResult(undefined)
    setAction(direction)
    try {
      if (typeof AudioContext !== 'undefined') {
        audio.current ||= new AudioContext()
        void audio.current.resume().catch(() => {})
      }
      const session = await send<Session>(`/kiosk/session/${direction}`)
      if (attempt.current !== serial) return
      zone.current = session.timezone
      if (session.challenge) {
        setResult({ status: 'challenge', message: `Face the camera, then slowly ${session.challenge.replace('turn_', 'turn your head to your ')}.` })
      }
      const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:'
      const connection = new WebSocket(`${scheme}//${location.host}/api/v1/kiosk/stream/${direction}/${session.token}`)
      socket.current = connection
      const sendFrame = async () => {
        if (connection.readyState !== WebSocket.OPEN || serial !== attempt.current) return
        try {
          const frame = await captureFrame(camera.video.current)
          if (connection.readyState === WebSocket.OPEN && serial === attempt.current) connection.send(frame)
        } catch (err) {
          setError((err as Error).message)
          stop()
        }
      }
      connection.onopen = () => { void sendFrame() }
      connection.onmessage = (message) => {
        if (serial !== attempt.current) return
        const status = JSON.parse(message.data) as Result
        if (status.status !== 'waiting') setResult(status)
        if (['success', 'already_recorded', 'cooldown', 'spoof_rejected', 'error'].includes(status.status)) {
          if (status.status === 'success') chime()
          if (status.status === 'error') setError(status.message || 'Recognition failed. Try again.')
          stop()
          return
        }
        timer.current = window.setTimeout(sendFrame, 1000 / session.fps)
      }
      connection.onerror = () => {
        if (serial === attempt.current) {
          setError('The camera connection dropped. Start a new check-in or check-out.')
          stop()
        }
      }
      connection.onclose = () => {
        if (serial === attempt.current) {
          setError('The capture session ended. Start a new check-in or check-out.')
          stop()
        }
      }
    } catch (err) {
      if (serial === attempt.current) {
        setError((err as Error).message)
        stop()
      }
    }
  }

  const time = result?.timestamp && new Intl.DateTimeFormat(undefined, {
    hour: 'numeric', minute: '2-digit', timeZone: zone.current,
  }).format(new Date(result.timestamp))
  return <div className="kiosk">
    <header className="kiosk-header"><Brand /><div className="actions"><Link to="/" className="quiet-link">Admin</Link><Theme />
      <button className="icon-button" aria-label="Fullscreen" onClick={() => {
        void (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {})
      }}><Maximize size={18} /></button>
    </div></header>
    <main className="kiosk-content">
      <div className="kiosk-heading"><h1>Attendance kiosk</h1><p>Face the camera to check in or check out.</p></div>
      <VideoPreview video={camera.video} ready={camera.ready} quality={result?.quality}>
        {!camera.ready && <button className="button camera-start" disabled={camera.opening} onClick={camera.start}>
          <Camera size={18} /> {camera.opening ? 'Opening camera…' : 'Enable camera'}
        </button>}
      </VideoPreview>
      <div className="kiosk-status" aria-live="polite">
        {(error || camera.error) && <Notice error>{error || camera.error}</Notice>}
        {result?.status === 'success' && <div className="success-banner">
          <CheckCircle2 size={25} /><div><strong>{result.message}, {result.display_name}</strong><small>{time} {zone.current}</small></div>
        </div>}
        {!error && result?.status !== 'success' && <p>
          {qualityHint(result?.quality) || result?.message || (action ? 'Checking the camera…' : camera.ready ? 'Choose an attendance action.' : 'Allow camera access to continue.')}
        </p>}
      </div>
      <div className="kiosk-actions">
        {action ? <button className="button secondary" onClick={stop}><X size={18} /> Cancel scan</button> : <>
          <button className="button" disabled={!camera.ready} onClick={() => void begin('check-in')}><LogIn size={20} /> Check in</button>
          <button className="button secondary" disabled={!camera.ready} onClick={() => void begin('check-out')}><LogOut size={20} /> Check out</button>
        </>}
      </div>
    </main>
  </div>
}
