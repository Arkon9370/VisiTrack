import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'
import { Camera, VideoOff } from 'lucide-react'
import type { Quality } from './api'
import { Notice } from './ui'

const cameraKey = 'visitrack-camera'

export function CameraPicker() {
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [selected, setSelected] = useState(localStorage.getItem(cameraKey) || '')
  const [error, setError] = useState('')
  async function detect() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true })
      const inputs = await navigator.mediaDevices.enumerateDevices()
      stream.getTracks().forEach((track) => track.stop())
      setDevices(inputs.filter((device) => device.kind === 'videoinput'))
      setError('')
    } catch {
      setError('Allow camera access in browser settings and close any app that is using the camera.')
    }
  }
  return <div className="stack compact">
    <label className="field">Camera<select value={selected} onChange={(event) => {
      setSelected(event.target.value)
      localStorage.setItem(cameraKey, event.target.value)
    }}>
      <option value="">System default</option>
      {selected && !devices.some((device) => device.deviceId === selected) && <option value={selected}>Saved camera</option>}
      {devices.map((device, index) => <option key={device.deviceId} value={device.deviceId}>
        {device.label || `Camera ${index + 1}`}
      </option>)}
    </select></label>
    <button className="button secondary" onClick={detect}><Camera size={17} /> Detect cameras</button>
    {error && <Notice error>{error}</Notice>}
  </div>
}

export function useCamera() {
  const video = useRef<HTMLVideoElement>(null)
  const stream = useRef<MediaStream | null>(null)
  const active = useRef(true)
  const [ready, setReady] = useState(false)
  const [opening, setOpening] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    active.current = true
    return () => {
      active.current = false
      stream.current?.getTracks().forEach((track) => track.stop())
    }
  }, [])
  const start = useCallback(async () => {
    setError('')
    setOpening(true)
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Camera access needs localhost or HTTPS.')
      }
      const deviceId = localStorage.getItem(cameraKey)
      const input = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) },
        audio: false,
      })
      const element = video.current
      if (!active.current || !element) {
        input.getTracks().forEach((track) => track.stop())
        return
      }
      stream.current?.getTracks().forEach((track) => track.stop())
      stream.current = input
      element.srcObject = input
      await element.play()
      if (active.current) setReady(true)
    } catch (err) {
      if (active.current) {
        setReady(false)
        setError(err instanceof DOMException
          ? 'Camera unavailable. Check browser permissions, camera selection and other apps using it.'
          : (err as Error).message)
      }
    } finally {
      if (active.current) setOpening(false)
    }
  }, [])
  return { video, ready, error, opening, start }
}

export async function captureFrame(video: HTMLVideoElement | null): Promise<Blob> {
  if (!video?.videoWidth || video.readyState < 2) throw new Error('Wait for the camera preview to appear.')
  const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  const context = canvas.getContext('2d')
  if (!context) throw new Error('This browser could not capture a frame.')
  context.drawImage(video, 0, 0, canvas.width, canvas.height)
  return new Promise((resolve, reject) => canvas.toBlob(
    (blob) => blob ? resolve(blob) : reject(new Error('The camera frame was empty.')), 'image/jpeg', 0.85,
  ))
}

export function VideoPreview({ video, ready, quality, children }: {
  video: RefObject<HTMLVideoElement>; ready: boolean; quality?: Quality; children?: React.ReactNode
}) {
  const box = quality?.box
  return <div className="video-preview">
    {!ready && <div className="video-empty"><VideoOff size={36} /><p>Camera preview</p></div>}
    <div className="video-frame" style={quality?.frame_size ? { aspectRatio: quality.frame_size.join('/') } : undefined}>
      <video ref={video} autoPlay muted playsInline aria-label="Live camera preview" />
      {box && quality?.frame_size && <span className={`face-box ${quality.reasons?.length ? 'attention' : ''}`}
        aria-hidden="true" style={{
          left: `${100 - 100 * box[2] / quality.frame_size[0]}%`,
          top: `${100 * box[1] / quality.frame_size[1]}%`,
          width: `${100 * (box[2] - box[0]) / quality.frame_size[0]}%`,
          height: `${100 * (box[3] - box[1]) / quality.frame_size[1]}%`,
        }} />}
    </div>
    {children}
  </div>
}

const hints: Record<string, string> = {
  no_face_detected: 'Center your face in the camera',
  too_dark: 'Add light from in front of you',
  face_too_small: 'Move closer to the camera',
  too_blurry: 'Hold still and clean the camera lens',
  overexposed: 'Move away from harsh light',
  extreme_pose: 'Turn a little toward the camera',
  low_detection_confidence: 'Keep your face visible and centered',
}
export function qualityHint(quality?: Quality) {
  const reason = quality?.reasons?.[0]
  return reason ? hints[reason] || 'Try a clearer frame' : ''
}
