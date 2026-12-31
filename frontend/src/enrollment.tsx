import { useEffect, useState } from 'react'
import { Camera, Check, ChevronRight, RotateCcw, UserRoundPlus } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { ApiError, send, useResource, type Person, type Quality, type Result } from './api'
import { captureFrame, qualityIssues, useCamera, VideoPreview } from './camera'
import { Card, Notice, Page } from './ui'

const poses = [
  ['front', 'Face forward', 'Look directly at the camera with a neutral expression.'],
  ['turn_left', 'Turn left', 'Turn your head slightly to your left.'],
  ['turn_right', 'Turn right', 'Turn your head slightly to your right.'],
  ['look_up', 'Look up', 'Lift your chin slightly.'],
  ['look_down', 'Look down', 'Lower your chin slightly.'],
  ['smile', 'Smile naturally', 'Face the camera and change your expression.'],
  ['light', 'Change the lighting', 'Move to slightly different lighting while keeping your face clearly visible.'],
]
type Shot = { blob: Blob; preview: string }
type Review =
  | { blob: Blob; status: 'checking' }
  | { blob: Blob; status: 'rejected'; reasons: string[] }
  | { blob: Blob; status: 'accepted'; preview: string }
type Capture = { capture_token: string; challenge: string | null }

export function Enrollment({ notify }: { notify: (message: string) => void }) {
  const camera = useCamera()
  const [query] = useSearchParams()
  const userId = query.get('person')
  const person = useResource<Person>(userId ? `/users/${userId}` : null)
  const [name, setName] = useState('')
  const [employeeId, setEmployeeId] = useState('')
  const [duplicate, setDuplicate] = useState(false)
  const [different, setDifferent] = useState(false)
  const [consent, setConsent] = useState(false)
  const [retain, setRetain] = useState(false)
  const [optIn, setOptIn] = useState(false)
  const [session, setSession] = useState<Capture>()
  const [shots, setShots] = useState<Record<string, Shot>>({})
  const [position, setPosition] = useState(0)
  const [review, setReview] = useState<Review>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [done, setDone] = useState<Result>()

  useEffect(() => { if (person.data) { setName(person.data.display_name); setEmployeeId(person.data.employee_id || '') } }, [person.data])
  const order = session?.challenge
    ? [poses[0], ...poses.filter(([id]) => id === session.challenge), ...poses.slice(1).filter(([id]) => id !== session.challenge)]
    : poses
  const pose = order[position]
  const count = Object.keys(shots).length

  async function start() {
    setError('')
    setBusy(true)
    try {
      const capture = await send<Capture>('/recognition/enrollment-session')
      setSession(capture)
      await camera.start()
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  async function capture() {
    setError('')
    setBusy(true)
    try {
      const blob = await captureFrame(camera.video.current)
      setReview({ blob, status: 'checking' })
      const data = new FormData()
      data.append('image', blob, 'capture.jpg')
      try {
        const check = await send<Quality>('/recognition/capture-preview', data)
        setReview(check.accepted && check.preview
          ? { blob, status: 'accepted', preview: check.preview }
          : { blob, status: 'rejected', reasons: check.reasons })
      } catch (err) {
        setReview(undefined)
        throw err
      }
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  function usePhoto() {
    if (!pose || review?.status !== 'accepted') return
    const updated = { ...shots, [pose[0]]: { blob: review.blob, preview: review.preview } }
    setShots(updated)
    setReview(undefined)
    setPosition(order.findIndex(([key]) => !updated[key]))
  }

  async function save() {
    setError('')
    setBusy(true)
    try {
      const form = new FormData()
      form.append('display_name', name)
      form.append('employee_id', employeeId)
      form.append('confirm_different_person', String(duplicate && different))
      form.append('consent', String(consent))
      form.append('store_crops', String(retain))
      form.append('training_opt_in', String(optIn && retain))
      form.append('capture_token', session?.capture_token || '')
      if (userId) form.append('user_id', userId)
      for (const [key] of order) if (shots[key]) form.append('images', shots[key].blob, `${key}.jpg`)
      const result = await send<Result>('/recognition/register', form)
      setDone(result)
      notify(result.message || 'Enrollment saved.')
      const stream = camera.video.current?.srcObject as MediaStream | null
      stream?.getTracks().forEach((track) => track.stop())
    } catch (err) {
      setError((err as Error).message)
      if (err instanceof ApiError && err.code === 'duplicate_face') setDuplicate(true)
    }
    finally { setBusy(false) }
  }

  if (done) return <Page title="Enrollment complete"><Card>
    <div className="success-inline"><Check size={26} /><div><h2>{done.display_name}</h2><p>{done.message}</p></div></div>
    <div className="actions spaced"><Link className="button" to="/kiosk">Open kiosk</Link><Link className="button secondary" to="/people">View people</Link></div>
  </Card></Page>

  return <Page title={userId ? 'Re-enroll person' : 'Enroll person'} description="Guide the person through seven camera views.">
    {(error || camera.error || person.error) && <Notice error>{error || camera.error || person.error}</Notice>}
    <div className="enroll-layout">
      <Card title="Camera capture">
        <VideoPreview video={camera.video} ready={camera.ready} still={review?.blob} />
        <div className="capture-prompt">
          <div><strong>{camera.ready ? pose?.[1] || 'All seven photos are ready' : 'Set up the camera'}</strong>
            <p>{camera.ready ? pose?.[2] || 'Review the photos below, then save enrollment.' : 'Get consent, then enable the camera.'}</p></div>
          {!camera.ready && <button className="button" onClick={start} disabled={busy || !consent}>
            <Camera size={18} /> Enable camera
          </button>}
          {camera.ready && pose && !review && <button className="button" onClick={capture} disabled={busy || !consent}>
            <Camera size={18} /> Capture photo
          </button>}
          {review?.status === 'accepted' && <div className="actions">
            <button className="button secondary" onClick={() => setReview(undefined)}><RotateCcw size={16} /> Retake photo</button>
            <button className="button" onClick={usePhoto} disabled={!consent}><Check size={17} /> Use photo</button>
          </div>}
          {review?.status === 'rejected' && <button className="button" onClick={() => setReview(undefined)}>
            <RotateCcw size={16} /> Retake photo
          </button>}
        </div>
        {review?.status === 'checking' && <Notice>Checking the captured photo…</Notice>}
        {review?.status === 'accepted' && <Notice>Photo passed the quality checks.</Notice>}
        {review?.status === 'rejected' && <Notice error>
          <strong>Retake this photo</strong>
          {review.reasons.length ? <ul className="capture-issues">{qualityIssues(review.reasons).map(({ reason, problem, fix }) =>
            <li key={reason}><strong>{problem}.</strong> {fix}</li>
          )}</ul> : <p>The app could not use this photo. Take another clear photo with your face centered.</p>}
        </Notice>}
        <div className="capture-grid" aria-label="Enrollment photos">{order.map(([key, title], index) =>
          <button type="button" key={key} className={'capture-tile' + (index === position ? ' current' : '')}
            aria-label={shots[key] ? `Retake ${title}` : title} aria-current={index === position ? 'step' : undefined}
            onClick={() => { setPosition(index); setError('') }} disabled={busy || Boolean(review) || (!shots[key] && index !== position)}>
            {shots[key] ? <img src={shots[key].preview} alt="" /> : <span className="shot-number">{index + 1}</span>}
            <span>{title}</span>
          </button>)}</div>
        {camera.ready && count < poses.length && <p className="muted">{count} of {poses.length} photos accepted</p>}
      </Card>
      <div className="stack">
        <Card title="Person and consent">
          <div className="stack compact">
            <label className="field">Full name<input value={name} onChange={(event) => setName(event.target.value)} placeholder="e.g. Sam Rivera" maxLength={120} /></label>
            <label className="field">Employee ID<input value={employeeId} onChange={(event) => setEmployeeId(event.target.value)} placeholder="Optional, unique per person" maxLength={40} /></label>
            <label className="check"><input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} />
              <span>The person consents to face recognition for attendance.</span></label>
            <label className="check"><input type="checkbox" checked={retain} onChange={(event) => {
              setRetain(event.target.checked)
              if (!event.target.checked) setOptIn(false)
            }} /><span>Keep face crops so the person can move to a new model.</span></label>
            <label className="check"><input type="checkbox" checked={optIn} disabled={!retain} onChange={(event) => setOptIn(event.target.checked)} />
              <span>The person also consents to using those crops in training datasets.</span></label>
          </div>
        </Card>
        <Card title="Finish enrollment">
          <p className="muted">Review the crops and select any photo to retake it.</p>
          {duplicate && <label className="check"><input type="checkbox" checked={different} onChange={(event) => setDifferent(event.target.checked)} />
            <span>I checked in person: this is a different person who looks similar.</span></label>}
          <div className="actions">
            <button className="button" onClick={save} disabled={busy || Boolean(review) || count < poses.length || !name.trim() || !consent}>
              <UserRoundPlus size={17} /> Save enrollment <ChevronRight size={15} />
            </button>
            {count > 0 && <button className="button secondary" disabled={busy} onClick={() => {
              setShots({}); setPosition(0); setDuplicate(false); setDifferent(false); setReview(undefined); setError('')
            }}><RotateCcw size={16} /> Start over</button>}
          </div>
        </Card>
      </div>
    </div>
  </Page>
}
