import { useEffect, useRef, useState, type ReactNode } from 'react'
import { AlertCircle, CheckCircle2, ChevronDown, LoaderCircle, ScanFace, X } from 'lucide-react'

export function Brand() {
  return <div className="brand"><span className="brand-mark"><ScanFace size={23} /></span><span>VisiTrack</span></div>
}

export function Theme() {
  const [theme, setTheme] = useState(localStorage.getItem('visitrack-theme') || 'system')
  useEffect(() => {
    const preference = matchMedia('(prefers-color-scheme: dark)')
    const apply = () => {
      document.documentElement.dataset.theme = theme === 'system' ? (preference.matches ? 'dark' : 'light') : theme
    }
    localStorage.setItem('visitrack-theme', theme)
    apply()
    preference.addEventListener('change', apply)
    return () => preference.removeEventListener('change', apply)
  }, [theme])
  return <label className="theme-control"><span className="sr-only">Theme</span>
    <select value={theme} onChange={(event) => setTheme(event.target.value)} aria-label="Theme">
      <option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option>
    </select><ChevronDown size={13} aria-hidden="true" />
  </label>
}

export function Page({ title, description, actions, children }: {
  title: string; description?: string; actions?: ReactNode; children: ReactNode
}) {
  return <section className="page"><header className="page-head">
    <div><h1>{title}</h1>{description && <p>{description}</p>}</div>
    {actions && <div className="actions">{actions}</div>}
  </header>{children}</section>
}

export function Card({ title, actions, children }: { title?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return <section className="card">
    {(title || actions) && <div className="card-head">{title && <h2>{title}</h2>}{actions}</div>}
    {children}
  </section>
}

export function Notice({ children, error = false }: { children: ReactNode; error?: boolean }) {
  return <div className={`notice ${error ? 'notice-error' : ''}`} role={error ? 'alert' : 'status'}>
    <AlertCircle size={18} aria-hidden="true" /><div>{children}</div>
  </div>
}

export function State({ loading, error, empty, children }: {
  loading?: boolean; error?: string; empty?: string; children?: ReactNode
}) {
  if (error) return <Notice error>{error}</Notice>
  if (loading) return <p className="placeholder" role="status"><LoaderCircle className="spinner" size={18} /> Loading…</p>
  if (empty) return <p className="placeholder">{empty}</p>
  return <>{children}</>
}

export function Badge({ children, tone = '' }: { children: ReactNode; tone?: string }) {
  return <span className={`badge ${tone}`}>{children}</span>
}

export function Table({ head, children }: { head: string[]; children: ReactNode }) {
  return <div className="table-wrap"><table><thead><tr>{head.map((title, index) =>
    <th key={index} scope="col">{title}</th>)}</tr></thead><tbody>{children}</tbody></table></div>
}

export function Dialog({ title, children, onClose }: { title: string; children: ReactNode; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => { dialog.current?.showModal() }, [])
  return <dialog ref={dialog} aria-label={title} onCancel={(event) => { event.preventDefault(); onClose() }}>
    <div className="card-head"><h2>{title}</h2><button className="icon-button" onClick={onClose} aria-label="Close"><X size={18} /></button></div>
    {children}
  </dialog>
}

export function Toast({ message, onClose }: { message: string; onClose: () => void }) {
  useEffect(() => {
    const timeout = window.setTimeout(onClose, 4500)
    return () => window.clearTimeout(timeout)
  }, [message, onClose])
  return <div className="toast" role="status"><CheckCircle2 size={18} /><span>{message}</span>
    <button className="icon-button" aria-label="Dismiss notification" onClick={onClose}><X size={17} /></button>
  </div>
}

export function localTime(value?: string, date = true) {
  if (!value) return '—'
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return value
  const match = value.match(/^(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d)/)
  if (!match) return parsed.toLocaleString()
  const [, year, month, day, hour, minute] = match
  const local = new Date(Number(year), Number(month) - 1, Number(day), Number(hour), Number(minute))
  return local.toLocaleString(undefined, {
    ...(date ? { month: 'short', day: 'numeric', year: 'numeric' } as const : {}),
    hour: 'numeric', minute: '2-digit',
  })
}

export const percent = (value?: number) => value === undefined ? '—' : `${(100 * value).toFixed(2)}%`
export const gib = (value?: number | null) => value == null ? '—' : `${(value / 1024 ** 3).toFixed(1)} GiB`
export const humanize = (value: string) => value.replaceAll('_', ' ')
