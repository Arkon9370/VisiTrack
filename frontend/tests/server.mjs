import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { spawn } from 'node:child_process'

const data = mkdtempSync(join(tmpdir(), 'visitrack-playwright-'))
const child = spawn(process.env.VISITRACK_TEST_PYTHON || 'python', [
  '-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', '8765',
], {
  cwd: resolve('..'),
  stdio: 'inherit',
  env: { ...process.env, VISITRACK_DATA_DIR: data, DATABASE_URL: `sqlite:///${join(data, 'test.db')}`,
    VISITRACK_ENV: 'development', VISITRACK_MOCK_ML: '1', LIVENESS_ENABLED: '0', VISITRACK_TEST_JOB_DELAY: '4',
    VISITRACK_TIMEZONE: 'Asia/Kolkata', CORS_ORIGINS: '', TEMPORAL_VOTE_WINDOW: '3' },
})
for (const signal of ['SIGTERM', 'SIGINT']) {
  process.on(signal, () => child.kill(signal))
}
child.on('exit', (code) => { rmSync(data, { recursive: true, force: true }); process.exit(code || 0) })
child.on('error', (error) => { console.error(error); rmSync(data, { recursive: true, force: true }); process.exit(1) })
