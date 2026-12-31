import { resolve } from 'node:path'
import { defineConfig, devices } from '@playwright/test'
// @ts-expect-error The fixture only generates a temporary Y4M file.
import { makeVideo } from './tests/fixture.mjs'

const video = resolve('.e2e/camera.y4m')
makeVideo(video)

export default defineConfig({
  testDir: './tests',
  workers: 1,
  timeout: 150_000,
  reporter: 'list',
  use: {
    ...devices['Desktop Chrome'],
    ...(process.env.VISITRACK_TEST_BROWSER ? { channel: undefined } : {}),
    baseURL: 'http://localhost:8765',
    permissions: ['camera'],
    viewport: { width: 1440, height: 900 },
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
    launchOptions: {
      executablePath: process.env.VISITRACK_TEST_BROWSER,
      args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream', `--use-file-for-fake-video-capture=${video}`],
    },
  },
  webServer: {
    command: 'node tests/server.mjs',
    url: 'http://localhost:8765/api/v1/health',
    reuseExistingServer: false,
    timeout: 45000,
  },
})
