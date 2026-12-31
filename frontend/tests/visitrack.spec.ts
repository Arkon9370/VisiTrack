import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { expect, test } from '@playwright/test'

test('first run, webcam enrollment, kiosk, exports, jobs and themes', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' })
  await page.goto('/')
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await expect(page.getByRole('heading', { name: 'Create your admin account' })).toBeVisible()
  await page.getByLabel('Username').fill('operator')
  await page.getByLabel('Password').fill('password-for-test-only')
  await page.getByRole('button', { name: 'Create admin account' }).click()
  await expect(page.getByRole('heading', { name: 'Set up VisiTrack' })).toBeVisible()
  await page.getByRole('link', { name: 'Enroll person' }).last().click()
  await page.getByLabel('Full name').fill('Camera Test')
  await page.getByLabel('The person consents to face recognition for attendance.').check()
  await page.getByLabel('Keep face crops').check()
  await page.getByRole('button', { name: 'Enable camera' }).click()
  const capture = page.getByRole('button', { name: 'Capture photo' })
  await expect(capture).toBeEnabled()
  let finishReview!: () => void
  const reviewPending = new Promise<void>((resolve) => { finishReview = resolve })
  await page.route('**/api/v1/recognition/capture-preview', async (route) => {
    await reviewPending
    await route.fulfill({ json: { accepted: false, reasons: ['too_dark', 'too_blurry', 'face_too_small'] } })
  }, { times: 1 })
  await capture.click()
  await expect(page.getByRole('img', { name: 'Captured enrollment photo' })).toBeVisible()
  await expect(page.getByText('Checking the captured photo…')).toBeVisible()
  finishReview()
  const issues = page.getByRole('alert')
  for (const message of ['Photo is too dark.', 'Photo is blurry.', 'Face is too far away.']) {
    await expect(issues.getByText(message, { exact: true })).toBeVisible()
  }
  for (const correction of ['Add light in front of you.', 'Hold still and let the camera focus.', 'Move closer to the camera.']) {
    await expect(issues.getByText(correction, { exact: false })).toBeVisible()
  }
  await expect(page.getByRole('img', { name: 'Captured enrollment photo' })).toBeVisible()
  await expect(page.getByText('Face forward', { exact: true }).first()).toBeVisible()
  await expect(page.getByText('0 of 7 photos accepted')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Use photo' })).toHaveCount(0)
  await page.getByRole('button', { name: 'Retake photo', exact: true }).click()
  await expect(page.getByRole('img', { name: 'Captured enrollment photo' })).toHaveCount(0)
  await expect(capture).toBeEnabled()
  for (const current of ['Face forward', 'Turn left', 'Turn right', 'Look up', 'Look down', 'Smile naturally', 'Change the lighting']) {
    await expect(page.getByText(current, { exact: true }).first()).toBeVisible()
    const accepted = page.waitForResponse((response) => response.url().includes('capture-preview'))
    await capture.click()
    expect((await (await accepted).json()).accepted).toBeTruthy()
    await expect(page.getByText(current, { exact: true }).first()).toBeVisible()
    await expect(page.getByRole('img', { name: 'Captured enrollment photo' })).toBeVisible()
    await page.getByRole('button', { name: 'Use photo' }).click()
  }
  await page.getByRole('button', { name: 'Save enrollment' }).click()
  await expect(page.getByRole('heading', { name: 'Enrollment complete' })).toBeVisible()
  await expect(page.getByText('Enrolled using 7 of 7 images.').first()).toBeVisible()
  await page.getByRole('link', { name: 'Open kiosk' }).last().click()
  await expect(page.getByRole('heading', { name: 'Attendance kiosk' })).toBeVisible()

  await page.getByRole('button', { name: 'Enable camera' }).click()
  await page.getByRole('button', { name: 'Check in', exact: true }).click()
  await expect(page.getByText('Checked in, Camera Test')).toBeVisible()
  await page.getByRole('button', { name: 'Check out', exact: true }).click()
  await expect(page.getByText('Checked out, Camera Test')).toBeVisible()
  await page.getByRole('link', { name: 'Admin', exact: true }).click()
  await page.getByRole('link', { name: 'Reports', exact: true }).click()
  await expect(page.getByRole('cell', { name: 'Camera Test', exact: true })).toHaveCount(2)
  const download = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export CSV' }).click()
  const csv = await download
  expect(csv.suggestedFilename()).toBe('attendance.csv')
  const content = await readFile((await csv.path())!, 'utf-8')
  expect(content).toContain('Camera Test,LOGIN')
  expect(content).toContain('Camera Test,LOGOUT')
  expect(content).toContain('+05:30')
  const excel = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Export XLSX' }).click()
  expect((await excel).suggestedFilename()).toBe('attendance.xlsx')

  await page.getByRole('link', { name: 'Training', exact: true }).click()
  await expect(page.getByText('Training hardware')).toBeVisible()
  await page.getByRole('button', { name: 'New run' }).click()
  await page.getByLabel('Run name').fill('Browser smoke')
  await page.getByLabel('Preset').selectOption('smoke')
  await page.getByRole('button', { name: 'Start run' }).click()
  await expect(page.getByRole('heading', { name: 'Browser smoke' })).toBeVisible()
  await page.getByRole('button', { name: 'Stop job' }).click()
  await page.getByRole('button', { name: 'Confirm stop' }).click()
  await expect(page.getByRole('button', { name: 'Resume run' })).toBeVisible({ timeout: 20_000 })

  const dismissToast = page.getByRole('button', { name: 'Dismiss notification' })
  if (await dismissToast.isVisible()) await dismissToast.click()

  let doctorRequests = 0
  page.on('request', (request) => {
    if (request.url().endsWith('/api/v1/admin/doctor')) doctorRequests++
  })
  const screens = [
    ['Overview', 'Attendance overview'], ['People', 'People'], ['Reports', 'Attendance reports'],
    ['Activity logs', 'Activity logs'], ['Datasets', 'Datasets'], ['Training', 'Training and jobs'],
    ['Models', 'Models'], ['Settings', 'Settings'], ['System', 'System'],
  ]
  for (const theme of ['light', 'dark']) {
    await page.getByLabel('Theme', { exact: true }).selectOption(theme)
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme)
    const ratios = await page.evaluate(() => {
      const styles = getComputedStyle(document.documentElement)
      const luminance = (property: string) => {
        const color = styles.getPropertyValue(property).trim()
        const channels = color.length === 4 ? [...color.slice(1)].map((part) => part.repeat(2)) : color.slice(1).match(/../g)!
        return channels.map((component) => {
          const value = Number.parseInt(component, 16) / 255
          return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
        }).reduce((total, value, index) => total + value * [0.2126, 0.7152, 0.0722][index], 0)
      }
      return [
        ['--ink', '--surface'], ['--muted', '--page'], ['--muted', '--surface-soft'],
        ['--accent', '--accent-soft'], ['--on-accent', '--accent'], ['--good', '--good-bg'],
        ['--warn', '--warn-bg'], ['--bad', '--bad-bg'],
      ].map(([foreground, background]) => {
        const values = [luminance(foreground), luminance(background)].sort((a, b) => b - a)
        return (values[0] + 0.05) / (values[1] + 0.05)
      })
    })
    for (const ratio of ratios) expect(ratio).toBeGreaterThanOrEqual(4.5)
    for (const [nav, heading] of screens) {
      await page.getByRole('navigation', { name: 'Main navigation' }).getByRole('link', { name: nav, exact: true }).click()
      await expect(page.getByRole('heading', { name: heading, exact: true })).toBeVisible()
      await expect(page.getByText('Loading…', { exact: true })).toHaveCount(0)
      await expect(page.getByRole('alert')).toHaveCount(0)
    }
    await page.getByRole('link', { name: 'Overview', exact: true }).click()
    await expect(page.getByRole('heading', { name: 'Recognition attempts' })).toBeVisible()
    if (process.env.VISITRACK_SCREENSHOTS) {
      await page.screenshot({ path: resolve(`../docs/screenshots/overview-${theme}.png`), animations: 'disabled' })
    }
  }
  expect(doctorRequests).toBe(0)
  await page.getByRole('link', { name: 'System', exact: true }).click()
  await page.getByText('Doctor diagnostics', { exact: true }).click()
  await expect(page.getByText('supported versions 3.10–3.12', { exact: false })).toBeVisible({ timeout: 30000 })
  expect(doctorRequests).toBe(1)

  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await page.getByRole('button', { name: 'Sign out', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Sign in to VisiTrack' })).toBeVisible()
})
