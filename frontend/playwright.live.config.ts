import { defineConfig, devices } from '@playwright/test'

const runningFrontend = process.env.E2E_FRONTEND_URL

export default defineConfig({
  testDir: './e2e',
  testMatch: '**/live.spec.ts',
  outputDir: './test-results/live',
  workers: 1,
  timeout: 7 * 60_000,
  expect: { timeout: 10_000 },
  reporter: 'list',
  use: {
    ...devices['Desktop Chrome'],
    baseURL: runningFrontend || 'http://127.0.0.1:5178',
    channel: process.env.PLAYWRIGHT_CHANNEL || undefined,
  },
  webServer: runningFrontend ? undefined : {
    command: 'npm run dev -- --port 5178 --strictPort',
    url: 'http://127.0.0.1:5178',
  },
})
