import { defineConfig } from '@playwright/test'

/** Runs against the real local stack (README "Run locally") with the Chrome installed on this computer. */
export default defineConfig({
  testDir: 'e2e',
  timeout: 60_000,
  expect: { timeout: 20_000 },
  workers: 3,
  reporter: [['list']],
  use: { baseURL: 'http://localhost:5173', channel: 'chrome', trace: 'retain-on-failure' },
  webServer: { command: 'npm run dev', url: 'http://localhost:5173', reuseExistingServer: true },
  projects: [
    { name: 'sign-in', testMatch: 'sign-in.setup.ts' },
    { name: 'app', testMatch: '*.spec.ts', dependencies: ['sign-in'] },
  ],
})
