import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import type { Browser, BrowserContext, Page } from '@playwright/test'

export type User = 'viewer' | 'researcher' | 'operator' | 'admin'

/** Password of the local development users (infrastructure/scripts/create-dev-users.sh); read, never printed. */
function devPassword(): string {
  if (process.env.BM_DEV_USER_PASSWORD) return process.env.BM_DEV_USER_PASSWORD
  const file = readFileSync(fileURLToPath(new URL('../../.env', import.meta.url)), 'utf8')
  const found = /^BM_DEV_USER_PASSWORD=(.*)$/m.exec(file)?.[1]?.trim()
  if (!found) throw new Error('BM_DEV_USER_PASSWORD is not set in .env')
  return found.replace(/^(['"])(.*)\1$/, '$2')
}

/** Through the real Keycloak page of the local stack. */
export async function login(page: Page, user: User): Promise<void> {
  await page.goto('http://localhost:5173/')
  await page.getByRole('button', { name: 'Sign in' }).click()
  await page.waitForURL(/localhost:8081/)
  await page.locator('#username').fill(user)
  await page.locator('#password').fill(devPassword())
  await page.locator('#kc-login').click()
  await page.getByRole('region', { name: 'Replay of the measured record' }).waitFor()
}

export const stateFile = (user: User) => fileURLToPath(new URL(`./.auth/${user}.json`, import.meta.url))

/** A new browser context of a signed-in user: single sign-on cookies make the click enough. */
export async function as(browser: Browser, user: User, options: Parameters<Browser['newContext']>[0] = {}): Promise<{ context: BrowserContext; page: Page }> {
  const context = await browser.newContext({ storageState: stateFile(user), ...options })
  const page = await context.newPage()
  return { context, page }
}

export async function enter(page: Page, path: string): Promise<void> {
  await page.goto(`http://localhost:5173${path}`)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await page.getByRole('region', { name: 'Replay of the measured record' }).waitFor()
}
