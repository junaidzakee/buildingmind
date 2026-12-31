import { expect, test, type Page } from '@playwright/test'
import { as, enter } from './login'

const PAGES = ['/', '/buildings', '/forecast', '/comfort', '/anomalies', '/twin', '/decisions']
const SIZES = { desktop: [1440, 900], laptop: [1180, 760], tablet: [820, 1100], phone: [390, 844] } as const

function listen(page: Page): string[] {
  const seen: string[] = []
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') seen.push(m.text()) })
  page.on('pageerror', (e) => seen.push(`page error: ${e.message}`))
  return seen
}

async function settled(page: Page) {
  await expect(page.locator('h1')).toBeVisible()
  await expect(page.locator('.wait')).toHaveCount(0, { timeout: 30_000 })
}

/** Moves inside the app, as a click on the navigation does, so one sign-in is enough. */
async function open(page: Page, path: string) {
  await page.evaluate((p) => { history.pushState(null, '', p); dispatchEvent(new PopStateEvent('popstate')) }, path)
  await settled(page)
}

test.describe.configure({ mode: 'parallel' })

for (const [name, [width, height]] of Object.entries(SIZES)) {
  test(`every page fits and is silent on a ${name}`, async ({ browser }) => {
    const { context, page } = await as(browser, 'operator', { viewport: { width, height } })
    const seen = listen(page)
    await enter(page, '/')
    for (const path of PAGES) {
      await open(page, path)
      const extra = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
      expect(extra, `${path} is wider than the screen`).toBeLessThanOrEqual(0)
      // Every tab of the page too: a hidden part can break the layout just as well.
      for (const tab of await page.getByRole('tab').all()) {
        await tab.click()
        await settled(page)
        const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
        expect(wide, `${path}, ${await tab.textContent()} is wider than the screen`).toBeLessThanOrEqual(0)
      }
    }
    expect(seen).toEqual([])
    await context.close()
  })
}

for (const building of ['b-dfab', 'b-umar', 'b-robod']) {
  test(`every page works for ${building}`, async ({ browser }) => {
    const { context, page } = await as(browser, 'viewer', { viewport: { width: 1440, height: 900 } })
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))
    await enter(page, `/?building=${building}`)
    for (const path of PAGES) {
      await open(page, `${path}?building=${building}`)
      await expect(page.getByRole('alert'), `${path} shows a failure`).toHaveCount(0)
    }
    expect(errors).toEqual([])
    await context.close()
  })
}

test('navigation keeps building and moment, unknown addresses are explained', async ({ browser }) => {
  const { context, page } = await as(browser, 'viewer', { viewport: { width: 1440, height: 900 } })
  await enter(page, '/?building=b-dfab&at=2021-02-10T09:00:00Z')
  await page.getByRole('navigation').getByRole('link', { name: 'Comfort' }).click()
  await expect(page).toHaveURL(/comfort\?building=b-dfab&at=2021-02-10T09/)
  await expect(page.getByText('Nobody measured occupancy in this building')).toBeVisible()
  await page.getByRole('button', { name: 'Forward one hour' }).click()
  await expect(page).toHaveURL(/T10/)
  await page.getByRole('button', { name: /Showing/ }).click()
  await page.getByRole('slider', { name: 'Replay moment in this week' }).press('ArrowRight')
  await expect(page).toHaveURL(/T10%3A15/)
  await page.keyboard.press('Escape')
  await open(page, '/nothing-here')
  await expect(page.getByRole('link').filter({ hasText: /go to the overview/i }).first()).toBeVisible()
  await context.close()
})

test('the menu works on a phone with the keyboard', async ({ browser }) => {
  const { context, page } = await as(browser, 'viewer', { viewport: { width: 390, height: 844 } })
  await enter(page, '/')
  await page.getByRole('button', { name: /menu/i }).press('Enter')
  await page.getByRole('link', { name: 'Forecast' }).press('Enter')
  await expect(page).toHaveURL(/forecast/)
  await context.close()
})
