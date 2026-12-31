// node e2e/shots.mjs <out-dir> <user> <WxH> <path>...   screenshots for a visual check
import { chromium } from '@playwright/test'
import { fileURLToPath } from 'node:url'
const [out, user, size, ...paths] = process.argv.slice(2)
const [width, height] = size.split('x').map(Number)
const browser = await chromium.launch({ channel: 'chrome' })
const context = await browser.newContext({ storageState: fileURLToPath(new URL(`./.auth/${user}.json`, import.meta.url)), viewport: { width, height } })
const page = await context.newPage()
page.on('console', (m) => { if (['error', 'warning'].includes(m.type())) console.log(`[${m.type()}]`, m.text().slice(0, 300)) })
page.on('pageerror', (e) => console.log('[pageerror]', e.message.slice(0, 400)))
let first = true
for (const path of paths) {
  await page.goto(`http://localhost:5173${path}`)
  if (first) { await page.getByRole('button', { name: 'Sign in' }).click(); first = false }
  await page.waitForTimeout(500)
  await page.waitForFunction(() => !document.querySelector('.wait'), null, { timeout: 30000 }).catch(() => console.log('still loading', path))
  await page.waitForTimeout(3200)
  const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
  if (wide > 0) console.log('overflow', path, wide)
  const name = `${out}/${(path.replace(/[^a-z0-9-]+/gi, '_') || 'home').slice(0, 60)}-${width}.png`
  await page.evaluate(() => { document.querySelector('.rail').style.position = 'relative' })
  await page.screenshot({ path: name, fullPage: true })
  await page.evaluate(() => { document.querySelector('.rail').style.position = '' })
  console.log(name)
}
await browser.close()
