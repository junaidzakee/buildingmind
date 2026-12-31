import { test as setup } from '@playwright/test'
import { login, stateFile, type User } from './login'

for (const user of ['viewer', 'researcher', 'operator'] as User[]) {
  setup(`sign in as ${user}`, async ({ page }) => {
    await login(page, user)
    await page.context().storageState({ path: stateFile(user) })
  })
}
