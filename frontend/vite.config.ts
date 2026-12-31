import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Ports 5173 and 3000 are the two the backend's CORS rules and the Keycloak client allow.
export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  server: { port: 5173, strictPort: true },
  build: { chunkSizeWarningLimit: 900 },
  test: { setupFiles: 'src/test-setup.ts', include: ['src/**/*.test.ts'] },
})
