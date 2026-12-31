import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { ThemeProvider } from '@mui/material/styles'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter, Route, Routes } from 'react-router'
import { theme } from '@/app/theme'
import { Shell } from '@/app/Shell'
import '@/app/styles.css'
import { AnomaliesPage } from '@/pages/AnomaliesPage'
import { BuildingsPage } from '@/pages/BuildingsPage'
import { ComfortPage } from '@/pages/ComfortPage'
import { CommandPage } from '@/pages/CommandPage'
import { DecisionsPage } from '@/pages/DecisionsPage'
import { ForecastPage } from '@/pages/ForecastPage'
import { NotFoundPage } from '@/pages/NotFoundPage'
import { TwinPage } from '@/pages/TwinPage'
import { worthRetrying } from '@/shared/api/errors'
import { AuthGate } from '@/shared/auth/AuthGate'

const queries = new QueryClient({ defaultOptions: { queries: { retry: worthRetrying, refetchOnWindowFocus: false } } })

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ThemeProvider theme={theme}>
      <QueryClientProvider client={queries}>
        <BrowserRouter>
          <AuthGate>
            <Routes>
              <Route element={<Shell />}>
                <Route index element={<CommandPage />} />
                <Route path="buildings" element={<BuildingsPage />} />
                <Route path="forecast" element={<ForecastPage />} />
                <Route path="comfort" element={<ComfortPage />} />
                <Route path="anomalies" element={<AnomaliesPage />} />
                <Route path="twin" element={<TwinPage />} />
                <Route path="decisions" element={<DecisionsPage />} />
                <Route path="*" element={<NotFoundPage />} />
              </Route>
            </Routes>
          </AuthGate>
        </BrowserRouter>
      </QueryClientProvider>
    </ThemeProvider>
  </StrictMode>,
)
