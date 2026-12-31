import { createTheme } from '@mui/material/styles'

/** The palette in one place: CSS reads the variables of styles.css, charts and MUI read this. */
export const ink = '#16211f'
export const colour = {
  ground: '#f3f5f4', sheet: '#ffffff', ink, soft: '#5d6b68', line: '#d3dad7', faint: '#e6eae8',
  measured: ink, predicted: '#2b53c6', simulated: '#a8316b', playhead: '#f2c200',
  stage: '#101b1c', stageLine: '#2c3b3c', stageSoft: '#9fb0ad', stageText: '#e9efec',
  stagePredicted: '#86a6ff', stageSimulated: '#f07ba8',
  good: '#2c7a4b', warning: '#8a6100', serious: '#b4481a', critical: '#b3232c',
} as const

export const display = "'Archivo Variable', 'Arial Narrow', sans-serif"
export const body = "'IBM Plex Sans', 'Helvetica Neue', sans-serif"

export const theme = createTheme({
  palette: {
    mode: 'light',
    primary: { main: ink },
    error: { main: colour.critical },
    background: { default: colour.ground, paper: colour.sheet },
    text: { primary: ink, secondary: colour.soft },
    divider: colour.line,
  },
  shape: { borderRadius: 2 },
  typography: { fontFamily: body, fontSize: 14, button: { textTransform: 'none', fontWeight: 600, letterSpacing: 0 } },
  components: {
    MuiButtonBase: { defaultProps: { disableRipple: true } },
    MuiButton: {
      defaultProps: { disableElevation: true },
      styleOverrides: { root: { minHeight: 40, paddingInline: 16, '&.Mui-focusVisible': { outline: `3px solid ${colour.predicted}`, outlineOffset: 2 } } },
    },
    MuiPaper: { defaultProps: { elevation: 0 }, styleOverrides: { root: { backgroundImage: 'none' } } },
    MuiMenu: { styleOverrides: { paper: { border: `1px solid ${ink}`, boxShadow: '0 12px 32px rgba(16,27,28,.16)' } } },
    MuiDialog: { styleOverrides: { paper: { border: `1px solid ${ink}`, boxShadow: '0 24px 64px rgba(16,27,28,.28)' } } },
    MuiDialogTitle: { styleOverrides: { root: { fontFamily: display, fontStretch: '115%', fontWeight: 650, fontSize: '1.25rem' } } },
    MuiTooltip: { styleOverrides: { tooltip: { background: ink, fontSize: 13, lineHeight: 1.45, padding: '8px 12px', borderRadius: 2 } } },
    MuiOutlinedInput: { styleOverrides: { root: { background: colour.sheet } } },
  },
})
