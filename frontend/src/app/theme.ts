import { createTheme } from '@mui/material/styles'

/** The palette in one place: CSS reads the variables of styles.css, charts and MUI read this. Dark only. */
export const ink = '#f4f4f5'
export const colour = {
  ground: '#09090b', sheet: '#161619', ink, soft: '#a1a1aa', line: '#2c2c31', faint: '#232327',
  measured: ink, predicted: '#f0843f', simulated: '#4fd1c5', playhead: '#8b5cf6',
  good: '#5fd39a', warning: '#f5c542', serious: '#ff8f9c', critical: '#ff5560',
} as const

export const display = "'Archivo Variable', Arial, sans-serif"
export const body = "'IBM Plex Sans', 'Helvetica Neue', sans-serif"

export const theme = createTheme({
  palette: {
    mode: 'dark',
    primary: { main: '#c94d15', contrastText: '#ffffff' },
    error: { main: colour.critical },
    background: { default: colour.ground, paper: colour.sheet },
    text: { primary: ink, secondary: colour.soft },
    divider: colour.line,
  },
  shape: { borderRadius: 10 },
  typography: { fontFamily: body, fontSize: 14, button: { textTransform: 'none', fontWeight: 600, letterSpacing: 0 } },
  components: {
    MuiButtonBase: { defaultProps: { disableRipple: true } },
    MuiButton: {
      defaultProps: { disableElevation: true },
      styleOverrides: { root: { minHeight: 40, paddingInline: 16, '&.Mui-focusVisible': { outline: `3px solid ${colour.predicted}`, outlineOffset: 2 } } },
    },
    MuiPaper: { defaultProps: { elevation: 0 }, styleOverrides: { root: { backgroundImage: 'none' } } },
    MuiMenu: { styleOverrides: { paper: { border: `1px solid ${colour.line}`, boxShadow: '0 12px 32px rgba(0,0,0,.6)' } } },
    MuiDialog: { styleOverrides: { paper: { border: `1px solid ${colour.line}`, boxShadow: '0 24px 64px rgba(0,0,0,.7)' } } },
    MuiDialogTitle: { styleOverrides: { root: { fontFamily: display, fontStretch: '104%', fontWeight: 650, fontSize: '1.25rem' } } },
    MuiTooltip: { styleOverrides: { tooltip: { background: '#2c2c31', fontSize: 13, lineHeight: 1.45, padding: '8px 12px', borderRadius: 8 } } },
    MuiOutlinedInput: { styleOverrides: { root: { background: colour.sheet } } },
  },
})
