const draw = (d: string) => () => (
  <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true"><path d={d} /></svg>
)
export const BellIcon = draw('M4 14.5h12l-1.6-2.4V8.6a4.4 4.4 0 0 0-8.8 0v3.5zM8.2 17h3.6')
export const MenuIcon = draw('M3 6h14M3 10h14M3 14h14')
export const UserIcon = draw('M10 10a3.2 3.2 0 1 0 0-6.4A3.2 3.2 0 0 0 10 10zM3.8 17c.6-3 3-4.6 6.2-4.6s5.6 1.600 6.200 4.600')
export const DownIcon = () => <svg viewBox="0 0 12 8" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M1 1.500l5 5 5-5" /></svg>

export const HomeIcon = draw('M3 9.5 10 3.500l7 6M5 8.500V16.500h10V8.500')
export const BuildingIcon = draw('M4 17V4.500h7V17M11 8.500h5V17M2.500 17h15M6.500 7.500h2M6.500 10.500h2M6.500 13.500h2')
export const ForecastIcon = draw('M3 3.500V16.500h14M5.500 13l3.500-4 2.500 2.500L16.500 6')
export const ComfortIcon = draw('M8 11.500V4.500a2 2 0 0 1 4 0v7a3.300 3.300 0 1 1-4 0zM10 8v6')
export const AlertIcon = draw('M10 3.500 17.500 16.500h-15zM10 8.500v3.500M10 14v.8')
export const TwinIcon = draw('M10 2.800 16.500 6.400v7.200L10 17.200 3.500 13.600V6.400zM3.500 6.400 10 10l6.500-3.600M10 10v7.200')
export const DecisionIcon = draw('M10 17a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM7 10.200l2.200 2.200L13.200 8')
export const ClockIcon = draw('M10 17a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM10 6v4.200l2.800 1.800')
export const LeftIcon = draw('M12 5l-5 5 5 5')
export const RightIcon = draw('M8 5l5 5-5 5')
export const PlayIcon = draw('M7 4.500v11l8.500-5.500z')
export const PauseIcon = draw('M7 5v10M13 5v10')
