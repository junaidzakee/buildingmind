const draw = (d: string) => () => (
  <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true"><path d={d} /></svg>
)
export const BellIcon = draw('M4 14.5h12l-1.6-2.4V8.6a4.4 4.4 0 0 0-8.8 0v3.5zM8.2 17h3.6')
export const MenuIcon = draw('M3 6h14M3 10h14M3 14h14')
export const UserIcon = draw('M10 10a3.2 3.2 0 1 0 0-6.4A3.2 3.2 0 0 0 10 10zM3.8 17c.6-3 3-4.6 6.2-4.6s5.6 1.600 6.200 4.600')
export const DownIcon = () => <svg viewBox="0 0 12 8" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M1 1.500l5 5 5-5" /></svg>
