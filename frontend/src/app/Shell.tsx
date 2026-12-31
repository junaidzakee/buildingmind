import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router'
import Drawer from '@mui/material/Drawer'
import Menu from '@mui/material/Menu'
import MenuItem from '@mui/material/MenuItem'
import { usePending } from '@/features/agent/queries'
import { useBuildings } from '@/features/buildings/queries'
import { useMe } from '@/shared/auth/AuthGate'
import { count } from '@/shared/lib/format'
import { Status } from '@/shared/ui/blocks'
import { BellIcon, DownIcon, MenuIcon, UserIcon } from '@/shared/ui/icons'
import { useActivity, useEventStream, type Link as StreamLink } from './activity'
import { ReplayRail } from './ReplayRail'
import { carry, useScope } from './scope'

const PAGES = [
  ['/', 'Command'], ['/buildings', 'Buildings'], ['/forecast', 'Forecast'], ['/comfort', 'Comfort'],
  ['/anomalies', 'Anomalies'], ['/twin', 'Digital twin'], ['/decisions', 'Decisions'],
] as const

const LINK: Record<StreamLink, { tone: 'good' | 'idle' | 'serious'; text: string }> = {
  connecting: { tone: 'idle', text: 'Connecting to the platform' }, open: { tone: 'good', text: 'Platform connected' },
  lost: { tone: 'serious', text: 'Notifications interrupted, reconnecting' },
}

function Notices({ link }: { link: StreamLink }) {
  const { items, unread, read } = useActivity()
  const { building } = useScope()
  const pending = usePending(building)
  const navigate = useNavigate()
  const { search } = useLocation()
  const [anchor, setAnchor] = useState<HTMLElement | null>(null)
  const waiting = pending.data?.length ?? 0
  const total = waiting + unread
  const go = (to: string, b?: string | null) => {
    setAnchor(null)
    navigate(b && b !== building ? `${to}?building=${b}` : to + carry(search))
  }
  return (
    <>
      <button type="button" className="tool" aria-haspopup="menu" aria-label={`Notifications, ${total} new`} onClick={(e) => { setAnchor(e.currentTarget); read() }}>
        <BellIcon />{total > 0 && <span className="badge">{total}</span>}
      </button>
      <Menu open={Boolean(anchor)} anchorEl={anchor} onClose={() => setAnchor(null)} slotProps={{ paper: { sx: { width: 380, maxWidth: '92vw', maxHeight: 460 } } }}>
        {waiting > 0 && <MenuItem onClick={() => go('/decisions')}><b>{count(waiting, 'recommendation waits', 'recommendations wait')} for approval</b></MenuItem>}
        {items.map((i) => (
          <MenuItem key={i.id} onClick={() => go(i.to, i.building)} sx={{ whiteSpace: 'normal', display: 'block' }}>
            {i.text}<br /><span className="small soft">{i.building}, {new Date(i.time).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}</span>
          </MenuItem>
        ))}
        {!items.length && !waiting && <MenuItem disabled sx={{ whiteSpace: 'normal', opacity: '1 !important' }}>Nothing new since you opened the app. New anomalies and decisions appear here.</MenuItem>}
        <li style={{ padding: '10px 16px 4px', borderTop: '1px solid var(--line)' }}><Status tone={LINK[link].tone}>{LINK[link].text}</Status></li>
      </Menu>
    </>
  )
}

function Account() {
  const { me, role, signOut } = useMe()
  const [anchor, setAnchor] = useState<HTMLElement | null>(null)
  return (
    <>
      <button type="button" className="tool" aria-haspopup="menu" aria-label={`Account: ${me.name ?? ''}, ${role.toLowerCase()}`} onClick={(e) => setAnchor(e.currentTarget)}>
        <UserIcon /><span className="long">{role.charAt(0) + role.slice(1).toLowerCase()}</span>
      </button>
      <Menu open={Boolean(anchor)} anchorEl={anchor} onClose={() => setAnchor(null)}>
        <li style={{ padding: '6px 16px 10px' }}><b>{me.name}</b><br /><span className="small soft">Signed in as {role.toLowerCase()}</span></li>
        <MenuItem onClick={() => void signOut()}>Sign out</MenuItem>
      </Menu>
    </>
  )
}

export function BuildingPicker() {
  const { building, go } = useScope()
  const { data } = useBuildings()
  const [anchor, setAnchor] = useState<HTMLElement | null>(null)
  const current = data?.find((b) => b.id === building)
  return (
    <>
      <button type="button" className="building-pick" aria-haspopup="menu" onClick={(e) => setAnchor(e.currentTarget)}>
        <span className="sr">Building: </span>{current?.name ?? building}<DownIcon />
      </button>
      <Menu open={Boolean(anchor)} anchorEl={anchor} onClose={() => setAnchor(null)}>
        {(data ?? []).map((b) => (
          <MenuItem key={b.id} selected={b.id === building} onClick={() => { go({ building: b.id }); setAnchor(null) }}>
            <span><b>{b.name}</b><br /><span className="small soft">{b.timezone.replace('_', ' ')}</span></span>
          </MenuItem>
        ))}
      </Menu>
    </>
  )
}

export function Shell() {
  const link = useEventStream()
  const { search, pathname } = useLocation()
  const [open, setOpen] = useState(false)
  const kept = carry(search)

  useEffect(() => {
    const name = PAGES.find(([to]) => to === pathname)?.[1]
    document.title = name ? `${name} | BuildingMind` : 'BuildingMind'
    window.scrollTo(0, 0)
  }, [pathname])

  const links = (after?: () => void) => PAGES.map(([to, name]) => <NavLink key={to} end to={to + kept} onClick={after}>{name}</NavLink>)
  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="top">
        <div className="top-in">
          <Link to={`/${kept}`} className="brand" aria-label="BuildingMind, command page">
            <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M5 27V12L16 5l11 7v15M5 19.500h22" fill="none" stroke="currentColor" strokeWidth="2.400" /><path d="M20.500 2v28" stroke="#f2c200" strokeWidth="2.600" /></svg>
            <span className="word">BuildingMind</span>
          </Link>
          <BuildingPicker />
          <nav className="nav" aria-label="Pages">{links()}</nav>
          <div className="top-tools">
            <Notices link={link} /><Account />
            <button type="button" className="tool menu-button" aria-label="Open menu" aria-expanded={open} onClick={() => setOpen(true)}><MenuIcon /></button>
          </div>
        </div>
      </header>
      <Drawer anchor="right" open={open} onClose={() => setOpen(false)} slotProps={{ paper: { className: 'drawer stage' } }}>
        <nav aria-label="Pages" className="drawer-nav">{links(() => setOpen(false))}</nav>
      </Drawer>
      <main id="main" tabIndex={-1} style={{ outline: 'none' }}><Outlet key={pathname} /></main>
      <ReplayRail />
    </>
  )
}
