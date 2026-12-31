import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router'
import Drawer from '@mui/material/Drawer'
import Menu from '@mui/material/Menu'
import MenuItem from '@mui/material/MenuItem'
import { usePending } from '@/features/agent/queries'
import { useAnomalies } from '@/features/anomalies/queries'
import { useBuildings } from '@/features/buildings/queries'
import { useMe } from '@/shared/auth/AuthGate'
import { count } from '@/shared/lib/format'
import { Status } from '@/shared/ui/blocks'
import { AlertIcon, BellIcon, BuildingIcon, ComfortIcon, DecisionIcon, DownIcon, ForecastIcon, HomeIcon, MenuIcon, TwinIcon, UserIcon } from '@/shared/ui/icons'
import { useActivity, useEventStream, type Link as StreamLink } from './activity'
import { MomentBar } from './ReplayRail'
import { carry, useScope } from './scope'

const GROUPS = [
  { name: 'Look', pages: [{ to: '/', name: 'Overview', icon: HomeIcon }, { to: '/buildings', name: 'Buildings', icon: BuildingIcon }] },
  { name: 'Understand', pages: [{ to: '/forecast', name: 'Forecast', icon: ForecastIcon }, { to: '/comfort', name: 'Comfort', icon: ComfortIcon }, { to: '/anomalies', name: 'Alerts', icon: AlertIcon }] },
  { name: 'Act', pages: [{ to: '/twin', name: 'Digital twin', icon: TwinIcon }, { to: '/decisions', name: 'Decisions', icon: DecisionIcon }] },
]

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

function Pages({ after }: { after?: () => void }) {
  const { search } = useLocation()
  const { building } = useScope()
  const alerts = useAnomalies(building).data?.filter((a) => a.status === 'OPEN').length ?? 0
  const waiting = usePending(building).data?.length ?? 0
  const badge: Record<string, [number, string]> = { '/anomalies': [alerts, 'open'], '/decisions': [waiting, 'waiting'] }
  return (
    <nav aria-label="Pages" className="pages">
      {GROUPS.map((g) => (
        <div key={g.name}>
          <p className="pages-group">{g.name}</p>
          {g.pages.map(({ to, name, icon: Icon }) => {
            const [n, what] = badge[to] ?? [0, '']
            return <NavLink key={to} end to={to + carry(search)} onClick={after}><Icon /><span>{name}</span>{n > 0 && <span className="badge">{n}<span className="sr"> {what}</span></span>}</NavLink>
          })}
        </div>
      ))}
    </nav>
  )
}

export function Shell() {
  const link = useEventStream()
  const { search, pathname } = useLocation()
  const [open, setOpen] = useState(false)

  useEffect(() => {
    const name = GROUPS.flatMap((g) => g.pages).find((p) => p.to === pathname)?.name
    document.title = name ? `${name} | BuildingMind` : 'BuildingMind'
    window.scrollTo(0, 0)
  }, [pathname])

  const brand = (
    <Link to={`/${carry(search)}`} className="brand" aria-label="BuildingMind, overview" onClick={() => setOpen(false)}>
      <span className="brand-mark"><svg viewBox="0 0 32 32" aria-hidden="true"><path d="M7 26V13l9-6.500 9 6.500v13M7 19.500h18" fill="none" stroke="currentColor" strokeWidth="2.600" /></svg></span>BuildingMind
    </Link>
  )
  const foot = <div className="side-foot"><Status tone={LINK[link].tone}>{LINK[link].text}</Status><p className="small soft">Recorded data, replayed. No real equipment is controlled.</p></div>
  return (
    <div className="shell">
      <a className="skip" href="#main">Skip to content</a>
      <aside className="side">{brand}<Pages />{foot}</aside>
      <Drawer anchor="left" open={open} onClose={() => setOpen(false)} slotProps={{ paper: { className: 'side drawer' } }}>{brand}<Pages after={() => setOpen(false)} />{foot}</Drawer>
      <div className="work">
        <header className="top">
          <button type="button" className="tool menu-button" aria-label="Open menu" aria-expanded={open} onClick={() => setOpen(true)}><MenuIcon /></button>
          <BuildingPicker />
          <MomentBar />
          <div className="top-tools"><Notices link={link} /><Account /></div>
        </header>
        <main id="main" tabIndex={-1} style={{ outline: 'none' }}><Outlet key={pathname} /></main>
      </div>
    </div>
  )
}
