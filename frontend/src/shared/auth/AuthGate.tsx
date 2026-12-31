import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { useNavigate } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { api, unwrap } from '@/shared/api/client'
import type { Schemas } from '@/shared/api/types'
import { hasRole, topRole, type Role } from './roles'
import { session, signIn } from './session'
import { SignInPage } from '@/pages/SignInPage'

type Me = Schemas['Me']
const MeContext = createContext<Me | null>(null)

type Phase = 'checking' | 'signed-out' | 'signed-in'

export function AuthGate({ children }: { children: ReactNode }) {
  const navigate = useNavigate()
  const [phase, setPhase] = useState<Phase>('checking')
  const [problem, setProblem] = useState<string | null>(null)

  useEffect(() => {
    let stopped = false
    const settle = (next: Phase, message?: string) => {
      if (stopped) return
      setPhase(next)
      setProblem(message ?? null)
    }
    async function start() {
      const back = new URLSearchParams(window.location.search)
      if (window.location.pathname === '/signed-in' && (back.has('code') || back.has('error'))) {
        try {
          const user = await finishSignIn()
          const returnTo = (user.state as { returnTo?: string } | undefined)?.returnTo ?? '/'
          settle('signed-in')
          navigate(returnTo.startsWith('/') && !returnTo.startsWith('//') ? returnTo : '/', { replace: true })
        } catch {
          settle('signed-out', 'The sign-in did not complete. Please try again.')
        }
        return
      }
      const user = await session.getUser()
      settle(user && !user.expired ? 'signed-in' : 'signed-out')
    }
    void start()
    const ended = () => settle('signed-out', 'Your session has ended. Sign in to continue.')
    session.events.addUserSignedOut(ended)
    session.events.addSilentRenewError(ended)
    window.addEventListener('bm:unauthorised', ended)
    return () => {
      stopped = true
      session.events.removeUserSignedOut(ended)
      session.events.removeSilentRenewError(ended)
      window.removeEventListener('bm:unauthorised', ended)
    }
  }, [navigate])

  const me = useQuery({
    queryKey: ['me'],
    queryFn: async () => unwrap(await api.GET('/me')),
    enabled: phase === 'signed-in',
    staleTime: Infinity,
  })

  if (phase === 'checking') return <SignInPage state="checking" />
  if (phase === 'signed-out') return <SignInPage state="ready" problem={problem} onSignIn={signIn} />
  if (me.isError) return <SignInPage state="ready" problem={me.error.message} onSignIn={() => me.refetch()} action="Try again" />
  if (!me.data) return <SignInPage state="checking" />
  return <MeContext.Provider value={me.data}>{children}</MeContext.Provider>
}

/** The code can be exchanged once; React's development double-run must not try it twice. */
let finishing: ReturnType<typeof session.signinRedirectCallback> | null = null
function finishSignIn() {
  finishing ??= session.signinRedirectCallback()
  return finishing
}

export function useMe() {
  const me = useContext(MeContext)
  if (!me) throw new Error('useMe outside AuthGate')
  return {
    me,
    role: topRole(me.roles),
    can: (needed: Role) => hasRole(me.roles, needed),
    signOut: () => session.signoutRedirect(),
  }
}
