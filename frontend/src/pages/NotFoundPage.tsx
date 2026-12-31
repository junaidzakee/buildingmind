import { Link, useLocation } from 'react-router'
import { carry } from '@/app/scope'
import { PageHead } from '@/shared/ui/blocks'

export function NotFoundPage() {
  const { search } = useLocation()
  return (
    <div className="page">
      <PageHead title="There is no page at this address"><p>The link may be old. The building and moment you chose are kept.</p></PageHead>
      <Link className="btn fill" to={`/${carry(search)}`}>Go to the overview</Link>
    </div>
  )
}
