import { useId, useState, type ReactNode } from 'react'
import Button from '@mui/material/Button'
import Dialog from '@mui/material/Dialog'
import DialogActions from '@mui/material/DialogActions'
import DialogContent from '@mui/material/DialogContent'
import DialogTitle from '@mui/material/DialogTitle'
import { explain } from '@/shared/api/errors'

/** A consequential step: names the effect, can take a note, stays open with the reason when it fails. */
export function Confirm({ open, title, children, action, danger, note, busy, error, onConfirm, onClose }: {
  open: boolean; title: string; children: ReactNode; action: string; danger?: boolean; note?: string
  busy?: boolean; error?: unknown; onConfirm: (note: string) => void; onClose: () => void
}) {
  const id = useId()
  const [text, setText] = useState('')
  return (
    <Dialog open={open} onClose={busy ? undefined : onClose} aria-labelledby={id} maxWidth="sm" fullWidth>
      <DialogTitle id={id}>{title}</DialogTitle>
      <DialogContent>
        <div className="stack">
          {children}
          {note && (
            <label className="field"><span>{note}</span>
              <textarea rows={2} maxLength={2000} value={text} onChange={(e) => setText(e.target.value)} />
            </label>
          )}
          {Boolean(error) && <p role="alert" className="status critical">{explain(error)}</p>}
        </div>
      </DialogContent>
      <DialogActions sx={{ p: 2 }}>
        <Button onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="contained" color={danger ? 'error' : 'primary'} disabled={busy} onClick={() => onConfirm(text.trim())}>
          {busy ? 'Working…' : action}
        </Button>
      </DialogActions>
    </Dialog>
  )
}
