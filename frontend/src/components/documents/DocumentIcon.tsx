import { FileText, Globe2, Image, ScrollText } from 'lucide-react'

export function DocumentIcon({ type }: { type: string }) {
  const Icon = type === 'image' ? Image : type === 'url' ? Globe2 : type === 'pdf' ? ScrollText : FileText
  return <span className={`document-icon document-icon-${type}`}><Icon size={18} strokeWidth={1.8} aria-hidden="true" /></span>
}
