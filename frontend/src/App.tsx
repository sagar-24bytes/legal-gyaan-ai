import { BrowserRouter, Link, Route, Routes } from 'react-router-dom'
import { PageHeading } from './components/common/ui'
import { AppLayout } from './components/layout/AppLayout'
import { WorkspaceProvider } from './context/WorkspaceProvider'
import { ChatPage } from './pages/ChatPage'
import { Dashboard } from './pages/Dashboard'
import { DocumentDetails } from './pages/DocumentDetails'
import { DocumentLibrary } from './pages/DocumentLibrary'
import { UploadDocument } from './pages/UploadDocument'

export function App() {
  return (
    <BrowserRouter>
      <WorkspaceProvider>
        <Routes>
          <Route element={<AppLayout />}>
            <Route index element={<Dashboard />} />
            <Route path="documents" element={<DocumentLibrary />} />
            <Route path="documents/:id" element={<DocumentDetails />} />
            <Route path="upload" element={<UploadDocument />} />
            <Route path="chat" element={<ChatPage />} />
            <Route path="*" element={<div className="page"><PageHeading title="Page unavailable" description="This page could not be found." action={<Link className="button button-primary" to="/">Return to overview</Link>} /></div>} />
          </Route>
        </Routes>
      </WorkspaceProvider>
    </BrowserRouter>
  )
}
