import { fileURLToPath } from 'node:url'
import tailwind from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import type { ProxyOptions } from 'vite'
import { loadEnv } from 'vite'
import { defineConfig } from 'vitest/config'

const root = fileURLToPath(new URL('.', import.meta.url))
const healthPaths = new Set(['/health', '/health/ready'])
const localRuntimeFiles = '**/.backend-runtime.local/**'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, root, 'BACKEND_')
  const backend = new URL(env.BACKEND_BASE_URL || 'http://localhost:8000')
  if (!['http:', 'https:'].includes(backend.protocol) || backend.username || backend.password || backend.search || backend.hash) {
    throw new Error('BACKEND_BASE_URL must be an HTTP(S) URL without credentials, query, or fragment.')
  }

  const apiProxy: Record<string, ProxyOptions> = {
    '^/api/(?:health(?:/ready)?|documents(?:/[^/?]+(?:/file)?)?|chat|conversations/[^/?]+)(?:\\?|$)': {
      target: backend.href,
      changeOrigin: true,
      rewrite: (path) => path.slice('/api'.length),
      configure(proxy) {
        proxy.on('proxyReq', (outgoing, incoming) => {
          outgoing.removeHeader('X-Access-Token')
          const path = (incoming.url || '').split('?')[0].replace(/^\/api(?=\/)/, '')
          if (env.BACKEND_ACCESS_TOKEN && !healthPaths.has(path)) {
            outgoing.setHeader('X-Access-Token', env.BACKEND_ACCESS_TOKEN)
          }
        })
        proxy.on('error', (_error, _request, response) => {
          if ('writeHead' in response && !response.headersSent) {
            response.writeHead(502, { 'Content-Type': 'application/json' })
            response.end(JSON.stringify({ error: { code: 'BACKEND_UNREACHABLE', message: 'FastAPI could not be reached. Check that the backend is running.' } }))
          }
        })
      },
    },
  }

  return {
    root,
    plugins: [react(), tailwind()],
    server: {
      host: '127.0.0.1',
      proxy: apiProxy,
      fs: { deny: ['.env', '.env.*', '*.{crt,pem}', '**/.git/**', localRuntimeFiles] },
      watch: { ignored: [localRuntimeFiles, '**/.npm-cache/**', '**/test-results/**'] },
    },
    preview: { host: '127.0.0.1', proxy: apiProxy },
    test: { environment: 'jsdom', setupFiles: ['./tests/setup.ts'], include: ['tests/**/*.test.{ts,tsx}'] },
  }
})
