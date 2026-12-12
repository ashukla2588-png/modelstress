import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

const api = {
  '/api': {
    target: 'http://127.0.0.1:8000',
    rewrite: (path: string) => path.replace(/^\/api(?=\/|$)/, ''),
  },
}

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // Plotly's has-hover dependency uses the CommonJS global identifier.
  define: { global: 'globalThis' },
  optimizeDeps: { esbuildOptions: { define: { global: 'globalThis' } } },
  server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy: api,
    fs: { strict: true, allow: ["."],
      deny: ['**/.env*', '**/.git/**', '**/*.{crt,pem,key}'] } },
  preview: { host: '127.0.0.1', port: 4173, strictPort: true, proxy: api },
  test: { environment: 'jsdom' },
})
