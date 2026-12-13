import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const backendProxy = {
  target: 'http://127.0.0.1:8000',
  changeOrigin: true,
}

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/health': backendProxy,
      '/model': backendProxy,
      '/metrics': backendProxy,
      '/fairness': backendProxy,
      '/dataset': backendProxy,
      '/predict': backendProxy,
      '/artifacts': backendProxy,
      '/docs': backendProxy,
      '/openapi.json': backendProxy,
    },
  },
})
