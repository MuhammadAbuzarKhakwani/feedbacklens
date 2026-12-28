import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// A relative base lets the same build be served from any path (GitHub Pages, a Space, a subfolder).
export default defineConfig({
  base: './',
  plugins: [react()],
})
