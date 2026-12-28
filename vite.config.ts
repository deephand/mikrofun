import { defineConfig } from 'vitest/config';
import tailwindcss from '@tailwindcss/vite';

/**
 * Vite + Vitest configuration for web-karaoke.
 *
 * IMPORTANT: Do NOT set Cross-Origin-Opener-Policy / Cross-Origin-Embedder-Policy
 * (COOP/COEP) headers on the dev or preview server — they break YouTube IFrame
 * embeds across browsers. WebGPU inference and AudioWorklet MessagePort streaming
 * do not require SharedArrayBuffer.
 */
export default defineConfig({
  base: './',
  plugins: [tailwindcss()],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  worker: {
    format: 'es',
  },
  server: {
    port: 5173,
    strictPort: false,
  },
  build: {
    target: 'es2022',
    sourcemap: true,
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
});
