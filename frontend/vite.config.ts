import { defineConfig, loadEnv, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '');
  const apiTarget = env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8000';
  const basePath = env.VITE_BASE_PATH || '/';
  const normalizedBase = basePath.endsWith('/') ? basePath : `${basePath}/`;
  const isStaticMode = (process.env.VITE_STATIC_MODE ?? env.VITE_STATIC_MODE) === 'true';

  const bootstrapPreloadPlugin: Plugin = {
    name: 'nifty-bootstrap-preload',
    transformIndexHtml(html: string): string {
      const snippet = isStaticMode
        ? `<script>window.__NIFTY_BOOTSTRAP_PROMISE__=fetch('${normalizedBase}static-data/bootstrap.json',{priority:'high'}).then(function(r){return r.ok?r.json():null;}).catch(function(){return null;});</script>`
        : '';
      return html.replace('<!--__NIFTY_BOOTSTRAP_PRELOAD__-->', snippet);
    },
  };

  return {
    base: basePath,
    plugins: [react(), bootstrapPreloadPlugin],
    server: {
      host: '127.0.0.1',
      port: 5173,
      proxy: {
        '/api': {
          target: apiTarget,
          changeOrigin: true,
        },
      },
    },
    build: {
      target: 'esnext',
      chunkSizeWarningLimit: 700,
      rollupOptions: {
        output: {
          manualChunks(id: string) {
            const normalized = id.replace(/\\/g, '/');
            if (normalized.includes('/node_modules/lightweight-charts/')) {
              return 'charts';
            }
            if (
              normalized.includes('/node_modules/firebase/firestore') ||
              normalized.includes('/node_modules/@firebase/firestore') ||
              normalized.includes('/node_modules/@firebase/webchannel-wrapper')
            ) {
              return 'firebase-firestore';
            }
            if (
              normalized.includes('/node_modules/firebase/app') ||
              normalized.includes('/node_modules/firebase/auth') ||
              normalized.includes('/node_modules/@firebase/app') ||
              normalized.includes('/node_modules/@firebase/auth') ||
              normalized.includes('/node_modules/@firebase/util') ||
              normalized.includes('/node_modules/@firebase/logger') ||
              normalized.includes('/node_modules/@firebase/component') ||
              normalized.includes('/node_modules/idb/')
            ) {
              return 'firebase-core';
            }
            return undefined;
          },
        },
      },
    },
  };
});
