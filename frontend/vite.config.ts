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
    transformIndexHtml: {
      order: 'post',
      handler(html, ctx) {
        const namedChunks: Record<string, string> = {};
        const staticEntryFiles = new Set<string>();
        const bundle = ctx.bundle;

        if (bundle) {
          for (const item of Object.values(bundle)) {
            if (item.type !== 'chunk') continue;
            if (item.isEntry || item.name === 'react-vendor') {
              staticEntryFiles.add(item.fileName);
            }
            const facade = (item.facadeModuleId ?? '').replace(/\\/g, '/');
            if (item.name === 'charts') {
              namedChunks.charts = item.fileName;
            } else if (facade.endsWith('/src/components/TradingViewChart.tsx')) {
              namedChunks.tvChart = item.fileName;
            } else if (facade.endsWith('/src/components/SimilarSetupsPanel.tsx')) {
              namedChunks.similar = item.fileName;
            } else if (facade.endsWith('/src/components/ForYouView.tsx')) {
              namedChunks.forYou = item.fileName;
            } else if (facade.endsWith('/src/components/FeedTradingViewChart.tsx')) {
              namedChunks.feedTv = item.fileName;
            } else if (facade.endsWith('/src/components/FundamentalFeedWorkspace.tsx')) {
              namedChunks.fundWs = item.fileName;
            } else if (facade.endsWith('/src/components/WatchlistView.tsx')) {
              namedChunks.watchlist = item.fileName;
            }
          }
        }

        const collectRouteAssets = (keys: string[]): { j: string[]; s: string[] } => {
          const js = new Set<string>();
          const css = new Set<string>();
          const visited = new Set<string>();

          const walk = (fileName: string) => {
            if (!bundle || visited.has(fileName) || staticEntryFiles.has(fileName)) return;
            visited.add(fileName);
            const item = bundle[fileName];
            if (!item || item.type !== 'chunk') return;
            js.add(item.fileName);
            const importedCss = (item as { viteMetadata?: { importedCss?: Set<string> } })
              .viteMetadata?.importedCss;
            if (importedCss) {
              for (const cssFile of importedCss) {
                css.add(cssFile);
              }
            }
            for (const dep of item.imports) {
              walk(dep);
            }
          };

          for (const key of keys) {
            const file = namedChunks[key];
            if (file) walk(file);
          }

          return { j: [...js], s: [...css] };
        };

        const routeAssets = bundle
          ? {
              home: collectRouteAssets(['tvChart', 'similar', 'charts']),
              ft: collectRouteAssets(['forYou', 'feedTv', 'charts']),
              ff: collectRouteAssets(['forYou', 'fundWs']),
              wl: collectRouteAssets(['watchlist']),
            }
          : null;

        if (!isStaticMode && !routeAssets) {
          return html.replace('<!--__NIFTY_BOOTSTRAP_PRELOAD__-->', '');
        }

        const baseLit = JSON.stringify(normalizedBase);
        const routesLit = JSON.stringify(routeAssets);
        const staticFlag = isStaticMode ? '1' : '0';

        const scriptBody = [
          `(function(){`,
          `var b=${baseLit},R=${routesLit},s=${staticFlag};`,
          `var h=(location.hash||'').replace(/^#\\/?/,'').toLowerCase();`,
          `var P=window.__NIFTY_PRELOADS__={};`,
          `var j=function(u,p){return fetch(u,p?{priority:p}:void 0).then(function(r){return r.ok?r.json():null;}).catch(function(){return null;});};`,
          `var pl=function(g){if(!R||!R[g])return;var a=R[g],i,l;for(i=0;i<a.j.length;i++){l=document.createElement('link');l.rel='modulepreload';l.crossOrigin='';l.href=b+a.j[i];document.head.appendChild(l);}for(i=0;i<a.s.length;i++){l=document.createElement('link');l.rel='preload';l.as='style';l.crossOrigin='';l.href=b+a.s[i];document.head.appendChild(l);}};`,
          `if(/^feed(?:\\/|$)/.test(h)){`,
          `var isF=/^feed\\/(?:fundamental|fundamentals)(?:\\/|$)/.test(h)||/^feed\\/[^/]+\\/(?:fundamental|fundamentals)(?:\\/|$)/.test(h);`,
          `var non1D=/^feed\\/(?:1h|1w)(?:\\/|$)/.test(h)||/^feed\\/(?:technical|fundamental|fundamentals)\\/(?:1h|1w)(?:\\/|$)/.test(h);`,
          `if(s){if(!non1D)P.feedBootstrap=j(b+'static-data/feed_bootstrap.json','high');P.logosManifest=j(b+'logos/manifest.json');if(isF)P.fundamentals=j(b+'static-data/fundamentals.json','high');}`,
          `pl(isF?'ff':'ft');`,
          `}else if(/^(?:watchlist|saved|snapshots)(?:\\/|$)/.test(h)){`,
          `pl('wl');`,
          `}else{`,
          `if(s){P.bootstrap=j(b+'static-data/bootstrap.json','high');window.__NIFTY_BOOTSTRAP_PROMISE__=P.bootstrap;}`,
          `pl('home');`,
          `}`,
          `})();`,
        ].join('');

        return html.replace('<!--__NIFTY_BOOTSTRAP_PRELOAD__-->', `<script>${scriptBody}</script>`);
      },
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
            if (
              normalized.includes('/node_modules/react/') ||
              normalized.includes('/node_modules/react-dom/') ||
              normalized.includes('/node_modules/scheduler/')
            ) {
              return 'react-vendor';
            }
            if (
              normalized.includes('/node_modules/lightweight-charts/') ||
              normalized.includes('/node_modules/fancy-canvas/')
            ) {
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
