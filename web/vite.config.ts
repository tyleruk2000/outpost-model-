import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The lab's API server; the dev server forwards /api and /v1 requests to it, so the
// browser only ever talks to one origin on this machine.
const API = "http://127.0.0.1:8321";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    // The Map bundles the architecture guide from the repository's docs directory.
    fs: { allow: [".", "../docs"] },
    proxy: {
      "/v1": { target: API, changeOrigin: false },
      "/api": {
        target: API,
        changeOrigin: false,
        configure(proxy) {
          // When the server goes away mid-response (a restart), the proxy would leave
          // the browser's end open and silent. The live event stream would then never
          // notice the drop and never reconnect, so the browser's end is cut too.
          proxy.on("proxyRes", (upstream, _request, response) => {
            upstream.on("close", () => {
              if (!response.writableEnded) response.destroy();
            });
          });
        },
      },
    },
  },
  preview: { host: "127.0.0.1" },
  build: { outDir: "dist", sourcemap: true },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: false,
    // The defaults, named explicitly, which also stops Vitest printing tips about
    // sharing them: each test file keeps a worker and a jsdom of its own.
    pool: "forks",
    isolate: true,
    restoreMocks: true,
    unstubGlobals: true,
  },
});
