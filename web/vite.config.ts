import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The lab's API server; the dev server forwards every /api request to it, so the
// browser only ever talks to one origin on this machine.
const API = "http://127.0.0.1:8321";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: { "/api": { target: API, changeOrigin: false } },
  },
  preview: { host: "127.0.0.1" },
  build: { outDir: "dist", sourcemap: true },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: false,
    restoreMocks: true,
    unstubGlobals: true,
  },
});
