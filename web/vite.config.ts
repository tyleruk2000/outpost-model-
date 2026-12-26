import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

// The lab's API server; the dev server forwards /api and /v1 requests to it, so the
// browser only ever talks to one origin on this machine.
const API = "http://127.0.0.1:8321";

const sharedReaderFiles = ["architecture.md", "glossary.md", "learning-path.md"]
  .map(name => fileURLToPath(new URL(`../docs/${name}`, import.meta.url)));

function guideFlowcharts(): Plugin {
  // GuideDiagram accepts flowcharts with the Dagre layout. The pinned Mermaid
  // distribution also imports many optional diagrams and layouts. Keep them out
  // of the build, including the other diagrams' generated parser and ELK.
  const unavailable = "\0modellab-unused-diagram";
  return {
    name: "modellab-guide-flowcharts",
    enforce: "pre",
    resolveId(source, importer) {
      if (!importer?.includes("/node_modules/mermaid/dist/")) return;
      if (importer.endsWith("/mermaid.core.mjs") &&
        /^\.\/chunks\/mermaid\.core\/(?!chunk-|flowDiagram-)[^/]+\.mjs$/.test(source)) return unavailable;
      if (/^\.\/(?:elk|swimlanes|grid|cose-bilkent)-[A-Z\d]+\.mjs$/.test(source)) return unavailable;
    },
    load(id) {
      if (id !== unavailable) return;
      return "throw new Error('The lab ships Mermaid flowcharts with the Dagre layout only'); export {};";
    },
  };
}

export default defineConfig({
  plugins: [react(), guideFlowcharts()],
  // Lightning CSS, which Vite already uses to minify, also reads the stylesheets, so they
  // can name the shared breakpoints of src/app/breakpoints.css (`@media (--phone)`).
  css: { transformer: "lightningcss", lightningcss: { drafts: { customMedia: true } } },
  // Prebundle Mermaid's CommonJS dependencies in development with the same
  // flowchart-only resolver used by the production build.
  optimizeDeps: { include: ["mermaid"], rolldownOptions: { plugins: [guideFlowcharts()] } },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    // These individual imports also work when a feature's tests start in
    // isolation, before Vite has visited the guide catalogue.
    fs: { allow: [".", ...sharedReaderFiles] },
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
  build: {
    outDir: "dist",
    license: { fileName: "assets/third-party-licences.txt" },
    sourcemap: true,
    rolldownOptions: {
      input: { app: "index.html", coding: "coding-lab.html" },
      output: {
        codeSplitting: {
          groups: [
            {
              name: "guide-text",
              test: /\/(?:docs\/(?!glossary\.md|learning-path\.md|architecture\.md|superpowers\/).+|README|CONTRIBUTING|THIRD-PARTY)\.md\?raw$/,
              maxSize: 400_000,
            },
            {
              name: "diagram",
              test: /\/node_modules\/(?:dagre-d3-es|roughjs|dompurify|es-toolkit|khroma|marked|stylis)\//,
              maxSize: 340_000,
              includeDependenciesRecursively: false,
            },
          ],
        },
      },
    },
  },
  test: {
    // Vitest 5.1 restores the file path of an out-of-root import from its disk
    // cache, but Vite 8.4 also checks the full ?raw or ?url ID. Reanalyse
    // imports each run so edited reader assets can load with the same file policy.
    fsModuleCache: false,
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
