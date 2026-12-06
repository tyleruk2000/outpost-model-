import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// jsdom has no canvas: `getContext` would log "not implemented" for every heatmap.
// It answers null here, as a browser without canvas would; a test that wants to see
// what is painted spies on it (see components/Heatmap.test.tsx).
HTMLCanvasElement.prototype.getContext = (() => null) as typeof HTMLCanvasElement.prototype.getContext;

// jsdom has no layout engine and no Range geometry. CodeMirror (the coding laboratory's
// editor, also rendered by the route tests) measures text with Range.getClientRects and
// getBoundingClientRect; without them its scheduled measure throws and logs to stderr.
// These answer empty geometry, as a browser does for text that is not laid out.
Object.defineProperty(Range.prototype, "getClientRects", { configurable: true, value: () => [] });
Object.defineProperty(Range.prototype, "getBoundingClientRect", { configurable: true, value: () => new DOMRect() });

afterEach(() => {
  cleanup();
});
