import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";

// jsdom has no canvas: `getContext` would log "not implemented" for every heatmap.
// It answers null here, as a browser without canvas would; a test that wants to see
// what is painted spies on it (see components/Heatmap.test.tsx).
HTMLCanvasElement.prototype.getContext = (() => null) as typeof HTMLCanvasElement.prototype.getContext;

afterEach(() => {
  cleanup();
});
