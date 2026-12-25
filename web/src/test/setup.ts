import "@testing-library/jest-dom/vitest";
import { cleanup, configure } from "@testing-library/react";
import { afterEach } from "vitest";
import { installFocusKeeper } from "../components/focusKeeper";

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

// Testing Library waits one second by default for what a test expects to appear. On a machine
// loaded by other work (several test runs at once on the owner's Mac, December 2026) such
// waits ran past one second, and tests of screens that were right failed (lab-qxy). Two seconds leaves room; a test that waits for something that never comes still
// fails, a second later. Tests that need longer say so with their own timeout.
configure({ asyncUtilTimeout: 2000 });

// The app installs the focus keeper once (main.tsx); screen tests run with it too, so a
// screen that only works without it fails here and not first in a browser.
installFocusKeeper(document);

afterEach(() => {
  cleanup();
});
