import { vi } from "vitest";

/**
 * Hold every animation frame until the test lets them run, as a busy machine can draw the
 * next frame late, after React has drawn a change and something else has moved focus. A
 * focus move that waits for a frame then has not happened when the test looks; one made
 * once the change is drawn has. Restore with `release()`, which also runs the held frames.
 */
export function holdFrames() {
  const held: FrameRequestCallback[] = [];
  const spy = vi.spyOn(window, "requestAnimationFrame").mockImplementation(callback => held.push(callback));
  return {
    /** Run the frames held so far, as a late frame would. */
    run() {
      for (const callback of held.splice(0)) callback(performance.now());
    },
    release() {
      spy.mockRestore();
      this.run();
    },
  };
}
