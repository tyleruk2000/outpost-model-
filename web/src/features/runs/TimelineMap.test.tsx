import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { between, TimelineMap, type TimelineMapProps } from "./TimelineMap";
import type { MapFrame, MapMeta } from "./timelineHelpers";

const meta: MapMeta = {
  tokens: [0, 1, 2].map((id) => ({ id, text: String(id) })),
  shown: 3,
  of: 3,
  chosen_by: "all",
  reference_step: 20,
  final: 20,
};

function frame(scale: number, fit: number): MapFrame {
  return { points: [0, 1, 2].map((id) => ({ x: id * scale, y: -id * scale })), explained: 0.5, fit };
}

const frames = [
  { step: 10, frame: frame(1, 0.75) },
  { step: 20, frame: frame(2, 0) },
];

const BETWEEN = "Between two saved steps: the points are drawn part-way, not read from either.";

/** Animation frames, run by the test. */
let queued: FrameRequestCallback[] = [];
function runFrames(at: number) {
  const now = queued;
  queued = [];
  for (const callback of now) callback(at);
}

function stubMotion(reduce: boolean) {
  vi.stubGlobal("matchMedia", (query: string) => ({ matches: reduce && query.includes("reduced-motion"), addEventListener: () => undefined, removeEventListener: () => undefined }));
}

function props(change: Partial<TimelineMapProps>): TimelineMapProps {
  return { meta, frames, step: 10, missing: false, labels: [], position: 0, playing: true, frameMs: 900, ...change };
}

function readout(): string {
  return document.querySelector(".vocab-map__readout")?.textContent ?? "";
}

beforeEach(() => {
  queued = [];
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => queued.push(callback));
  vi.stubGlobal("cancelAnimationFrame", () => undefined);
});
afterEach(() => vi.unstubAllGlobals());

describe("TimelineMap", () => {
  it("moves points part of the way", () => {
    expect(between([{ x: 0, y: 0 }], [{ x: 10, y: -4 }], 0.25)).toEqual([{ x: 2.5, y: -1 }]);
  });

  it("glides to the next frame while playing, saying the points in between are drawn, then shows the real frame", () => {
    stubMotion(false);
    const { rerender } = render(<TimelineMap {...props({})} />);
    expect(readout()).toBe("");
    rerender(<TimelineMap {...props({ step: 20 })} />);
    act(() => runFrames(0));
    act(() => runFrames(100));
    expect(readout()).toBe(BETWEEN);
    expect(screen.getByText(/Arriving at step/)).toBeInTheDocument();
    act(() => runFrames(10_000));
    expect(readout()).toBe("");
    expect(screen.queryByText(/Arriving at step/)).not.toBeInTheDocument();
    expect(screen.getByText(/fit to step 20/).textContent).toMatch(/^Step 20: fit to step 20 0.00/);
  });

  it("jumps straight to the frame when paused", () => {
    stubMotion(false);
    const { rerender } = render(<TimelineMap {...props({ playing: false })} />);
    rerender(<TimelineMap {...props({ playing: false, step: 20 })} />);
    expect(queued).toHaveLength(0);
    expect(readout()).toBe("");
    expect(screen.getByText(/^Step/, { selector: ".timeline__figures" }).textContent).toMatch(/^Step 20/);
  });

  it("snaps to the real frame when paused part-way", () => {
    stubMotion(false);
    const { rerender } = render(<TimelineMap {...props({})} />);
    rerender(<TimelineMap {...props({ step: 20 })} />);
    act(() => runFrames(0));
    act(() => runFrames(100));
    expect(readout()).toBe(BETWEEN);
    rerender(<TimelineMap {...props({ step: 20, playing: false })} />);
    expect(readout()).toBe("");
  });

  it("never glides with reduced motion asked for", () => {
    stubMotion(true);
    const { rerender } = render(<TimelineMap {...props({})} />);
    rerender(<TimelineMap {...props({ step: 20 })} />);
    expect(queued).toHaveLength(0);
    expect(readout()).toBe("");
  });

  it("explains a far-off frame without blaming one cause, and says the picture may rescale while loading", () => {
    stubMotion(false);
    render(<TimelineMap {...props({ playing: false, loading: true })} />);
    expect(screen.getByText(/counts a difference in size as well as in shape/)).toBeInTheDocument();
    expect(screen.getByText(/the picture may rescale/)).toBeInTheDocument();
  });

  it("says when the last step could not be read and which step the frames are turned to match", () => {
    stubMotion(false);
    const changed = props({ playing: false, lastCoveredStep: 20, meta: { ...meta, reference_step: 10, final: 20 } });
    const { rerender } = render(<TimelineMap {...changed} />);
    expect(screen.getByText(/could not be opened when the map was first read. Step 10 became its reference/)).toBeInTheDocument();
    rerender(<TimelineMap {...changed} lastCoveredStep={30} />);
    expect(screen.queryByText(/could not be opened when the map was first read/)).not.toBeInTheDocument();
    expect(screen.getByText(/Every frame is turned/)).toHaveTextContent("reference step 10");
  });
});
