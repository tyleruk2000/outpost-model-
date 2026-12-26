/**
 * `useWidth` observes whichever element its ref is on, as that element mounts,
 * unmounts and is replaced; a chart that starts empty draws its frame only later.
 */
import { act, render } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useWidth } from "./useWidth";

type Listener = (entries: { contentRect: { width: number } }[]) => void;

/** A ResizeObserver the test drives: `resize(element, width)` reports a width for one element. */
function installResizeObserver() {
  const observers: { listener: Listener; observed: Element[]; disconnected: boolean }[] = [];
  class FakeResizeObserver {
    private readonly entry: (typeof observers)[number];
    constructor(listener: Listener) {
      this.entry = { listener, observed: [], disconnected: false };
      observers.push(this.entry);
    }
    observe(element: Element) {
      this.entry.observed.push(element);
    }
    unobserve() {}
    disconnect() {
      this.entry.disconnected = true;
    }
  }
  vi.stubGlobal("ResizeObserver", FakeResizeObserver);
  const live = () => observers.filter((observer) => !observer.disconnected);
  return {
    observers,
    live,
    resize(element: Element, width: number) {
      act(() => {
        for (const observer of live()) if (observer.observed.includes(element)) observer.listener([{ contentRect: { width } }]);
      });
    },
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

let renders = 0;

/** The frame is drawn only when `shown`; `which` replaces it with another element. */
function Probe({ shown, which = "a" }: { shown: boolean; which?: string }) {
  const [ref, width] = useWidth(640);
  renders += 1;
  return (
    <div>
      <output>{width}</output>
      {shown ? <div key={which} data-frame={which} ref={ref} /> : null}
    </div>
  );
}

const frame = (container: HTMLElement, which = "a") => container.querySelector(`[data-frame="${which}"]`)!;
const shownWidth = (container: HTMLElement) => container.querySelector("output")!.textContent;

describe("useWidth", () => {
  it("observes a frame drawn after mount", () => {
    const fake = installResizeObserver();
    const { container, rerender } = render(<Probe shown={false} />);
    expect(fake.live()).toHaveLength(0);
    rerender(<Probe shown />);
    expect(fake.live()).toHaveLength(1);
    expect(fake.live()[0]!.observed).toEqual([frame(container)]);
    fake.resize(frame(container), 351.6);
    expect(shownWidth(container)).toBe("352");
  });

  it("stops observing a frame that goes, and keeps the last width", () => {
    const fake = installResizeObserver();
    const { container, rerender } = render(<Probe shown />);
    fake.resize(frame(container), 300);
    rerender(<Probe shown={false} />);
    expect(fake.live()).toHaveLength(0);
    expect(shownWidth(container)).toBe("300");
  });

  it("follows a frame that replaces another", () => {
    const fake = installResizeObserver();
    const { container, rerender } = render(<Probe shown which="a" />);
    const first = frame(container, "a");
    rerender(<Probe shown which="b" />);
    const second = frame(container, "b");
    expect(fake.live()).toHaveLength(1);
    expect(fake.live()[0]!.observed).toEqual([second]);
    fake.resize(first, 200);
    expect(shownWidth(container)).toBe("640");
    fake.resize(second, 420);
    expect(shownWidth(container)).toBe("420");
  });

  it("keeps one observer across renders and none after unmount", () => {
    const fake = installResizeObserver();
    const { container, rerender, unmount } = render(<Probe shown />);
    rerender(<Probe shown />);
    rerender(<Probe shown />);
    expect(fake.observers).toHaveLength(1);
    fake.resize(frame(container), 500);
    unmount();
    expect(fake.live()).toHaveLength(0);
  });

  it("observes once under strict mode, which attaches refs twice", () => {
    const fake = installResizeObserver();
    const { container } = render(<StrictMode><Probe shown /></StrictMode>);
    expect(fake.live()).toHaveLength(1);
    fake.resize(frame(container), 333.3);
    expect(shownWidth(container)).toBe("333");
  });

  it("does not render again when the measured width is unchanged", () => {
    const fake = installResizeObserver();
    const { container } = render(<Probe shown />);
    fake.resize(frame(container), 400);
    const before = renders;
    fake.resize(frame(container), 400.2);
    fake.resize(frame(container), 0);
    expect(renders).toBe(before);
    expect(shownWidth(container)).toBe("400");
  });

  it("reads the frame's width as it attaches, so the first paint is not at the fallback", () => {
    installResizeObserver();
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(512);
    const { container, rerender } = render(<Probe shown={false} />);
    expect(shownWidth(container)).toBe("640");
    rerender(<Probe shown />);
    expect(shownWidth(container)).toBe("512");
  });

  it("reads the frame's width as it attaches even without ResizeObserver", () => {
    vi.stubGlobal("ResizeObserver", undefined);
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(480);
    const { container } = render(<Probe shown />);
    expect(shownWidth(container)).toBe("480");
  });

  it("keeps its fallback without ResizeObserver", () => {
    vi.stubGlobal("ResizeObserver", undefined);
    const { container, rerender } = render(<Probe shown={false} />);
    rerender(<Probe shown />);
    expect(shownWidth(container)).toBe("640");
  });
});
