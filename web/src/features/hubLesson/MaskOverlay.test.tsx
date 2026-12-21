import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { GRID, maskAlpha, statisticsAt } from "./maskMaths";
import { MaskOverlay, maskSentence } from "./MaskOverlay";

function scores(): Float32Array {
  const values = new Float32Array(2 * GRID * GRID).fill(0.2);
  for (let row = 100; row < 110; row++) for (let col = 50; col < 60; col++) values[row * GRID + col] = 0.8;
  return values;
}

afterEach(() => {
  vi.restoreAllMocks();
  document.documentElement.style.removeProperty("--series-1");
  document.documentElement.style.removeProperty("--series-2");
  document.documentElement.style.removeProperty("--hub-mask-casing");
  document.documentElement.style.removeProperty("--hub-mask-casing-light");
});

describe("maskAlpha", () => {
  it("fills the squares at or above the threshold and outlines their edge at full strength", () => {
    const alpha = maskAlpha(scores(), 0, 0.5, 96, 255);
    const at = (row: number, col: number) => alpha[(row * GRID + col) * 4 + 3];
    expect(at(100, 50)).toBe(255); // a corner: on the edge
    expect(at(104, 54)).toBe(96); // inside
    expect(at(99, 50)).toBe(0); // outside
    expect(at(104, 59)).toBe(255); // the right edge
  });
});

describe("MaskOverlay", () => {
  function draw(threshold = 0.5) {
    const values = scores();
    const stats = statisticsAt(values, 2, threshold, 640, 480);
    return render(<MaskOverlay bitmap={null} width={640} height={480} scores={values} phrases={["a cat", "a dog"]} stats={stats}
      threshold={threshold} shown={[true, true]} onShown={() => undefined} />);
  }

  it("draws one 352 × 352 layer per phrase, coloured with that phrase's series token over a dark and a light casing", () => {
    document.documentElement.style.setProperty("--hub-mask-casing", "rgb(9, 9, 9)");
    document.documentElement.style.setProperty("--hub-mask-casing-light", "rgb(250, 250, 250)");
    document.documentElement.style.setProperty("--series-1", "rgb(1, 2, 3)");
    document.documentElement.style.setProperty("--series-2", "rgb(4, 5, 6)");
    const fills: string[] = [];
    const context = {
      clearRect: vi.fn(), putImageData: vi.fn(), fillRect: vi.fn(), drawImage: vi.fn(),
      globalCompositeOperation: "source-over",
      set fillStyle(value: string) { fills.push(value); },
    };
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(context as unknown as CanvasRenderingContext2D);
    vi.stubGlobal("ImageData", class { constructor(public data: Uint8ClampedArray, public width: number, public height: number) {} });
    draw();
    const layers = document.querySelectorAll<HTMLCanvasElement>(".hub-mask__layer");
    expect([...layers].map((layer) => [layer.width, layer.height])).toEqual([[GRID, GRID], [GRID, GRID]]);
    // Each layer: the light ring two squares out, the dark ring one square out, then the mask.
    expect(context.putImageData).toHaveBeenCalledTimes(6);
    expect(context.drawImage).toHaveBeenCalledTimes(6);
    expect(fills).toEqual(["rgb(250, 250, 250)", "rgb(9, 9, 9)", "rgb(1, 2, 3)", "rgb(250, 250, 250)", "rgb(9, 9, 9)", "rgb(4, 5, 6)"]);
  });

  it("sizes its box by the picture the model process read and names it for a screen reader", () => {
    draw();
    const group = screen.getByRole("group", { name: /^Your picture with each phrase’s mask at the threshold 0.50/ });
    expect(group.style.getPropertyValue("--hub-mask-width")).toBe("640");
    expect(group.style.getPropertyValue("--hub-mask-height")).toBe("480");
    expect(group).toHaveAttribute("tabindex", "0");
  });

  it("starts the cursor at the first phrase's highest square, moves 1 or 16 squares, and stops at the grid's edge", async () => {
    const user = userEvent.setup();
    draw();
    await user.tab();
    const readout = screen.getByTestId("mask-readout");
    await waitFor(() => expect(readout).toHaveTextContent("row 100, column 50: a cat 0.8000, a dog 0.2000"));
    await user.keyboard("{Shift>}{ArrowUp}{/Shift}");
    await waitFor(() => expect(readout).toHaveTextContent("row 84, column 50:"));
    for (let press = 0; press < 8; press++) await user.keyboard("{Shift>}{ArrowLeft}{/Shift}");
    await waitFor(() => expect(readout).toHaveTextContent("row 84, column 0:"));
    await user.tab();
    expect(readout).toHaveTextContent("");
  });
});

describe("the cursor's spoken read-out", () => {
  it("speaks the square once the cursor stops, not at every key, while the visible line follows every key", async () => {
    const values = scores();
    render(<MaskOverlay bitmap={null} width={640} height={480} scores={values} phrases={["a cat", "a dog"]}
      stats={statisticsAt(values, 2, 0.5, 640, 480)} threshold={0.5} shown={[true, true]} onShown={() => undefined} />);
    const group = screen.getByRole("group", { name: /^Your picture with each phrase’s mask/ });
    act(() => group.focus());
    const readout = screen.getByTestId("mask-readout");
    await waitFor(() => expect(readout).toHaveTextContent("row 100, column 50:"));
    const spoken: string[] = [];
    const observer = new MutationObserver(() => spoken.push(readout.textContent ?? ""));
    observer.observe(readout, { childList: true, characterData: true, subtree: true });
    for (let press = 0; press < 5; press++) {
      fireEvent.keyDown(group, { key: "ArrowRight" });
      await act(() => new Promise((resolve) => setTimeout(resolve, 30)));
    }
    expect(document.querySelector(".hub-mask__readout")).toHaveTextContent("row 100, column 55:");
    await waitFor(() => expect(readout).toHaveTextContent("row 100, column 55:"));
    observer.disconnect();
    expect(new Set(spoken.filter(Boolean))).toEqual(new Set([readout.textContent]));
  });
});

describe("maskSentence", () => {
  it("says how many squares and where, or that there are none", () => {
    const stats = statisticsAt(scores(), 2, 0.5, 640, 480);
    expect(maskSentence(stats[0]!, 0.5)).toBe(
      "100 of 123,904 squares (0.08%) at or above 0.50, from (91, 137) to (108, 149) in the picture’s pixels; the highest score, 0.8000, is at row 100, column 50.");
    expect(maskSentence(stats[1]!, 0.5)).toBe("no square at or above 0.50; the highest score is 0.2000.");
  });
});
