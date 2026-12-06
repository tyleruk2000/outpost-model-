import { describe, expect, it } from "vitest";
import { countNumber, partNumber, positionRange, savedPartLabel } from "./partNumbers";

describe("part numbers", () => {
  it("writes a layer, head, block, neuron or token position as the index the server and saved weights use", () => {
    expect(partNumber(0)).toBe("0");
    expect(partNumber(1499)).toBe("1,499");
  });

  it("writes the positions of a sequence as a range from 0", () => {
    expect(positionRange(3)).toBe("0–2");
    expect(positionRange(1)).toBe("0");
    expect(positionRange(1500)).toBe("0–1,499");
  });

  it("counts things in order from 1", () => {
    expect(countNumber(0)).toBe("1");
    expect(countNumber(999)).toBe("1,000");
  });

  it("shows a saved gradients-by-layer label from any run, old or new, numbered from 0", () => {
    // training/loop.py writes "block 1" for blocks.0 into every run's saved steps.
    expect(savedPartLabel("block 1")).toBe("block 0");
    expect(savedPartLabel("block 12")).toBe("block 11");
    expect(savedPartLabel("embeddings")).toBe("embeddings");
    expect(savedPartLabel("final layer norm")).toBe("final layer norm");
    expect(savedPartLabel("output")).toBe("output");
  });
});
