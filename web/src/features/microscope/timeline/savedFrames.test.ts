import { describe, expect, it } from "vitest";
import { FrameHistory, frameGap, playbackSteps } from "./savedFrames";

describe("saved frame controls", () => {
  it("describes unsaved steps using the actual catalogue and stops at its real end", () => {
    expect(frameGap([0, 2, 7, 9], 7)).toBe("Step 8 has no saved weights here.");
    expect(frameGap([0, 2, 7, 8], 2)).toBe("Steps 3–6 have no saved weights here.");
    expect(frameGap([0, 200], 0, [100])).toBe(
      "Steps 1–199 have no saved weights here. Step 100 was saved during training; its file is no longer among the run's saves.");
    expect(frameGap([0, 200], 0, [50, 100])).toBe(
      "Steps 1–199 have no saved weights here. Steps 50 and 100 were saved during training; their files are no longer among the run's saves.");
    expect(frameGap([0, 200], 0, [300])).toBe("Steps 1–199 have no saved weights here.");
    expect(frameGap([2, 3], 2)).toBeUndefined();
    expect(playbackSteps([0, 2, 7], 2)).toEqual([2, 7]);
    expect(playbackSteps([0, 2, 7], 7)).toEqual([0, 2, 7]);
    expect(playbackSteps([0, 2, 7], 4)).toEqual([]);
  });

  it("takes a consecutive bounded cohort while the chooser still has all steps", () => {
    const steps = Array.from({ length: 250 }, (_, index) => 4 * index);
    const frames = playbackSteps(steps, 8);
    steps.push(7777);
    expect(frames).toHaveLength(120);
    expect(frames[0]).toBe(8);
    expect(frames.at(-1)).toBe(484);
    expect(playbackSteps(steps, 488)[0]).toBe(488);
  });

  it("keeps the old history entry while deliberately reopening only one arm", () => {
    const history = new FrameHistory();
    const old = history.open("first");
    history.pin(old, "run", 0, "old-primary");
    history.pin(old, "run", 2, "old-comparison");

    const replacement = history.open("reopened", old, { runId: "run", step: 0 });
    expect(history.revision(replacement, "run", 0)).toBeUndefined();
    expect(history.revision(replacement, "run", 2)).toBe("old-comparison");
    history.pin(replacement, "run", 0, "new-primary");

    expect(history.revision(history.open("first"), "run", 0)).toBe("old-primary");
    expect(history.revision(history.open("reopened"), "run", 0)).toBe("new-primary");
  });

  it("keeps projection extras independent of the history entry and reopens them explicitly", () => {
    const history = new FrameHistory();
    const active = history.open("selected");
    history.pin(active, "run", 0, "primary");
    history.pinExtra("run", 3, "old-extra");
    expect(history.revision(active, "run", 3)).toBeUndefined();
    expect(history.extra("run", 3)).toBe("old-extra");
    history.reopenExtra("run", 3);
    expect(history.extra("run", 3)).toBeUndefined();
    expect(history.revision(active, "run", 0)).toBe("primary");
  });
});
