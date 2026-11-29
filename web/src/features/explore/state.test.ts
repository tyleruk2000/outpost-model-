import { describe, expect, it } from "vitest";
import type { RunInfo } from "../../api/types";
import { chooseRun, chooseStep, defaultPrompt, readParams, writeParams } from "./state";

function run(id: string, checkpoints: number[], sample_prompt = "\n"): RunInfo {
  return { id, kind: "gpt", config: { sample_prompt }, status: "finished", step: 10, total_steps: 10, error: null, created_at: "", checkpoints, last_train_loss: null, last_val_loss: null };
}

describe("readParams", () => {
  it("reads the run, step, prompt, position and panel from the address", () => {
    expect(readParams(new URLSearchParams("run=abc&step=250&text=Hello%20there&ids=4,0,17&pos=3&panel=attention&run2=def&step2=100&pos2=2&off=h0.1,m2&mode=mean"))).toEqual({
      run: "abc",
      step: 250,
      text: "Hello there",
      ids: [4, 0, 17],
      pos: 3,
      panel: "attention",
      run2: "def",
      step2: 100,
      pos2: 2,
      off: "h0.1,m2",
      mode: "mean",
      ssrc: null,
      stext: null,
      scmp: null,
      nlayer: null,
      neuron: null,
    });
  });

  it("ignores what it cannot use", () => {
    expect(readParams(new URLSearchParams("step=-1&pos=x&panel=nonsense&text=&step2=y&ids=1,,2&off=&mode=zero"))).toEqual({
      run: null,
      step: null,
      text: null,
      ids: null,
      pos: null,
      panel: null,
      run2: null,
      step2: null,
      pos2: null,
      off: null,
      mode: null,
      ssrc: null,
      stext: null,
      scmp: null,
      nlayer: null,
      neuron: null,
    });
  });

  it("reads Surprise's and Neurons' state", () => {
    const read = readParams(new URLSearchParams("ssrc=own&stext=Hello&scmp=abc:200&nlayer=1&neuron=42"));
    expect(read).toMatchObject({ ssrc: "own", stext: "Hello", scmp: "abc:200", nlayer: 1, neuron: 42 });
    expect(readParams(new URLSearchParams("ssrc=other&scmp=abc&nlayer=-1"))).toMatchObject({ ssrc: null, scmp: null, nlayer: null });
  });
});

describe("writeParams", () => {
  it("changes what is given, removes what is null and keeps the rest", () => {
    const next = writeParams(new URLSearchParams("run=abc&step=250&pos=3"), { pos: null, text: "Hi", panel: "odds" });
    expect(next.toString()).toBe("run=abc&step=250&text=Hi&panel=odds");
  });
});

describe("chooseRun", () => {
  const runs = [run("new", []), run("mid", [100, 200]), run("old", [50])];

  it("takes the run asked for", () => {
    expect(chooseRun(runs, "old")?.id).toBe("old");
    expect(chooseRun(runs, "new")?.id).toBe("new");
  });

  it("otherwise takes the newest run that has a checkpoint", () => {
    expect(chooseRun(runs, null)?.id).toBe("mid");
    expect(chooseRun([run("a", [])], null)).toBeUndefined();
  });
});

describe("chooseStep", () => {
  it("takes the step asked for, else the latest checkpoint", () => {
    expect(chooseStep(run("a", [100, 200]), 100)).toBe(100);
    expect(chooseStep(run("a", [100, 200]), null)).toBe(200);
    expect(chooseStep(run("a", []), null)).toBeNull();
  });
});

describe("defaultPrompt", () => {
  it("uses the run's sample prompt when it has words in it", () => {
    expect(defaultPrompt(run("a", [1], "Once upon"), undefined)).toBe("Once upon");
  });

  it("otherwise takes the first few words of the dataset", () => {
    expect(defaultPrompt(run("a", [1]), "\n\n# Title\n\nThe quick brown fox jumps over the lazy dog.")).toBe("# Title");
    expect(defaultPrompt(run("a", [1]), "The quick brown fox jumps over the lazy dog.")).toBe("The quick brown fox jumps over");
  });

  it("falls back to a word when there is nothing else", () => {
    expect(defaultPrompt(run("a", [1]), undefined)).toBe("The");
  });
});
