import { describe, expect, it } from "vitest";
import type { RunInfo } from "../../api/types";
import { chooseRun, chooseStep, defaultPrompt, PANEL_QUESTIONS, panelOrder, readParams, shownPanel, writeParams } from "./state";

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

describe("the panels grouped by the question each answers", () => {
  it("puts every panel under exactly one question, the next token first", () => {
    const all = PANEL_QUESTIONS.flatMap((group) => group.panels);
    expect(new Set(all).size).toBe(all.length);
    expect([...all].sort()).toEqual(["attention", "attribution", "compare", "embeddings", "layers", "neurons", "odds", "step", "surprise", "tokens", "walkthrough"]);
    expect(PANEL_QUESTIONS.map((group) => group.question)).toEqual([
      "What will it say next?", "What does it read?", "Where is it looking?", "Why did it say that?", "How sure was it?",
    ]);
    expect(panelOrder(["tokens", "odds", "compare", "step"])).toEqual(["odds", "step", "tokens", "compare"]);
  });
});

describe("shownPanel", () => {
  const all = ["tokens", "embeddings", "attention", "layers", "neurons", "odds", "attribution", "surprise", "walkthrough", "step", "compare"] as const;
  const params = (search: string) => readParams(new URLSearchParams(search));

  it("shows the panel the address names, when this model has it", () => {
    expect(shownPanel(params("panel=attention"), [...all])).toBe("attention");
    expect(shownPanel(params("panel=attention"), ["tokens", "odds"])).toBe("odds");
  });

  it("opens on the next-token odds, or the first panel this model has", () => {
    expect(shownPanel(params(""), [...all])).toBe("odds");
    expect(shownPanel(params(""), ["tokens", "attention"])).toBe("tokens");
  });

  it("keeps older links that carry a panel's own settings, without panel=, landing on that panel", () => {
    expect(shownPanel(params("run2=abc"), [...all])).toBe("compare");
    expect(shownPanel(params("ssrc=own&stext=hi"), [...all])).toBe("surprise");
    expect(shownPanel(params("nlayer=1&neuron=4"), [...all])).toBe("neurons");
    expect(shownPanel(params("off=h0.1"), [...all])).toBe("attribution");
  });
});
