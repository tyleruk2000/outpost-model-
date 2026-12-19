import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { LearningPath } from "./LearningPath";
import walk from "../../content/sampleWalk.json";

const WORKED = "Worked example from the built-in sample";
const worked = () => screen.getByRole("figure", { name: new RegExp(WORKED) });

describe("learning path", () => {
  it("opens a lesson from a shared URL and lets the learner move to the next concept", async () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=text-and-tokenisation" });
    expect(screen.getByRole("heading", { name: "Text and tokenisation", level: 2 })).toBeVisible();
    await userEvent.click(screen.getByRole("link", { name: /Next lesson/ }));
    expect(screen.getByRole("heading", { name: "Embeddings", level: 2 })).toBeVisible();
    expect(screen.getByRole("heading", { name: "Embeddings", level: 2 })).toHaveFocus();
    expect(screen.getByRole("link", { name: "Try this in Explore" })).toHaveAttribute("href", "/explore?panel=embeddings");
  });

  it("links each lesson to the course lessons that teach the same ideas step by step", () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=text-and-tokenisation" });
    expect(screen.getByRole("link", { name: "Text becomes tokens" })).toHaveAttribute("href", "/courses/how-a-language-model-writes/text-to-tokens");
  });

  it("falls back to the introduction with its first action and optional full lesson", async () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=missing" });
    expect(screen.getByRole("heading", { name: "Start here", level: 2 })).toBeVisible();
    // Changed on purpose: the first-time block below is the journey, with its actions; a row of
    // Prepare, Learn, Inspect, Experiment boxes only repeated those words.
    expect(screen.queryByRole("figure")).not.toBeInTheDocument();
    // Changed on purpose: lesson 1 and the first box both lead to the one start screen.
    expect(screen.getByRole("link", { name: "Try this on the start screen" })).toHaveAttribute("href", "/start");
    expect(within(screen.getByRole("region", { name: "Choose your starting point" })).getByRole("link", { name: "Start here" }))
      .toHaveAttribute("href", "/start");
    const reading = screen.getByText("What this lab teaches.");
    expect(reading).not.toBeVisible();
    await userEvent.click(screen.getByText("Read the full lesson and try the exercises"));
    expect(reading).toBeVisible();
  });

  it("opens a real checkpoint lesson or explains how to obtain the first saved model", async () => {
    fakeFetch({ "/api/runs": { body: [] } });
    renderWithApp(<LearningPath />, { path: "/learn?lesson=neurons-and-neural-networks" });
    // Changed on purpose: no row of Inputs, Weighted sum, Bias boxes; the checkpoint lesson below
    // works one real neuron of the learner's saved model, or says how to get one.
    expect(await screen.findByRole("link", { name: "Train a model" })).toHaveAttribute("href", "/train");
    expect(screen.getByRole("link", { name: "Read this lesson in the learning path guide" }))
      .toHaveAttribute("href", "/guides/learning-path#neurons-and-neural-networks");
    expect(screen.queryByText(/illustrative|Toy neuron/i)).not.toBeInTheDocument();
  });

  it("says what the path is for, and keeps the first-time choices to lesson 1 so a later lesson starts near the top", () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=fine-tuning-a-saved-model" });
    expect(screen.getByText(/Most have a check of your understanding and a link to the screen where you try it/)).toBeVisible();
    expect(screen.queryByRole("heading", { name: "First time here?" })).not.toBeInTheDocument();
    const pointer = within(screen.getByRole("region", { name: "Choose your starting point" }));
    expect(pointer.getByRole("link", { name: "Start here" })).toHaveAttribute("href", "/start");
    expect(pointer.getByRole("link", { name: "Follow one real example through the model" })).toHaveAttribute("href", "/learn/follow");
    // Lesson 1's block offers the Tiny laboratory too; the one-line pointer keeps all three ways in.
    expect(pointer.getByRole("link", { name: "Tiny laboratory" })).toHaveAttribute("href", "/tiny-laboratory");
  });

  it("claims a picture, a check and a link for most lessons, not each: the saved-model lessons point to guides instead", () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=follow-your-first-saved-model" });
    expect(screen.getByRole("heading", { name: "Follow your first saved model", level: 2 })).toBeVisible();
    expect(screen.queryByText(/Check your understanding/)).not.toBeInTheDocument();
    expect(screen.queryByText(/each with a picture/)).not.toBeInTheDocument();
  });

  it("teaches fine-tuning between generation and retrieval, with its own picture and a way to try it", () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=fine-tuning-a-saved-model" });
    expect(screen.getByRole("heading", { name: "Fine-tuning a saved model", level: 2 })).toBeVisible();
    expect(worked()).toHaveTextContent(`${walk.tiny.parameters.toLocaleString("en-GB")} weights`);
    expect(worked()).toHaveTextContent("IDs 32, 265, 97, 100, 121");
    expect(screen.getByRole("link", { name: "Try this in Fine-tune a saved model" })).toHaveAttribute("href", "/train/fine-tune");
    expect(screen.getByRole("link", { name: "Previous lesson: Inference and generation" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Next lesson: Build a real document assistant" })).toBeVisible();
  });

  it("draws eight lessons as the built-in sample's own numbers, labelled as an illustration", () => {
    const cases: [string, string[]][] = [
      ["data-training-and-validation", ["19,779 characters", "17,802 characters", "1,977 characters", "11,772 tokens", "1,322 tokens"]],
      ["embeddings", ["ID 265", "300 rows × 64 columns", "64 numbers"]],
      ["attention-and-the-transformer", ["8 tokens", "64 → 256 → 64"]],
      ["loss-and-evaluation", ["1/300", "ID 32", "5.704 nats"]],
      ["backpropagation-and-training", ["123,392 gradients", "0.003"]],
      ["cpus-gpus-and-memory", ["493,568 bytes", "a gradient and AdamW’s two running averages", "1,480,704 bytes"]],
      ["inference-and-generation", ["66, 101, 277", "300 tokens", "64"]],
      ["fine-tuning-a-saved-model", ["123,392 weights"]],
    ];
    for (const [lesson, values] of cases) {
      const { unmount } = renderWithApp(<LearningPath />, { path: `/learn?lesson=${lesson}` });
      const figure = worked();
      for (const value of values) expect(figure).toHaveTextContent(value);
      expect(figure).toHaveTextContent(/an illustration, not a measurement of your lab/);
      expect(figure).not.toHaveTextContent(/Why\?/);
      unmount();
    }
  });

  it.each(["start-here", "follow-your-first-saved-model", "text-and-tokenisation", "neurons-and-neural-networks",
    "build-a-real-document-assistant", "other-kinds-of-models-and-what-comes-next"])("draws no row of vocabulary boxes on %s", lesson => {
    fakeFetch({ "/api/runs": { body: [] } });
    renderWithApp(<LearningPath />, { path: `/learn?lesson=${lesson}` });
    expect(screen.queryByRole("figure", { name: /The idea in pictures|Worked example/ })).not.toBeInTheDocument();
  });

  it("says how many lessons draw a worked example, and keeps the claim true", () => {
    renderWithApp(<LearningPath />, { path: "/learn" });
    expect(screen.getByText(/8 draw the idea as a worked example from the built-in sample/)).toBeVisible();
  });
});
