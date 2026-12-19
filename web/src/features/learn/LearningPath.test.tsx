import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { LearningPath } from "./LearningPath";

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

  it("falls back to the introduction with its diagram, first action and optional full lesson", async () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=missing" });
    expect(screen.getByRole("heading", { name: "Start here", level: 2 })).toBeVisible();
    const flow = screen.getByRole("figure", { name: "The idea in pictures" });
    expect(flow.querySelectorAll("li svg[aria-hidden=true]")).toHaveLength(4);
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
    expect(screen.getByText("Weighted sum").closest("li")).not.toHaveTextContent(/bias/i);
    expect(screen.getByText("Add the bias").closest("li")).toHaveTextContent(/weighted sum/i);
    expect(await screen.findByRole("link", { name: "Train a model" })).toHaveAttribute("href", "/train");
    expect(screen.getByRole("link", { name: "Read this lesson in the learning path guide" }))
      .toHaveAttribute("href", "/guides/learning-path#neurons-and-neural-networks");
    expect(screen.queryByText(/illustrative|Toy neuron/i)).not.toBeInTheDocument();
  });

  it("says what the path is for, and keeps the first-time choices to lesson 1 so a later lesson starts near the top", () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=fine-tuning-a-saved-model" });
    expect(screen.getByText(/Most have a picture, a check of your understanding and a link to the screen where you try it/)).toBeVisible();
    expect(screen.queryByRole("heading", { name: "First time here?" })).not.toBeInTheDocument();
    const pointer = within(screen.getByRole("region", { name: "Choose your starting point" }));
    expect(pointer.getByRole("link", { name: "Start here" })).toHaveAttribute("href", "/start");
    expect(pointer.getByRole("link", { name: "Follow one real example through the model" })).toHaveAttribute("href", "/learn/follow");
    expect(pointer.queryByRole("link", { name: "Tiny laboratory" })).not.toBeInTheDocument();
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
    const flow = screen.getByRole("figure", { name: "The idea in pictures" });
    expect(flow.querySelectorAll("li svg[aria-hidden=true]")).toHaveLength(4);
    expect(screen.getByText("Copy saved weights")).toBeVisible();
    expect(screen.getByRole("link", { name: "Try this in Fine-tune a saved model" })).toHaveAttribute("href", "/train/fine-tune");
    expect(screen.getByRole("link", { name: "Previous lesson: Inference and generation" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Next lesson: Build a real document assistant" })).toBeVisible();
  });
});
