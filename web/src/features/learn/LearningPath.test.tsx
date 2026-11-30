import { screen } from "@testing-library/react";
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

  it("falls back to the introduction for an unknown lesson", () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=missing" });
    expect(screen.getByRole("heading", { name: "Start here", level: 2 })).toBeVisible();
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
});
