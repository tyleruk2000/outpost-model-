import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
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

  it("recalculates the toy neuron and distinguishes its zero-output region", async () => {
    renderWithApp(<LearningPath />, { path: "/learn?lesson=neurons-and-neural-networks" });
    expect(screen.getByRole("status", { name: "Toy neuron result" })).toHaveTextContent("1.10");
    const weight = screen.getByRole("spinbutton", { name: "Weight" });
    await userEvent.clear(weight);
    await userEvent.type(weight, "-1");
    expect(screen.getByRole("status", { name: "Toy neuron result" })).toHaveTextContent("-1.90");
    expect(screen.getByRole("status", { name: "Toy neuron result" })).toHaveTextContent("Output: 0.00");
  });
});
