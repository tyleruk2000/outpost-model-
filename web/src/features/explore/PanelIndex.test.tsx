import { fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { renderWithApp } from "../../test/render";
import { PanelIndex } from "./PanelIndex";
import type { Section } from "./state";

const ALL: Section[] = ["tokens", "embeddings", "attention", "layers", "neurons", "odds", "attribution", "surprise", "walkthrough", "step", "compare"];
const href = (section: Section) => `/explore?panel=${section}`;

function draw(current: Section, onGo = vi.fn(), panels = ALL) {
  renderWithApp(<PanelIndex panels={panels} current={current} hrefFor={href} onGo={onGo}><p>Token 3 of 3</p></PanelIndex>);
  return onGo;
}

describe("PanelIndex", () => {
  it("groups the panels under the question each answers, each a link named by its heading with a line on what it shows", () => {
    draw("odds");
    const index = screen.getByRole("navigation", { name: "Panels on this page" });
    const groups = within(index).getAllByRole("list");
    const questions = ["What will it say next?", "What does it read?", "Where is it looking?", "Why did it say that?", "How sure was it?"];
    expect(groups).toHaveLength(questions.length);
    questions.forEach((question, at) => expect(groups[at]).toHaveAccessibleName(question));
    expect(within(index).getAllByRole("link").map((link) => link.getAttribute("aria-label"))).toEqual([
      "Next-token odds", "Step through", "Tokens", "Embeddings", "Attention", "Layers", "Which parts made the answer", "Neurons", "Walkthrough", "Surprise", "Compare",
    ]);
    expect(within(index).getByRole("link", { name: "Attention" })).toHaveAttribute("href", "/explore?panel=attention");
    expect(within(index).getByRole("link", { name: "Attention" })).toHaveAccessibleDescription("Which tokens, up to this one, each head reads.");
  });

  it("marks the panel shown and says where it is among them", () => {
    draw("odds");
    expect(screen.getByRole("link", { name: "Next-token odds" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: "Tokens" })).not.toHaveAttribute("aria-current");
    expect(screen.getByRole("button", { name: "Panel 1 of 11: Next-token odds" })).toHaveAttribute("aria-expanded", "false");
  });

  it("leaves out the questions this model has no panel for", () => {
    draw("tokens", vi.fn(), ["tokens", "attention"]);
    expect(screen.queryByText("What will it say next?")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Panel 1 of 2: Tokens" })).toBeInTheDocument();
  });

  it("shows the panel chosen and folds the list away again", async () => {
    const onGo = draw("tokens");
    const toggle = screen.getByRole("button", { name: "Panel 3 of 11: Tokens" });
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(screen.getByRole("link", { name: "Surprise" }));
    expect(onGo).toHaveBeenCalledWith("surprise", "choose");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
  });

  it("leaves a click with a modifier key to the browser, so a panel can open in a new tab", () => {
    const onGo = draw("tokens");
    fireEvent.click(screen.getByRole("link", { name: "Surprise" }), { ctrlKey: true });
    expect(onGo).not.toHaveBeenCalled();
  });

  it("shows the neighbouring panel with one arrow key, keeping focus in the index", async () => {
    const onGo = draw("odds");
    const odds = screen.getByRole("link", { name: "Next-token odds" });
    odds.focus();
    await userEvent.keyboard("{ArrowDown}");
    expect(onGo).toHaveBeenLastCalledWith("step", "step");
    expect(screen.getByRole("link", { name: "Step through" })).toHaveFocus();
    await userEvent.keyboard("{End}");
    expect(onGo).toHaveBeenLastCalledWith("compare", "step");
    await userEvent.keyboard("{ArrowRight}");
    expect(onGo).toHaveBeenCalledTimes(2);
    await userEvent.keyboard("{Home}");
    expect(onGo).toHaveBeenLastCalledWith("odds", "step");
    await userEvent.keyboard("{ArrowUp}");
    expect(onGo).toHaveBeenCalledTimes(3);
  });

  it("holds what it is given beside the list, such as the chosen token", () => {
    draw("odds");
    expect(screen.getByText("Token 3 of 3")).toBeInTheDocument();
  });
});
