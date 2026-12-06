import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PanelIndex } from "./PanelIndex";
import type { Section } from "./state";

const ALL: Section[] = ["tokens", "embeddings", "attention", "layers", "neurons", "odds", "attribution", "surprise", "walkthrough", "step", "compare"];

describe("PanelIndex", () => {
  it("lists every panel on the page in order, each named by its heading", () => {
    render(<PanelIndex panels={ALL} current={null} onGo={() => undefined} />);
    const index = screen.getByRole("navigation", { name: "Panels on this page" });
    const names = within(index).getAllByRole("button").filter((button) => !button.hasAttribute("aria-expanded")).map((button) => button.getAttribute("aria-label") ?? button.textContent);
    expect(names).toEqual([
      "Tokens",
      "Embeddings",
      "Attention",
      "Layers",
      "Neurons",
      "Next-token odds",
      "Which parts made the answer",
      "Surprise",
      "Walkthrough",
      "Step through",
      "Compare",
    ]);
  });

  it("marks the panel in view and says where it is among them", () => {
    render(<PanelIndex panels={ALL} current="odds" onGo={() => undefined} />);
    expect(screen.getByRole("button", { name: "Next-token odds" })).toHaveAttribute("aria-current", "location");
    expect(screen.getByRole("button", { name: "Tokens" })).not.toHaveAttribute("aria-current");
    expect(screen.getByRole("button", { name: "Panel 6 of 11: Next-token odds" })).toHaveAttribute("aria-expanded", "false");
  });

  it("names how many panels there are before one is in view", () => {
    render(<PanelIndex panels={["tokens", "odds"]} current={null} onGo={() => undefined} />);
    expect(screen.getByRole("button", { name: "Panels on this page: 2" })).toBeInTheDocument();
  });

  it("goes to the panel chosen and folds the list away again", async () => {
    const onGo = vi.fn();
    render(<PanelIndex panels={ALL} current="tokens" onGo={onGo} />);
    const toggle = screen.getByRole("button", { name: "Panel 1 of 11: Tokens" });
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(screen.getByRole("button", { name: "Surprise" }));
    expect(onGo).toHaveBeenCalledWith("surprise");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
  });

  it("holds what it is given beside the list, such as the chosen token", () => {
    render(
      <PanelIndex panels={ALL} current={null} onGo={() => undefined}>
        <p>Token 3 of 3</p>
      </PanelIndex>,
    );
    expect(screen.getByText("Token 3 of 3")).toBeInTheDocument();
  });
});
