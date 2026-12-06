import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../test/render";
import { ChartTile, ChartTiles, Sparkline, sparklineLabel } from "./ChartTile";

const points = [{ x: 1, y: 3 }, { x: 2, y: 2 }, { x: 3, y: 1.5 }];

describe("Sparkline", () => {
  it("names its first and last points in words, so it is never a picture alone", () => {
    expect(sparklineLabel("Learning rate", points, (value) => value.toFixed(1))).toBe("Learning rate: 3.0 at step 1, 1.5 at step 3");
    renderWithApp(<Sparkline name="Learning rate" points={points} colour={3} />);
    expect(screen.getByRole("img", { name: "Learning rate: 3 at step 1, 1.5 at step 3" })).toBeInTheDocument();
  });

  it("draws nothing for fewer than two points", () => {
    const { container } = renderWithApp(<Sparkline name="Speed" points={[{ x: 1, y: 3 }]} colour={4} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("ChartTile", () => {
  const tile = (path = "/") => renderWithApp(
    <ChartTiles label="Everything else this run recorded">
      <ChartTile id="learning-rate" title="Learning rate" value="0.0003 at step 120" summary="How big each weight change is allowed to be."
        picture={<Sparkline name="Learning rate" points={points} colour={3} />} anchors={["learning-rate-detail"]}>
        <h2 id="learning-rate-detail" tabIndex={-1}>The full chart</h2>
      </ChartTile>
    </ChartTiles>,
    { path },
  );

  it("starts closed, with its title, its key number, a line on what is inside and a small picture", () => {
    tile();
    const region = screen.getByRole("region", { name: "Learning rate" });
    const toggle = within(region).getByRole("button", { name: /^Learning rate/ });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(toggle).toHaveTextContent("0.0003 at step 120");
    expect(toggle).toHaveTextContent("How big each weight change is allowed to be.");
    expect(within(region).getByRole("img", { name: /Learning rate: 3 at step 1/ })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "The full chart" })).not.toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Everything else this run recorded" })).toBeInTheDocument();
  });

  it("opens in place to the full chart, and closes again", async () => {
    tile();
    const toggle = screen.getByRole("button", { name: /^Learning rate/ });
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("heading", { name: "The full chart" })).toBeVisible();
    expect(screen.getByRole("region", { name: "Learning rate" })).toHaveAttribute("data-open", "true");
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("heading", { name: "The full chart" })).not.toBeInTheDocument();
  });

  it("opens by itself, focused on the place a link names, when the address points inside it", () => {
    tile("/#learning-rate-detail");
    expect(screen.getByRole("button", { name: /^Learning rate/ })).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("heading", { name: "The full chart" })).toHaveFocus();
  });

  it("opens when the address names the tile itself", () => {
    tile("/#learning-rate");
    expect(screen.getByRole("button", { name: /^Learning rate/ })).toHaveAttribute("aria-expanded", "true");
  });

  it("opens again from a link to the address already shown, after it was closed", async () => {
    renderWithApp(<>
      <a href="#learning-rate-detail">See the full chart</a>
      <ChartTiles label="Everything else this run recorded">
        <ChartTile id="learning-rate" title="Learning rate" value="0.0003" summary="The multiplier." anchors={["learning-rate-detail"]}>
          <h2 id="learning-rate-detail" tabIndex={-1}>The full chart</h2>
        </ChartTile>
      </ChartTiles>
    </>, { path: "/#learning-rate-detail" });
    const toggle = screen.getByRole("button", { name: /^Learning rate/ });
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(screen.getByRole("link", { name: "See the full chart" }));
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("heading", { name: "The full chart" })).toHaveFocus();
  });
});
