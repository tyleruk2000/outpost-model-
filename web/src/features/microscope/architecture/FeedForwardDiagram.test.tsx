import { screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../../test/fakes";
import { renderWithApp } from "../../../test/render";
import { catalogueFixture } from "./architectureFixtures";
import { architecturePath, buildArchitecture } from "./architectureModel";
import { FeedForwardDiagram } from "./FeedForwardDiagram";

function feedForward(overrides = {}) {
  const catalogue = catalogueFixture(overrides);
  const model = buildArchitecture(catalogue);
  const node = architecturePath(model.nodes, "block-1-feed-forward").at(-1)!;
  return { node, build: catalogue.manifest.architecture };
}

it("draws the saved block's width, the four-times expansion, GELU and the projection with real parameter counts", () => {
  fakeFetch({});
  const { node, build } = feedForward();
  renderWithApp(<FeedForwardDiagram node={node} build={build} />);
  const picture = screen.getByRole("img", { name: /Feed-forward branch of this block/ });
  // Width 12: fc is 48 × 12 weights + 48 biases = 624; proj is 12 × 48 + 12 = 588.
  expect(picture).toHaveAccessibleName(expect.stringContaining("Expansion (fc), 12 → 48 · 624 parameters"));
  expect(picture).toHaveAccessibleName(expect.stringContaining("GELU, 48 values"));
  expect(picture).toHaveAccessibleName(expect.stringContaining("Projection back (proj), 48 → 12 · 588 parameters"));
  expect(picture).toHaveAccessibleName(expect.stringContaining("Added to the stream"));
  expect(screen.getByText(/The expansion is 4 times the width.*hold 1,212 parameters in this block/)).toBeInTheDocument();
  expect(screen.getByText(/blocks.1.mlp.fc/)).toBeInTheDocument();
});

it("says the output replaces the stream when residual connections are off, and draws nothing without an MLP", () => {
  fakeFetch({});
  const off = feedForward({ use_residual: false, use_layer_norm: false });
  const { unmount } = renderWithApp(<FeedForwardDiagram node={off.node} build={off.build} />);
  const picture = screen.getByRole("img", { name: /Feed-forward branch/ });
  expect(picture).toHaveAccessibleName(expect.stringContaining("Replaces the stream"));
  expect(picture).toHaveAccessibleName(expect.stringContaining("Layer norm switched off"));
  expect(screen.getByText(/the output replaces the stream/)).toBeInTheDocument();
  unmount();
  const none = feedForward({ use_mlp: false });
  const { container } = renderWithApp(<FeedForwardDiagram node={none.node} build={none.build} />);
  expect(container.querySelector("figure")).toBeNull();
});

it("draws every box truly to scale: the expansion's box is four times as wide as the stream's", () => {
  fakeFetch({});
  const { node, build } = feedForward();
  const { container } = renderWithApp(<FeedForwardDiagram node={node} build={build} />);
  const widths = [...container.querySelectorAll(".feed-forward__stage rect")].map(rect => Number(rect.getAttribute("width")));
  expect(widths).toHaveLength(6);
  const [streamIn, norm, fc, gelu, proj, join] = widths as [number, number, number, number, number, number];
  expect(fc / streamIn).toBeCloseTo(4, 6);
  expect(gelu / norm).toBeCloseTo(4, 6);
  expect(new Set([streamIn, norm, proj, join]).size).toBe(1);
  expect(screen.getByText(/drawn in proportion to how many values/)).toBeInTheDocument();
});
