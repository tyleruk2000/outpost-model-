import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { SeeElsewhere, ResourceList } from "../../components/SeeElsewhere";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { resources, type ResourceTopic } from "../../content/resources";
import { Resources } from "./Resources";

const firstSeven = ["TensorFlow Playground", "Transformer Explainer", "TensorBloom", "Weights & Biases", "TensorBoard", "trackio", "LLaMA-Factory"];
const panelTopics: ResourceTopic[] = ["training", "forward-pass", "comparison", "timeline", "hardware"];

describe("Resources", () => {
  it("gives each named tool a checked address, a place in a panel and the same entry in the guide", () => {
    const guide = readFileSync("../docs/resources.md", "utf8");
    expect(resources.slice(0, 7).map((resource) => resource.title)).toEqual(firstSeven);
    for (const resource of resources) {
      expect(new URL(resource.href).protocol).toBe("https:");
      expect(resource.topics.some((topic) => panelTopics.includes(topic))).toBe(true);
      expect(guide).toContain(`[${resource.title}](${resource.href})`);
      if (resource.checked === null) {
        expect(guide).toContain("not checked");
      } else {
        expect(resource.checked).toMatch(/^\d{4}-\d{2}-\d{2}$/);
        expect(guide).toContain(resource.checked);
        expect(guide).toContain([resource.what, resource.look, resource.when].join(" "));
      }
    }
  });

  it("groups the links by subject and makes no fetch when the page opens", async () => {
    const fetch = fakeFetch({});
    renderWithApp(<Resources />);
    expect(screen.getByRole("heading", { name: "Resources", level: 1 })).toBeInTheDocument();
    for (const resource of resources) {
      const group = screen.getByRole("region", { name: resource.group });
      expect(within(group).getByRole("link", { name: resource.title })).toHaveAttribute("href", resource.href);
    }
    expect(screen.getAllByRole("link").filter(link => link.getAttribute("target") === "_blank")).toHaveLength(resources.length);
    const row = screen.getByRole("link", { name: "TensorFlow Playground" }).closest("li")!;
    expect(within(row).getByText(/A small neural network learns/)).toBeVisible();
    const experiment = within(row).getByText(/Change the learning rate/);
    expect(experiment).not.toBeVisible();
    const user = userEvent.setup();
    await user.click(within(row).getByText("What to try"));
    expect(experiment).toBeVisible();
    const background = screen.getByText("How to choose a tool for an experiment", { exact: true });
    const guideLink = screen.getByText("Start from zero: the learning path");
    expect(guideLink).not.toBeVisible();
    await user.click(background);
    expect(screen.getByRole("link", { name: "Start from zero: the learning path" })).toHaveAttribute("href", "/learn");
    expect(screen.getByText(/After you understand how this lab turns text into tokens/)).toBeVisible();
    await user.click(background);
    expect(guideLink).not.toBeVisible();
    await screen.findByRole("complementary", { name: "Where to look next" });
    expect(fetch).not.toHaveBeenCalled();
  });

  it("records an unchecked page without a description", () => {
    render(<ResourceList entries={[{ title: "Unverified", href: "https://example.org/", checked: null }]} />);
    expect(screen.getByRole("listitem").textContent).toMatch(/^Unverified\s+not checked\.?$/i);
  });

  it.each([
    ["training", ["TensorFlow Playground", "TensorBloom", "LLaMA-Factory"]],
    ["forward-pass", ["Transformer Explainer", "Dentro AI visualisations", "Dentro next-token prediction", "Brendan Bycroft’s LLM visualisation"]],
    ["comparison", ["Weights & Biases", "TensorBoard", "trackio"]],
    ["timeline", ["TensorBloom", "TensorBoard"]],
    ["hardware", ["Weights & Biases system metrics", "TensorBoard Profiler"]],
  ] satisfies [ResourceTopic, string[]][])("only shows the %s panel's links and opens them outside the lab", (topic, titles) => {
    const fetch = fakeFetch({});
    render(<SeeElsewhere topic={topic} />);
    const links = within(screen.getByRole("complementary", { name: "See elsewhere" })).getAllByRole("link");
    expect(links.map((link) => link.textContent)).toEqual(titles);
    for (const link of links) {
      expect(link).toHaveAttribute("target", "_blank");
      expect(link).toHaveAttribute("rel", "noreferrer");
    }
    for (const resource of resources.filter((entry) => entry.topics.includes(topic))) {
      if (resource.checked !== null) {
        expect(screen.getByText(resource.look)).toBeInTheDocument();
        expect(screen.queryByText(resource.when, { exact: false })).not.toBeInTheDocument();
      }
    }
    expect(fetch).not.toHaveBeenCalled();
  });
});

it("links the requested visual references with local practice and evidence descriptions", async () => {
  const fetch = fakeFetch({});
  renderWithApp(<Resources />);
  for (const [title, destination] of [
    ["Dentro AI visualisations", "/learn/follow"], ["Dentro next-token prediction", "/chat"],
    ["Brendan Bycroft’s LLM visualisation", "/tiny-laboratory"], ["Transformer Explainer", "/learn/follow"],
  ]) {
    const link = screen.getByRole("link", { name: title });
    link.focus(); expect(link).toHaveFocus();
    expect(link).toHaveAttribute("target", "_blank");
    const card = within(link.closest("li")!);
    await userEvent.click(card.getByText("What to try"));
    expect(card.getByText(/Evidence:/)).toBeVisible();
    expect(card.getByRole("link", { name: /Try in Model lab:/ })).toHaveAttribute("href", destination);
  }
  expect(fetch).not.toHaveBeenCalled();
  expect(document.querySelector("iframe, link[rel=prefetch], link[rel=preconnect]")).toBeNull();
});
