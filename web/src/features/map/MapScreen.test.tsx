import { fireEvent, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { readFileSync } from "node:fs";
import { layers as diagramLayers } from "./layers";
import { MapScreen } from "./MapScreen";

const layers = [
  ["Models", "PyTorch", "Here now", "Walkthrough", "/explore?panel=walkthrough"],
  ["Model access and serving", "llama.cpp", "Here now", "Chat API in Settings", "/settings"],
  ["Embeddings and retrieval libraries", "Sentence Transformers", "Here now", "Inspect a passage encoder", "/embeddings/inspect"],
  ["Data and vector stores", "pgvector", "Here now", "Search passages in the Knowledge-base lab", "/knowledge"],
  ["Backend and orchestration", "FastAPI", "Here now", "Architecture guide", "architecture"],
  ["Frontend", "React", "Here now", "Chat", "/chat"],
] as const;

describe("Map", () => {
  beforeEach(() => {
    fakeFetch({ "/api/source/unembed": { body: { name: "unembed", file: "server/modellab/model/gpt.py", start_line: 1, code: "scores = self.head(x)" } } });
  });

  it("shows all six selectable layers, what they do, the tools and the lab's choices", async () => {
    renderWithApp(<MapScreen />);
    const diagram = screen.getByRole("group", { name: "Application layers" });
    expect(within(diagram).getAllByRole("button")).toHaveLength(6);
    expect(within(diagram).getByRole("button", { pressed: true })).toHaveAccessibleName("Models");
    expect(screen.getByRole("link", { name: "Explore" })).toHaveAttribute("href", "/explore");
    expect(screen.getByText(/where a change to an application belongs/)).toBeVisible();
    expect(screen.getByText(/change quickly/i)).toBeVisible();
    for (const [title, example, status, label, destination] of layers) {
      const button = within(diagram).getByRole("button", { name: title });
      expect(button.closest("svg")).toBeInTheDocument();
      fireEvent.click(button);
      expect(button).toHaveAttribute("aria-pressed", "true");
      const detail = within(screen.getByRole("region", { name: title }));
      for (const part of ["What it does", "Open tools", "In this lab", "See it working"]) {
        expect(detail.getByRole("heading", { name: part })).toBeVisible();
      }
      expect(detail.getByText(example, { exact: false })).toBeVisible();
      expect(detail.getByText(status)).toBeVisible();
      const link = detail.getByRole("link", { name: label });
      expect(within(detail.getByRole("group", { name: "Here now" })).getByRole("link", { name: label })).toBe(link);
      const href = link.getAttribute("href");
      if (title === "Backend and orchestration") expect(href).toContain(destination);
      else expect(href).toBe(destination);
    }
    expect(await screen.findByText("server/modellab/model/gpt.py")).toBeVisible();
  });

  it("keeps the local guide in step with each layer’s examples, lab choices and availability", () => {
    const prose = readFileSync("../docs/the-stack.md", "utf8").replace(/\s+/g, " ");
    for (const layer of diagramLayers) {
      for (const part of [layer.name, layer.purpose, layer.tools, layer.lab, layer.next]) {
        expect(prose).toContain(part);
      }
    }
  });

  it.each(["Enter", " "])("can select a layer with the keyboard (%j)", (key) => {
    renderWithApp(<MapScreen />);
    const layer = screen.getByRole("button", { name: "Frontend" });
    expect(layer).toHaveAttribute("tabindex", "0");
    layer.focus();
    fireEvent.keyDown(layer, { key });
    expect(layer).toHaveFocus();
    expect(layer).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("region", { name: "Frontend" })).toBeVisible();
  });

  it("says first what the map is for: deciding where a change to an application belongs", () => {
    renderWithApp(<MapScreen />);
    expect(screen.getByText(/where a change to an application belongs/)).toBeVisible();
    expect(screen.queryByText(/check mark shows/)).not.toBeInTheDocument();
    // The page guide just below already names the screen, server code, storage and model jobs.
    expect(screen.queryByText(/each do one job/)).not.toBeInTheDocument();
  });

  it.each(["/map", "/map?view=patterns"])("draws no box row of page vocabulary above the real diagram or table on %s", path => {
    // The layer diagram and the pattern table below are the pictures; a "Question → Application
    // → Response" or "Choose → Read → Open" row only repeated their words.
    renderWithApp(<MapScreen />, { path });
    expect(screen.queryByRole("figure", { name: "Follow the steps" })).not.toBeInTheDocument();
    expect(screen.getByText(/Try this first\./)).toBeVisible();
  });

  it("offers the two model jobs from the Models layer", () => {
    renderWithApp(<MapScreen />);
    const detail = within(screen.getByRole("region", { name: "Models" }));
    expect(detail.getByText(/embedding model.*question or passage.*vector/)).toBeVisible();
    expect(detail.getByRole("link", { name: "Inspect an embedding model" })).toHaveAttribute("href", "/embeddings/inspect");
    expect(detail.getByRole("link", { name: "Walkthrough" })).toHaveAttribute("href", "/explore?panel=walkthrough");
  });

  it("distinguishes saved local snapshots from the example external stores", () => {
    renderWithApp(<MapScreen />);
    const layer = screen.getByRole("button", { name: "Data and vector stores" });
    layer.focus();
    fireEvent.keyDown(layer, { key: "Enter" });
    const detail = within(screen.getByRole("region", { name: "Data and vector stores" }));
    expect(detail.getByText(/saved snapshot.*local files/)).toBeVisible();
    expect(detail.getByRole("link", { name: "Search passages in the Knowledge-base lab" })).toHaveAttribute("href", "/knowledge");
  });

  it("says in plain words what the output layer and the sampler do", async () => {
    renderWithApp(<MapScreen />);
    const flow = await screen.findByRole("figure", { name: "Where this fits" });
    expect(flow).toHaveTextContent("One run of the GPT over its input (a forward pass)");
    expect(flow).toHaveTextContent("rescales each vector to a steady size (the final layer norm, when the model has it on)");
    expect(flow).toHaveTextContent("one learned row per vocabulary token (the output projection)");
    expect(flow).toHaveTextContent("the sampler, the code that picks each next token,");
  });
});
