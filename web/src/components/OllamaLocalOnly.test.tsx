import { screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { OllamaLocalOnly, startCommand } from "./OllamaLocalOnly";

it("gives the three steps, the command for this lab and the guide", async () => {
  fakeFetch({ "/api/system": { body: { container: false } } });
  renderWithApp(<OllamaLocalOnly />);
  expect(screen.getByRole("heading", { name: "Runs need one setting first" })).toBeVisible();
  expect(screen.getAllByRole("listitem")).toHaveLength(3);
  expect(screen.getByText("OLLAMA_NO_CLOUD=1 ollama serve")).toBeVisible();
  expect(screen.getByText(/Reload this page and press Connect again/)).toBeVisible();
  expect(screen.getByRole("link", { name: "The full set-up, with the reasons" }))
    .toHaveAttribute("href", "/guides/knowledge-base-lab#use-an-already-installed-local-ollama-model");
});

it("keeps a port other than the default in the start command", () => {
  expect(startCommand("8321")).toBe("MODELLAB_OLLAMA_LOCAL_ONLY=1 scripts/start.sh");
  expect(startCommand("")).toBe("MODELLAB_OLLAMA_LOCAL_ONLY=1 scripts/start.sh");
  expect(startCommand("18321")).toBe("MODELLAB_OLLAMA_LOCAL_ONLY=1 PORT=18321 scripts/start.sh");
});

it("says when the lab runs in a container", async () => {
  fakeFetch({ "/api/system": { body: { container: true } } });
  renderWithApp(<OllamaLocalOnly what="Answers from Ollama" />);
  expect(await screen.findByText(/This lab runs in a container/)).toBeVisible();
  expect(screen.getByRole("heading", { name: "Answers from Ollama need one setting first" })).toBeVisible();
});
