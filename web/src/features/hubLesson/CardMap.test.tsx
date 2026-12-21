import { screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { CardMap } from "./CardMap";
import { lessonStatus } from "./statusFixture";

const card = lessonStatus().sam3_card;

it("says it is a record of the card's headings on a date, from a named page, not the live page", () => {
  renderWithApp(<CardMap card={card} />);
  const map = screen.getByRole("region", { name: "SAM 3’s card: which block to read" });
  expect(map).not.toHaveTextContent("most people");
  expect(map).toHaveTextContent("You need one block: the transformers “Text-Only Prompts” example for a picture and a phrase.");
  expect(map).toHaveTextContent("The others are variations: other prompts, several pictures at once (a batch), video, or the other library.");
  expect(map).toHaveTextContent("recorded from huggingface.co/facebook/sam3 on 21 December 2026");
  expect(map).toHaveTextContent("a record of the page on that date, not the live page");
  expect(within(map).getByRole("link", { name: "huggingface.co/facebook/sam3" })).toHaveAttribute("href", "https://huggingface.co/facebook/sam3");
});

it("lists every recorded heading once, in the card's order", () => {
  renderWithApp(<CardMap card={card} />);
  const map = screen.getByRole("region", { name: "SAM 3’s card: which block to read" });
  const shown = [...map.querySelectorAll("[data-heading]")].map((node) => node.getAttribute("data-heading"));
  expect(shown).toEqual(card.headings.map((heading) => heading.text));
});

it("groups the card's sections by library, what you give the model, and pictures or video", () => {
  renderWithApp(<CardMap card={card} />);
  const section = (name: string) => screen.getByRole("listitem", { name });
  expect(section("Basic Usage")).toHaveTextContent("Library: Meta’s own sam3 package");
  const images = section("SAM3 - Promptable Concept Segmentation (PCS) for Images");
  expect(images).toHaveTextContent("Library: transformers");
  expect(images).toHaveTextContent("You give it: a phrase, or example boxes");
  expect(images).toHaveTextContent("Pictures");
  const trackerVideo = section("SAM3 Tracker Video - Promptable Visual Segmentation (PVS) for Videos");
  expect(trackerVideo).toHaveTextContent("You give it: clicks or boxes");
  expect(trackerVideo).toHaveTextContent("Video");
  expect(screen.getByText("Usage with 🤗 Transformers")).toBeInTheDocument();
});

it("marks “Text-Only Prompts” as the one this page explains, in words, and says why the rest can wait", () => {
  renderWithApp(<CardMap card={card} />);
  const chosen = screen.getByRole("listitem", { name: "Text-Only Prompts" });
  expect(chosen).toHaveTextContent("Read this one");
  expect(chosen).toHaveTextContent("one picture and one phrase");
  expect(screen.getAllByText("Read this one")).toHaveLength(1);
  expect(screen.getByRole("listitem", { name: "Single Bounding Box Prompt" })).toHaveTextContent("Can wait: another prompt");
  expect(screen.getByRole("listitem", { name: "Batched Inference with Text Prompts" })).toHaveTextContent("Can wait: several pictures at once");
  const streaming = screen.getAllByRole("listitem", { name: "Streaming Video Inference" });
  expect(streaming).toHaveLength(2);
  for (const item of streaming) expect(item).toHaveTextContent("Can wait: video");
  expect(screen.getByRole("listitem", { name: "Basic Usage" })).toHaveTextContent("Can wait: the other library");
});

it("still lists a heading the lab has no note for, saying so", () => {
  renderWithApp(<CardMap card={{ ...card, headings: [...card.headings, { level: 4, text: "Something new" }] }} />);
  expect(screen.getByRole("listitem", { name: "Something new" })).toHaveTextContent("The lab recorded this heading but has no note on it.");
});
