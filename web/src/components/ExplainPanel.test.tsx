import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { allTopics, loadExplain } from "../content/explain";
import { entries as start } from "../content/explain/start";
import { fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { ExplainPanel } from "./ExplainPanel";

const excerpt = {
  name: "block",
  file: "server/modellab/model/gpt.py",
  start_line: 142,
  code: "class Block(nn.Module):\n    def forward(self, x):\n        x = x + self.attn(self.ln_1(x))",
};

describe("ExplainPanel", () => {
  it("loads the topic's text, saying so meanwhile, then shows its title and body", async () => {
    fakeFetch({ "/api/source/block": { body: excerpt } });
    renderWithApp(<ExplainPanel topic="the_model" />);
    expect(screen.getByText(/Loading the explanation/)).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: start.the_model.title })).toBeInTheDocument();
    expect(screen.getByRole("complementary", { name: start.the_model.title })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Read how one token moves through the model" }))
      .toHaveAttribute("href", "/guides/concepts-following-one-token");
    expect(screen.getByText(/What you are looking at/)).toBeInTheDocument();
    expect(screen.queryByText(/Loading the explanation/)).not.toBeInTheDocument();
  });

  it("requests the topic's excerpt and shows its file and line", async () => {
    expect(start.the_model.excerpt).toBe("block");
    const fetch = fakeFetch({ "/api/source/block": { body: excerpt } });
    renderWithApp(<ExplainPanel topic="the_model" />);
    const summary = await screen.findByText(/Read the Python.*3 lines/i);
    expect(summary.closest("details")).not.toHaveAttribute("open");
    expect(screen.getByRole("figure", { name: /where this fits/i })).toBeVisible();
    const lesson = screen.getByText("Read the explanation and worked example");
    expect(lesson.closest("details")).not.toHaveAttribute("open");
    expect(screen.getByText("Illustrative example")).not.toBeVisible();
    await userEvent.click(lesson);
    expect(screen.getByRole("heading", { name: "Illustrative example" })).toBeVisible();
    expect(screen.getByRole("link", { name: /application map/i })).toHaveAttribute("href", "/map");
    expect(summary.closest("details")).not.toHaveAttribute("open");
    await userEvent.click(summary);
    expect(summary.closest("details")).toHaveAttribute("open");
    expect(screen.getByText("server/modellab/model/gpt.py")).toBeVisible();
    expect(screen.getByText(/line 142/)).toBeInTheDocument();
    expect(fetch).toHaveBeenCalledWith("/api/source/block", expect.anything());
  });

  it("shows no code for a topic without an excerpt", async () => {
    expect(start.lab_overview.excerpt).toBeUndefined();
    const fetch = fakeFetch({});
    renderWithApp(<ExplainPanel topic="lab_overview" />);
    expect(await screen.findByRole("heading", { name: start.lab_overview.title })).toBeInTheDocument();
    expect(screen.getByText("The screens follow the path text takes on its way to becoming a model, in order:")).toBeVisible();
    expect(screen.getByRole("list")).not.toBeVisible();
    await userEvent.click(screen.getByText("Read the full explanation"));
    expect(screen.getByRole("list").children).toHaveLength(6);
    expect(screen.queryByText(/Where this happens in the code/)).not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("keeps a plain opening sentence visible even when the text is one paragraph", async () => {
    renderWithApp(<ExplainPanel topic="network_access" />);
    expect(await screen.findByText("Your browser sends your choices to the computer running Model lab.")).toBeVisible();
    const rest = screen.getByText(/^That computer reads the shared folders/);
    expect(rest).not.toBeVisible();
    await userEvent.click(screen.getByText("Read the full explanation"));
    expect(rest).toBeVisible();
  });
});

describe("the teaching text", () => {
  it("connects combining dataset sources to the actual reader and explains a retained split", async () => {
    expect(allTopics).toContain("datasets_sources");
    const sources = await loadExplain("datasets_sources");
    expect(sources.excerpt).toBe("dataset_reader");
    const split = await loadExplain("datasets");
    expect(split.body).toContain("export");
  });

  it("explains the document, private writing and Parquet choices available when building a dataset", async () => {
    expect(allTopics).toEqual(expect.arrayContaining(["data_formats", "training_on_your_own_writing", "parquet"]));
    const privateWriting = await loadExplain("training_on_your_own_writing");
    expect(privateWriting.body).toMatch(/word for word/);
    expect(privateWriting.body).toContain("Surprise");
    expect(privateWriting.body).toContain("prompt");
  });

  it("gives every code topic a trigger, location, inputs, operation, output, consumer and worked example", async () => {
    const { excerptContexts } = await import("../content/explain/contexts");
    for (const topic of allTopics) {
      const entry = await loadExplain(topic);
      if (!entry.excerpt) continue;
      const context = excerptContexts[entry.excerpt];
      for (const field of ["title", "trigger", "location", "input", "operation", "output", "next", "example"] as const) {
        expect(context[field]?.trim(), `${topic}.${field}`).toBeTruthy();
      }
    }
    expect(excerptContexts.dataset_split.example).toContain("cut");
    expect(excerptContexts.dataset_split.next).toMatch(/disk|files/);
  });

  it("draws the timeline's own transformation, not a second copy of the attention diagram on the same page", async () => {
    const timeline = (await loadExplain("timeline")).context!;
    const attention = (await loadExplain("attention")).context!;
    for (const field of ["trigger", "input", "operation", "output", "next"] as const) {
      expect(timeline[field], field).not.toBe(attention[field]);
    }
    expect(timeline.input).toMatch(/saved steps/);
    expect(timeline.output).toMatch(/each saved step/);
  });

  it("has a title and a body for every topic, in the file its group names", async () => {
    expect(new Set(allTopics).size).toBe(allTopics.length);
    for (const topic of allTopics) {
      const entry = await loadExplain(topic);
      expect(entry.title, topic).not.toBe("");
      expect(entry.body, topic).not.toBe("");
    }
  });
});
