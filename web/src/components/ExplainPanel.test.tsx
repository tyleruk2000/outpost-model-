import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { explain } from "../content/explain";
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
  it("shows the topic's title and body", () => {
    fakeFetch({ "/api/source/block": { body: excerpt } });
    renderWithApp(<ExplainPanel topic="the_model" />);
    expect(screen.getByRole("heading", { name: explain.the_model.title })).toBeInTheDocument();
    expect(screen.getByText(/What you are looking at/)).toBeInTheDocument();
  });

  it("requests the topic's excerpt and shows its file and line", async () => {
    expect(explain.the_model.excerpt).toBe("block");
    const fetch = fakeFetch({ "/api/source/block": { body: excerpt } });
    renderWithApp(<ExplainPanel topic="the_model" />);
    expect(await screen.findByText("server/modellab/model/gpt.py")).toBeInTheDocument();
    expect(screen.getByText(/line 142/)).toBeInTheDocument();
    expect(fetch).toHaveBeenCalledWith("/api/source/block", expect.anything());
  });

  it("shows no code for a topic without an excerpt", () => {
    expect(explain.lab_overview.excerpt).toBeUndefined();
    const fetch = fakeFetch({});
    renderWithApp(<ExplainPanel topic="lab_overview" />);
    expect(screen.queryByText(/Where this happens in the code/)).not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalled();
  });
});
