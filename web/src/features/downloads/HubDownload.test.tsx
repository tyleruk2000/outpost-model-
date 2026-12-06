import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { fakeFetch, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { HubDownload, type HubPlan } from "./HubDownload";

const sha = "a".repeat(64);
const plan: HubPlan = {
  dataset_id: "lab/stories", renamed_from: null, config: "default", split: "train", url: "https://huggingface.co/datasets/lab/stories",
  revision: "c0ffee00".repeat(5), licence: "mit", licence_note: null, partial: false,
  files: [{ url: "https://huggingface.co/x/0000.parquet", file_name: "a.parquet", bytes: 4_000, sha256: sha },
    { url: "https://huggingface.co/x/0001.parquet", file_name: "b.parquet", bytes: 2_500, sha256: sha }],
  total_bytes: 6_500, cap_bytes: 20e9, fits: true, room: null,
};
const posts = (fetch: ReturnType<typeof fakeFetch>) => fetch.mock.calls.filter(([, init]) => init?.method === "POST")
  .map(([url, init]) => [url, JSON.parse(String(init?.body))]);

async function planned(routes: Routes) {
  const fetch = fakeFetch(routes);
  renderWithApp(<HubDownload />);
  const user = userEvent.setup();
  const plan = screen.getByRole("button", { name: "Plan the download" });
  expect(plan).toBeDisabled();
  await user.type(screen.getByRole("textbox", { name: "Hub dataset" }), "lab/stories");
  expect(posts(fetch)).toEqual([]);
  await user.keyboard("{Enter}");
  return { fetch, user };
}

describe("Download a Hugging Face dataset (lab-52o)", () => {
  it("shows the licence, files and total before anything is downloaded, then starts with the total confirmed", async () => {
    const { fetch, user } = await planned({
      "POST /api/downloads/hub/plan": { body: plan },
      "POST /api/downloads/hub/start": { body: { downloads: [{ id: "a" }, { id: "b" }] } },
    });
    const heading = await screen.findByRole("heading", { name: "lab/stories · default · train" });
    expect(heading).toHaveFocus();
    const facts = heading.parentElement!;
    expect(within(facts).getByText(/^mit/)).toBeVisible();
    expect(facts).toHaveTextContent("2 Parquet files, 6.5 kB (6,500 bytes) in all");
    expect(facts).toHaveTextContent("Every file has a SHA-256 published by the Hub");
    expect(posts(fetch)).toEqual([["/api/downloads/hub/plan", { dataset_id: "lab/stories", config: "default", split: "train" }]]);
    expectEveryControlExplained();
    await user.click(screen.getByRole("button", { name: "Start downloads" }));
    expect(await screen.findByText(/2 downloads queued/)).toHaveFocus();
    expect(posts(fetch)[1]).toEqual(["/api/downloads/hub/start",
      { dataset_id: "lab/stories", config: "default", split: "train", confirm_total_bytes: 6_500 }]);
  });

  it("shows the Hub's refusal and offers no start", async () => {
    await planned({ "POST /api/downloads/hub/plan": { status: 409, body: { error: { code: "hub_gated",
      message: "lab/stories cannot be fetched. Access needs approval.", hint: "See the page." } } } });
    expect(await screen.findByText("lab/stories cannot be fetched. Access needs approval.")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Start downloads" })).toBeNull();
  });

  it("says it is asking the Hub while the plan is on its way", async () => {
    await planned({ "POST /api/downloads/hub/plan": () => new Promise(() => undefined) });
    expect(await screen.findByText("Asking the Hub for the split's files…")).toBeVisible();
  });

  it("keeps Start off when the files would not fit, and says why", async () => {
    await planned({ "POST /api/downloads/hub/plan": { body: { ...plan, fits: false, room: "Not enough free space: 1 GB is needed." } } });
    expect(await screen.findByText("Not enough free space: 1 GB is needed.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Start downloads" })).toBeDisabled();
  });
});
