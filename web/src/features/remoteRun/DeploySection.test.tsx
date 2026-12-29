import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import type { DeployPlan, DeployRecord, ExportReport, HereResult, RemoteRunAdapters, RemoteRunDeploys, RemoteRunEvidence, RemoteRunExports } from "./api";
import deployPlan from "./fixtures/deploy-plan.json";
import evidenceFixture from "./fixtures/evidence.json";
import exportReport from "./fixtures/export-report.json";
import exportsEmpty from "./fixtures/exports-empty.json";
import fresh from "./fixtures/fresh.json";
import mistralFresh from "./fixtures/mistral-fresh.json";
import { RunElsewhere } from "./RunElsewhere";

// deploy-plan.json and evidence.json are the server's own replies for the lab's test adapter
// (server/tests/test_remote_run_deploy_routes.py compares them with what the routes return).
const adapters = fresh as unknown as RemoteRunAdapters;
const noExports = exportsEmpty as unknown as RemoteRunExports;
const report = exportReport as unknown as ExportReport;
const plan = deployPlan as unknown as DeployPlan;
const evidence = evidenceFixture as unknown as RemoteRunEvidence;
const ACCOUNT = "0123456789abcdef0123456789abcdef";
const TOKEN = "test-token-not-real-1234567890";
const noDeploys: RemoteRunDeploys = {
  deploys: [], sending: false, max_deploys: 100, stand_in: false,
  limits: { per_request_seconds: 120, per_action_seconds: 300, max_reply_bytes: 1_048_576, connect_seconds: 10, wait_seconds: 30 },
};
const withExport = { ...noExports, exports: [report] };
const PLAN = `POST /api/remote-run/exports/${report.id}/plan`;
const DEPLOY = `POST /api/remote-run/exports/${report.id}/deploy`;

function record(overrides: Partial<DeployRecord> = {}): DeployRecord {
  return {
    version: 1, id: "d".repeat(32), export_id: report.id, plan_sha256: plan.sha256, model_id: plan.model_id,
    account_sha256: "e".repeat(64), finetune_name: plan.finetune_name, finetune_id_sha256: "f".repeat(64), finetune_id_last4: "beef",
    state: "deployed", created_at: "2026-12-27T10:00:00Z", finished_at: "2026-12-27T10:00:02Z", deleted_at: null,
    created_on_account: true, failure: null, total_bytes: plan.total_bytes, live: false, stand_in: false,
    requests: plan.requests.map(request => ({ n: request.n, purpose: request.purpose, method: request.method,
      path: request.path.replace(ACCOUNT, "<account>"), status: 200, milliseconds: 120, outcome: "done" })),
    delete_plan: { version: 1, kind: "delete", finetune_name: plan.finetune_name, account: "<account>", host: plan.host,
      requests: [], total_bytes: 0, command: "cf ai finetunes delete <FINETUNE_ID>", command_facts: [], client_headers: [],
      sha256: "a".repeat(64) },
    ...overrides,
  };
}

function mount(routes: Replies = {}) {
  const net = fakeFetch({
    "/api/remote-run/adapters": { body: adapters }, "/api/remote-run/exports": { body: noExports },
    "/api/remote-run/deploys": { body: noDeploys }, "/api/remote-run/evidence": { body: evidence },
    "/api/remote-run/mistral": { body: mistralFresh },
    [`/api/remote-run/exports/${report.id}`]: { body: { ...report, intact: true, changed: [], extra: [] } },
    ...routes,
  });
  renderWithApp(<Routes><Route path="/train/run-elsewhere" element={<RunElsewhere />} /></Routes>, { path: "/train/run-elsewhere" });
  return net;
}

async function part() {
  return (await screen.findByRole("heading", { name: "Deploy and compare (connects out)" })).closest("section")!;
}

const bodyOf = (net: ReturnType<typeof mount>, key: string) => {
  const [method, path] = key.split(" ");
  const call = net.mock.calls.find(([url, init]) => String(url).endsWith(path!) && (init as RequestInit | undefined)?.method === method)!;
  return JSON.parse(String((call[1] as RequestInit).body)) as Record<string, unknown>;
};

it("with no account and no export, shows the test adapter's plan as the recorded-evidence slot, and offers nothing to send", async () => {
  mount();
  const section = await part();
  expect(within(section).getByText(/Nothing here says an adapter will work on Workers AI/)).toBeVisible();
  // Deploy only asks; Send to Cloudflare sends (state review, 28 December 2026).
  expect(section).toHaveTextContent("Nothing is sent until you press Deploy and then Send to Cloudflare; before that the lab shows the deploy plan: every request it would send.");
  expect(await within(section).findByText(evidence.recorded_why)).toBeVisible();
  expect(within(section).getByRole("heading", { name: "Example plan from the lab's test adapter, not a real model" })).toBeVisible();
  const list = within(section).getByRole("list", { name: "The example plan's requests" });
  expect(within(list).getAllByRole("listitem").filter(item => item.parentElement === list)).toHaveLength(3);
  for (const request of evidence.example.plan.requests) expect(list).toHaveTextContent(`${request.method} ${request.address}`);
  expect(section).toHaveTextContent("9,240 bytes of bodies in all");
  expect(section).toHaveTextContent("Not verified");
  expect(await within(section).findByText("No export to deploy")).toBeVisible();
  expect(within(section).getByRole("button", { name: "Show what will be sent" })).toBeDisabled();
  expect(within(section).queryByRole("button", { name: "Deploy" })).not.toBeInTheDocument();
  expectEveryControlExplained();
  for (const name of ["account ID", "API token", "deploy plan", "fine-tune"]) {
    expect((await within(section).findAllByRole("link", { name }))[0]).toHaveAttribute("href", expect.stringContaining("glossary"));
  }
  await expectGlossaryAtFirstUseSoon();
});

it("shows loading and error states for the evidence and the deploy records", async () => {
  const user = userEvent.setup();
  const net = mount({
    "/api/remote-run/exports": { body: withExport },
    "/api/remote-run/evidence": () => new Promise(() => undefined),
    "/api/remote-run/deploys": { status: 500, body: { error: { code: "x", message: "The deploy records could not be read.", hint: null } } },
  });
  const section = await part();
  expect(within(section).getByText("Reading the recorded evidence…")).toBeInTheDocument();
  expect(await within(section).findByText("The deploy records could not be read.")).toBeVisible();
  const calls = net.mock.calls.length;
  await user.click(within(section).getAllByRole("button", { name: "Try again" })[0]!);
  await waitFor(() => expect(net.mock.calls.length).toBeGreaterThan(calls));
});

it("offers Deploy only once the plan is shown and a token typed, asks first, then sends the token once and keeps it nowhere", async () => {
  const user = userEvent.setup();
  const net = mount({
    "/api/remote-run/exports": { body: withExport },
    [PLAN]: { body: plan },
    [DEPLOY]: { body: record({ state: "sending", live: true }) },
    [`/api/remote-run/deploys/${"d".repeat(32)}`]: { body: record() },
  });
  const section = await part();
  expect(await within(section).findByText("No deploys yet")).toBeVisible();
  const show = within(section).getByRole("button", { name: "Show what will be sent" });
  const deploy = within(section).getByRole("button", { name: "Deploy" });
  expect(show).toBeDisabled();
  expect(deploy).toBeDisabled();
  await user.type(within(section).getByLabelText("Account ID"), ACCOUNT);
  const token = within(section).getByLabelText("API token") as HTMLInputElement;
  expect(token).toHaveAttribute("type", "password");
  await user.type(token, TOKEN);
  expect(deploy).toBeDisabled();
  await user.click(show);
  expect(bodyOf(net, PLAN)).toEqual({ account_id: ACCOUNT });
  const list = await within(section).findByRole("list", { name: "What Deploy will send" });
  expect(list).toHaveTextContent(`POST ${plan.requests[0]!.address}`);
  expect(list).toHaveTextContent("Bearer <your API token>");
  expect(list).not.toHaveTextContent(TOKEN);
  expect(section).toHaveTextContent(`3 requests, all to api.cloudflare.com, ${(9240).toLocaleString("en-GB")} bytes of bodies in all`);
  expect(deploy).toBeEnabled();
  expectEveryControlExplained();
  await user.click(deploy);
  const question = await within(section).findByRole("heading", { name: "Send this plan to Cloudflare?" });
  expect(question).toHaveFocus();
  expect(question.closest("section, div")!.parentElement).toHaveTextContent(`creating a fine-tune named ${plan.finetune_name}`);
  await user.keyboard("{Escape}");
  expect(within(section).queryByRole("heading", { name: "Send this plan to Cloudflare?" })).not.toBeInTheDocument();
  expect(net.mock.calls.some(([url]) => String(url).endsWith("/deploy"))).toBe(false);
  await user.click(deploy);
  await user.click(await within(section).findByRole("button", { name: "Send to Cloudflare" }));
  await waitFor(() => expect(bodyOf(net, DEPLOY)).toEqual({ plan_sha256: plan.sha256, api_token: TOKEN }));
  // The field is emptied as the token is sent; it is in no storage and no address.
  expect(token.value).toBe("");
  for (const storage of [localStorage, sessionStorage]) {
    for (let i = 0; i < storage.length; i += 1) expect(storage.getItem(storage.key(i)!)).not.toContain(TOKEN);
  }
  expect(window.location.href).not.toContain(TOKEN);
  expect(net.mock.calls.filter(([, init]) => String((init as RequestInit | undefined)?.body ?? "").includes(TOKEN))).toHaveLength(1);
  for (const [url] of net.mock.calls) expect(String(url)).toMatch(/^(\/|http:\/\/localhost)/);
});

it("runs here on the tiny model and shows each row with what it is", async () => {
  const user = userEvent.setup();
  const here: HereResult = {
    side: "here", model: "A tiny model with Mistral's layout and random weights", export_id: report.id,
    adapter: { layers: 2, width: 64, value_outputs: 32, scale: 2, rank: 8 }, prompt_sha256: "1".repeat(64), prompt_tokens: 55,
    tokens: "UTF-8 bytes", settings: { max_tokens: 32, decoding: "greedy" }, load_milliseconds: 4.5,
    runs: [1, 2, 3].map(n => ({ n, milliseconds: 10 + n, first_token_milliseconds: 1 + n, text: "xyz", reply_tokens: 32 })),
    median_milliseconds: 12, sent_anywhere: false, base_model: "@cf/mistral/mistral-7b-instruct-v0.2-lora",
  };
  const net = mount({ "/api/remote-run/exports": { body: withExport }, "POST /api/remote-run/compare": { body: here } });
  const section = await part();
  expect(await within(section).findByLabelText("Prompt")).toHaveValue("[INST] My order arrived damaged. What do I do? [/INST]");
  expect(within(section).getByRole("button", { name: "Run on Workers AI" })).toBeDisabled();
  expect(section).toHaveTextContent("Run on Workers AI needs this export deployed first.");
  await user.click(within(section).getByRole("button", { name: "Run here" }));
  expect(bodyOf(net, "POST /api/remote-run/compare")).toEqual({ export_id: report.id, prompt: "[INST] My order arrived damaged. What do I do? [/INST]", side: "here" });
  const table = await within(section).findByRole("table", { name: "Here and there, side by side" });
  expect(within(table).getByRole("rowheader", { name: "Total time, median of 3" }).closest("tr")).toHaveTextContent("12 msnot run");
  expect(within(table).getByRole("rowheader", { name: "Price" }).closest("tr")).toHaveTextContent("No published rate for this model");
  expect(within(table).getByRole("rowheader", { name: "Time to first token, median" }).closest("tr")).toHaveTextContent("3.00 ms");
});

it("deletes a deployed fine-tune only with the account ID and a token, after asking", async () => {
  const user = userEvent.setup();
  const id = "d".repeat(32);
  // The record is first seen sending (and polled until it ends), then deployed, then deleted.
  let listed = record({ state: "sending", live: true });
  const net = mount({
    "/api/remote-run/exports": { body: withExport },
    "/api/remote-run/deploys": () => ({ body: { ...noDeploys, deploys: [listed] } }),
    [`/api/remote-run/deploys/${id}`]: () => { listed = record(); return { body: listed }; },
    [`POST /api/remote-run/deploys/${id}/delete`]: () => {
      listed = record({ state: "deleted" });
      return { body: { record: listed, requests: [], outcome: "deleted" } };
    },
  });
  const section = await part();
  const card = (await within(section).findByRole("heading", { name: `${plan.finetune_name}: Deployed: Cloudflare accepted all three requests` })).closest("li")!;
  expect(net.mock.calls.some(([url]) => String(url).endsWith(`/deploys/${id}`))).toBe(true);
  expect(card).toHaveTextContent(`A fine-tune named ${plan.finetune_name} is on your account.`);
  await user.click(within(card).getByText("Delete it from your account"));
  const remove = within(card).getByRole("button", { name: "Delete on Workers AI" });
  expect(remove).toBeDisabled();
  expect(card).toHaveTextContent("cf ai finetunes delete <FINETUNE_ID>");
  await user.type(within(section).getByLabelText("Account ID"), ACCOUNT);
  await user.type(within(section).getByLabelText("API token"), TOKEN);
  await user.click(remove);
  await user.click(await within(card).findByRole("button", { name: "Delete it on Cloudflare" }));
  expect(await within(section).findByRole("heading", { name: `${plan.finetune_name}: Deleted on Workers AI` })).toBeVisible();
  expect(section).toHaveTextContent("The fine-tune was deleted from your account.");
  expect(bodyOf(net, `POST /api/remote-run/deploys/${id}/delete`)).toEqual({ account_id: ACCOUNT, api_token: TOKEN });
  expect((within(section).getByLabelText("API token") as HTMLInputElement).value).toBe("");
});

it("shows a failed deploy's failure and what may be on the account", async () => {
  mount({
    "/api/remote-run/exports": { body: withExport },
    "/api/remote-run/deploys": { body: { ...noDeploys, deploys: [record({ state: "failed", created_on_account: "unknown", finetune_id_last4: null,
      failure: { kind: "wait_limit", message: "Cloudflare did not answer within 30 seconds.", request: 1, status: null, may_have_arrived: true } })] } },
  });
  const section = await part();
  const card = (await within(section).findByRole("heading", { name: `${plan.finetune_name}: Failed` })).closest("li")!;
  expect(card).toHaveTextContent("may be on your account: the lab cannot tell");
  expect(within(card).getByRole("alert")).toHaveTextContent("Cloudflare did not answer within 30 seconds.Request 1. What was sent may have reached Cloudflare. Nothing was retried.");
});

it("lists every header the client adds, and says plainly when a stand-in answers for Cloudflare (review, 27 December 2026)", async () => {
  mount({ "/api/remote-run/deploys": { body: { ...noDeploys, stand_in: true, deploys: [record({ stand_in: true })] } },
    "/api/remote-run/exports": { body: withExport } });
  const section = await part();
  expect(await within(section).findByRole("note")).toHaveTextContent(/no deploy, reply or deletion here is real/);
  expect(await within(section).findByRole("heading", { name: /Deployed: Cloudflare accepted all three requests \(stand-in, not Cloudflare\)/ })).toBeVisible();
  expect(section).toHaveTextContent("User-Agent: modellab");
  expect(section).toHaveTextContent("Accept-Encoding: identity");
});

it("after Run on Workers AI, focus moves to what came back and stays there when the result lands (lab-rok)", async () => {
  const user = userEvent.setup();
  const runPlan = { version: 1, kind: "run", model_id: plan.model_id, finetune_name: plan.finetune_name, account: "<account>",
    prompt_sha256: "b".repeat(64), host: plan.host, requests: [], total_bytes: 0, rate_limit: { facts: [] }, client_headers: [], sha256: "c".repeat(64) };
  const there = { side: "there", plan: runPlan, sent_bytes: 10,
    runs: [1, 2, 3].map(n => ({ n, status: 200, milliseconds: 300 + n, text: "Sorry to hear that.", usage: { prompt_tokens: 20, completion_tokens: 5 } })) };
  mount({ "/api/remote-run/exports": { body: withExport }, "/api/remote-run/deploys": { body: { ...noDeploys, deploys: [record()] } },
    "POST /api/remote-run/compare/plan": { body: runPlan }, "POST /api/remote-run/compare": { body: there } });
  const section = await part();
  await user.type(await within(section).findByLabelText("Account ID"), ACCOUNT);
  await user.type(within(section).getByLabelText("API token"), TOKEN);
  const run = within(section).getByRole("button", { name: "Run on Workers AI" });
  await waitFor(() => expect(run).toBeEnabled());
  await user.click(run);
  const outcome = within(section).getByRole("group", { name: "What came back from Run here and Run on Workers AI" });
  const table = await within(outcome).findByRole("table", { name: "Here and there, side by side" });
  expect(within(table).getByRole("rowheader", { name: "Each run" }).closest("tr")).toHaveTextContent("301 ms");
  expect(outcome).toHaveFocus();
});

it("says where Run here is offered that a real Mistral adapter cannot be run on it, and what it runs instead (lab-rok)", async () => {
  mount({ "/api/remote-run/exports": { body: withExport } });
  const section = await part();
  expect(await within(section).findByText(/^Run here does not load Mistral 7B, even when its files are downloaded/)).toHaveTextContent(
    "Run here does not load Mistral 7B, even when its files are downloaded: it runs the adapter on a tiny model with Mistral’s layout and "
    + "random weights, sized from the adapter, and refuses an adapter for a model more than 512 wide or deeper than 8 layers. So an adapter "
    + "trained for the real Mistral 7B cannot be compared here; a comparison shows the steps and what each side reports, not how well the adapter works.");
});

it("says the two sides of a comparison are different models", async () => {
  const user = userEvent.setup();
  const here: HereResult = {
    side: "here", model: "A tiny model", export_id: report.id, adapter: { layers: 2, width: 64, value_outputs: 32, scale: 2, rank: 8 },
    prompt_sha256: "a".repeat(64), prompt_tokens: 5, tokens: "bytes", settings: { max_tokens: 32, decoding: "greedy" },
    load_milliseconds: 1, runs: [{ n: 1, milliseconds: 2, first_token_milliseconds: 1, text: "x", reply_tokens: 32 }],
    median_milliseconds: 2, sent_anywhere: false, base_model: "tiny",
  };
  mount({ "/api/remote-run/exports": { body: withExport }, "POST /api/remote-run/compare": { body: here } });
  const section = await part();
  await user.click(await within(section).findByRole("button", { name: "Run here" }));
  expect(await within(section).findByText(/The two sides are different models/)).toBeVisible();
  // The reason is what Run here does, since Mistral's files may be downloaded (state review, 28 December 2026).
  expect(section).toHaveTextContent("because Run here does not load Mistral 7B, even when its files are downloaded;");
  expect(section).not.toHaveTextContent("weights are not on this computer");
});

it("in the browser tests' lab, the comparison names the stand-in, not Cloudflare, as the other side (state review, 28 December 2026)", async () => {
  const user = userEvent.setup();
  const here: HereResult = {
    side: "here", model: "A tiny model.", export_id: report.id, adapter: { layers: 2, width: 64, value_outputs: 32, scale: 2, rank: 8 },
    prompt_sha256: "a".repeat(64), prompt_tokens: 5, tokens: "bytes", settings: { max_tokens: 32, decoding: "greedy: the likeliest next byte" },
    load_milliseconds: 1, runs: [{ n: 1, milliseconds: 2, first_token_milliseconds: 1, text: "x", reply_tokens: 32 }],
    median_milliseconds: 2, sent_anywhere: false, base_model: "tiny",
  };
  mount({ "/api/remote-run/exports": { body: withExport }, "POST /api/remote-run/compare": { body: here },
    "/api/remote-run/deploys": { body: { ...noDeploys, stand_in: true } } });
  const section = await part();
  await user.click(await within(section).findByRole("button", { name: "Run here" }));
  const table = await within(section).findByRole("table", { name: "Here and there, side by side" });
  expect(within(table).getByRole("columnheader", { name: "There (the lab's stand-in for Workers AI, not Cloudflare)" })).toBeVisible();
  expect(within(table).getByRole("rowheader", { name: "Prompt tokens" }).closest("tr")).toHaveTextContent("there as the stand-in reports it");
  // A sentence starts with a capital.
  expect(section).toHaveTextContent("Here: A tiny model. Greedy: the likeliest next byte.");
});

// State review, 28 December 2026: each answer to a question lands focus on something drawn, never
// on the page's body, and a refusal is announced once.
it("after Send to Cloudflare, focus lands on the deploy records; a refused send is said once, with focus on it", async () => {
  const user = userEvent.setup();
  let refuse = true;
  mount({
    "/api/remote-run/exports": { body: withExport },
    [PLAN]: { body: plan },
    [DEPLOY]: () => refuse
      ? { status: 409, body: { error: { code: "remote_run_sending", message: "The lab is already sending something to Cloudflare.", hint: "Wait for it to end." } } }
      : { body: record() },
  });
  const section = await part();
  await user.type(await within(section).findByLabelText("Account ID"), ACCOUNT);
  const send = async () => {
    await user.type(within(section).getByLabelText("API token"), TOKEN);
    await user.click(within(section).getByRole("button", { name: "Show what will be sent" }));
    await within(section).findByRole("list", { name: "What Deploy will send" });
    await user.click(within(section).getByRole("button", { name: "Deploy" }));
    await user.click(await within(section).findByRole("button", { name: "Send to Cloudflare" }));
  };
  await send();
  const refused = await within(section).findByText("The lab is already sending something to Cloudflare.");
  expect(within(section).getAllByRole("alert")).toHaveLength(1);
  await waitFor(() => expect(document.activeElement).not.toBe(document.body));
  expect((document.activeElement as HTMLElement).contains(refused)).toBe(true);
  refuse = false;
  await send();
  await waitFor(() => expect(within(section).getByRole("heading", { name: "Deploys" })).toHaveFocus());
});

it("after deleting on Cloudflare focus lands on the record's heading, and after forgetting it on the deploy records", async () => {
  const user = userEvent.setup();
  const id = "d".repeat(32);
  let listed: DeployRecord[] = [record()];
  mount({
    "/api/remote-run/exports": { body: withExport },
    "/api/remote-run/deploys": () => ({ body: { ...noDeploys, deploys: listed } }),
    [`POST /api/remote-run/deploys/${id}/delete`]: () => {
      listed = [record({ state: "deleted" })];
      return { body: { record: listed[0], requests: [], outcome: "deleted" } };
    },
    [`POST /api/remote-run/deploys/${id}/forget`]: () => {
      listed = [];
      return { body: { forgotten: id, finetune_name: plan.finetune_name, still_on_account: false } };
    },
  });
  const section = await part();
  const card = (await within(section).findByRole("heading", { name: /Deployed: Cloudflare accepted/ })).closest("li")!;
  await user.click(within(card).getByText("Delete it from your account"));
  await user.type(within(section).getByLabelText("Account ID"), ACCOUNT);
  await user.type(within(section).getByLabelText("API token"), TOKEN);
  await user.click(within(card).getByRole("button", { name: "Delete on Workers AI" }));
  await user.click(await within(card).findByRole("button", { name: "Delete it on Cloudflare" }));
  const heading = await within(section).findByRole("heading", { name: `${plan.finetune_name}: Deleted on Workers AI` });
  await waitFor(() => expect(heading).toHaveFocus());
  await user.click(within(card).getByRole("button", { name: "Forget this record" }));
  await user.click(await within(card).findByRole("button", { name: "Forget it" }));
  expect(await within(section).findByText("No deploys yet")).toBeVisible();
  await waitFor(() => expect(within(section).getByRole("heading", { name: "Deploys" })).toHaveFocus());
});
