import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { fakeFetch, type Routes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { NewDatasetForm } from "./NewDatasetForm";

const processorsPath = "/api/datasets/processors";
const capabilities = {
  default: "python", python: { available: true },
  spark: { available: true, reason: null, source_types: ["sample", "text", "upload"],
    limits: { documents: 1000, document_utf8_bytes: 4194304, total_utf8_bytes: 16777216 } },
};
const created = { id: "sample-example", name: "Field notes", status: "building" };

function setup(processors: Routes[string], create: Routes[string] = { body: created }, { openAdvanced = true } = {}) {
  const onCreated = vi.fn();
  const fetch = fakeFetch({
    "/api/system": { body: { network: false } },
    "/api/datasets/default-source": { body: { path: "", exists: false } },
    "/api/storage/locations": { body: { locations: [] } },
    [processorsPath]: processors, "POST /api/datasets": create,
  });
  renderWithApp(<NewDatasetForm onCreated={onCreated} onCancel={() => {}} />);
  // The processor choice sits in the form's closed Advanced section.
  if (openAdvanced) fireEvent.click(screen.getByText(/^Advanced: split processor/));
  return { fetch, onCreated, user: userEvent.setup() };
}

const python = () => screen.getByRole("radio", { name: "Python (default)" });
const spark = () => screen.getByRole("radio", { name: "Apache Spark (local)" });
const make = () => screen.getByRole("button", { name: "Make dataset" });

async function addSample(user: ReturnType<typeof userEvent.setup>) {
  await user.selectOptions(screen.getByLabelText("Source type"), "sample");
  await user.click(screen.getByRole("button", { name: "Add source" }));
  await user.type(screen.getByRole("textbox", { name: "Name" }), "Field notes");
}

it.each([
  { answer: () => new Promise<never>(() => {}), message: "Checking for local Spark…" },
  { answer: { status: 503 }, message: "Could not check for local Spark." },
])("can make the ordinary Python dataset while Spark's installation check says $message", async ({ answer, message }) => {
  const { fetch, onCreated, user } = setup(answer);
  expect(await screen.findByText(message)).toBeVisible();
  expect(python()).toBeChecked();
  expect(spark()).toBeDisabled();
  expect(fetch.mock.calls.filter(([url]) => url === processorsPath)).toHaveLength(1);
  expect(fetch.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  await addSample(user);
  await user.click(make());
  await waitFor(() => expect(onCreated).toHaveBeenCalledWith(created));
  const post = fetch.mock.calls.find(([url, init]) => url === "/api/datasets" && init?.method === "POST");
  expect(JSON.parse(String(post?.[1]?.body))).toEqual({ name: "Field notes", sources: [{ type: "sample" }] });
});

it("keeps Python available, explains missing Java or Spark, and checks again only on request", async () => {
  const missing = { ...capabilities, spark: { ...capabilities.spark, available: false, reason: "not_configured" } };
  let checks = 0;
  let finishFailure!: (response: { status: number }) => void;
  let finishSuccess!: (response: { body: typeof capabilities }) => void;
  const { fetch, user } = setup(() => {
    checks++;
    if (checks === 1) return { body: missing };
    if (checks === 2) return new Promise(resolve => { finishFailure = resolve; });
    return new Promise(resolve => { finishSuccess = resolve; });
  });
  expect(await screen.findByText(/Spark is unavailable.*Java 21/)).toBeVisible();
  // With Python chosen, the optional engine's problem is plain help, not a warning.
  expect(screen.getByText(/Spark is unavailable.*Java 21/)).toHaveClass("field__help");
  expect(screen.getByText(/Spark is unavailable.*Java 21/)).not.toHaveClass("note");
  expect(screen.getByRole("link", { name: "Spark setup and terminal guide" })).toHaveAttribute("href", "/guides/spark-processing");
  expect(spark()).toBeDisabled();
  await addSample(user);
  expect(make()).toBeEnabled();
  expect(fetch.mock.calls.filter(([url]) => url === processorsPath)).toHaveLength(1);
  const recheck = screen.getByRole("button", { name: "Check Spark setup again" });
  recheck.focus();
  await user.keyboard("{Enter}");
  expect(recheck).toHaveFocus();
  expect(recheck).toHaveAttribute("aria-disabled", "true");
  expect(make()).toBeEnabled();
  await user.keyboard("{Enter}");
  expect(checks).toBe(2);
  await act(async () => { finishFailure({ status: 503 }); });
  expect(await screen.findByText("Could not check for local Spark.")).toBeVisible();
  expect(recheck).toHaveFocus();
  expect(recheck).not.toHaveAttribute("aria-disabled", "true");
  await user.keyboard(" ");
  expect(recheck).toHaveFocus();
  await act(async () => { finishSuccess({ body: capabilities }); });
  await waitFor(() => expect(spark()).toBeEnabled());
  expect(recheck).toHaveFocus();
  expect(fetch.mock.calls.filter(([url]) => url === processorsPath)).toHaveLength(3);
  expect(fetch.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
});

it("sends Spark explicitly and preserves source order, cleaning and privacy after an admission error", async () => {
  let refused = true;
  const { fetch, user, onCreated } = setup({ body: capabilities }, () => refused
    ? { status: 503, body: { error: { code: "spark_unavailable", message: "Could not start local Spark." } } }
    : { body: { ...created, processor: "spark", processor_receipt: null } });
  await addSample(user);
  await user.selectOptions(screen.getByLabelText("Source type"), "text");
  await user.type(screen.getByRole("textbox", { name: "Title" }), "Diary");
  await user.type(screen.getByRole("textbox", { name: "Text" }), "A line of notebook text.");
  await user.click(screen.getByRole("button", { name: "Add source" }));
  await user.click(screen.getByText("Cleaning steps", { selector: "summary" }));
  await user.click(screen.getByRole("checkbox", { name: "Remove control characters" }));
  await user.click(screen.getByRole("checkbox", { name: "Mark this dataset private" }));
  await user.click(spark());
  expect(spark()).toBeChecked();
  expect(screen.getByText(/1,000 retained documents/)).toHaveTextContent(/4 MiB.*16 MiB/);
  await user.click(make());
  expect(await screen.findByText("Could not start local Spark.")).toBeVisible();
  expect(spark()).toBeChecked();
  refused = false;
  await user.click(make());
  await waitFor(() => expect(onCreated).toHaveBeenCalledWith({ ...created, processor: "spark", processor_receipt: null }));
  const requests = fetch.mock.calls.filter(([url, init]) => url === "/api/datasets" && init?.method === "POST");
  expect(requests.map(([, init]) => JSON.parse(String(init?.body)))).toEqual(Array(2).fill({
    name: "Field notes", processor: "spark", private: true, cleaning: [{ name: "control_characters" }],
    sources: [{ type: "sample" }, { type: "text", title: "Diary", text: "A line of notebook text." }],
  }));
});

it("keeps the processor choice in a closed Advanced section that names the current choice", async () => {
  const { user } = setup({ body: capabilities }, undefined, { openAdvanced: false });
  const summary = screen.getByText("Advanced: split processor, Python");
  const section = summary.closest("details");
  expect(section).not.toBeNull();
  expect(section).not.toHaveAttribute("open");
  expect(section).toContainElement(python());
  expect(python()).not.toBeVisible();
  await user.click(summary);
  expect(section).toHaveAttribute("open");
  expect(python()).toBeVisible();
  await waitFor(() => expect(spark()).toBeEnabled());
  await user.click(spark());
  expect(screen.getByText("Advanced: split processor, Apache Spark")).toBeVisible();
});
