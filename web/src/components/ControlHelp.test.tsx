import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { datasetsControls } from "../content/controls/datasets";
import { trainControls as controls } from "../content/controls/train";
import { fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { ControlHelp, Explained } from "./ControlHelp";

it("links a control to its short line and opens the full explanation by keyboard, without fetching", async () => {
  const fetch = fakeFetch({});
  const user = userEvent.setup();
  const entry = controls["train.gpt.learning_rate"];
  renderWithApp(<Explained id="train.gpt.learning_rate">
    {control => <label className="field">Learning rate<input {...control} defaultValue="0.003" /></label>}
  </Explained>);

  const input = screen.getByRole("textbox", { name: "Learning rate" });
  expect(input).toHaveAttribute("data-explain", "train.gpt.learning_rate");
  expect(input).toHaveAccessibleDescription(entry.short);
  // The help button is outside the label, so the control's name stays its own.
  const help = screen.getByRole("button", { name: "Help with Learning rate" });
  expect(input.closest("label")).not.toContainElement(help);
  expect(screen.queryByRole("region", { name: "About Learning rate" })).not.toBeInTheDocument();

  await user.tab();
  expect(input).toHaveFocus();
  await user.tab();
  expect(help).toHaveFocus();
  await user.keyboard("{Enter}");
  const panel = within(screen.getByRole("region", { name: "About Learning rate" }));
  for (const name of ["Higher", "Lower", "Default", "Allowed values", "Real-world name", "Measured", "In the code"]) {
    expect(panel.getByText(name, { exact: true })).toBeVisible();
  }
  expect(panel.getByText(entry.up)).toBeVisible();
  expect(panel.getByText(entry.defaultWhy, { exact: false })).toBeVisible();
  expect(panel.getByText(entry.measured.recorded)).toBeVisible();
  expect(await panel.findByRole("link", { name: "Learning rate" })).toHaveAttribute("href", "/guides/glossary#learning-rate-learning_rate");
  await user.keyboard("{Escape}");
  expect(help).toHaveFocus();
  expect(input).toHaveValue("0.003");
  expect(fetch).not.toHaveBeenCalled();
});

it("says what a button does, whether it can be undone and whether it connects out", async () => {
  const user = userEvent.setup();
  const entry = controls["train.screen.start"];
  renderWithApp(<Explained action="train.screen.start">{control => <button type="button" {...control}>Start training</button>}</Explained>);
  const button = screen.getByRole("button", { name: "Start training" });
  expect(button).toHaveAttribute("data-action", "train.screen.start");
  expect(button).toHaveAccessibleDescription(entry.does);
  await user.click(screen.getByRole("button", { name: "Help with Start training" }));
  const panel = within(screen.getByRole("region", { name: "About Start training" }));
  expect(panel.getByText(entry.undo)).toBeVisible();
  expect(panel.getByText("No. It stays on this computer.")).toBeVisible();
});

it("shows an entry's own answer about connecting out once, and puts Yes before a bare destination", async () => {
  // Entries that give their own answer ("Yes: …", "Only if …", "It can: …") read "Yes: Yes: …"
  // or "Yes: It can: …" when the panel added its own "Yes:" in front.
  const user = userEvent.setup();
  const cases: [string, string, string][] = [
    ["downloads.item.resume", "Resume", "Yes: the web server this download comes from."],
    ["recorder.setup.prepare", "Prepare", "It can: building the Outpost image"],
    ["storage.item.archive", "Archive", "Only if the archive folder is on a mounted network share."],
    ["access.signin.open", "Open lab", "Yes: the computer running the lab"],
  ];
  for (const [id, label, start] of cases) {
    const { unmount } = renderWithApp(<Explained action={id}>{control => <button type="button" {...control}>{label}</button>}</Explained>);
    await user.click(screen.getByRole("button", { name: "Help with " + label }));
    const panel = screen.getByRole("region", { name: "About " + label });
    const answer = within(panel).getByText("Connects out", { exact: true }).nextElementSibling;
    expect(answer?.textContent?.startsWith(start), `${id}: ${answer?.textContent}`).toBe(true);
    expect(answer?.textContent).not.toMatch(/^Yes: (Yes|It|Only)\b/);
    unmount();
  }
});

it("shows the server's measured text where the entry says the measurement is there", async () => {
  const user = userEvent.setup();
  renderWithApp(<ControlHelp id="train.gpt.block_size" describedId="context-help"
    server={{ help: "Server help.", too_low: "Measured: 1.86 against 1.89.", too_high: "Slower." }} />);
  expect(screen.getByText(controls["train.gpt.block_size"].short)).toHaveAttribute("id", "context-help");
  expect(screen.queryByText("Server help.")).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Help with Context length" }));
  expect(screen.getByText("Measured: 1.86 against 1.89.")).toBeVisible();
  // The server's text mixes measurements with expectations, so it is not called measured.
  expect(screen.getByText("The server says", { exact: true })).toBeVisible();
  expect(screen.queryByText("Measured", { exact: true })).not.toBeInTheDocument();
  expect(screen.queryByText("Slower.")).not.toBeInTheDocument();
});

it("shows the server's own text for a server field the registry does not know", async () => {
  const user = userEvent.setup();
  renderWithApp(<ControlHelp id="train.newkind.width" describedId="unknown" server={{ label: "Width", help: "Only the server knows.", too_low: "Too narrow." }} />);
  expect(screen.getByText("Only the server knows.")).toHaveAttribute("id", "unknown");
  await user.click(screen.getByRole("button", { name: "Help with Width" }));
  expect(screen.getByText("Too narrow.")).toBeVisible();
});

it("keeps a button's line short and shows the rest of what it does in the panel", async () => {
  const user = userEvent.setup();
  const entry = datasetsControls["datasets.new.make"];
  renderWithApp(<Explained action="datasets.new.make">{control => <button type="button" {...control}>Make dataset</button>}</Explained>);
  expect(screen.getByRole("button", { name: "Make dataset" })).toHaveAccessibleDescription(entry.does);
  expect(screen.queryByText(entry.technical)).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Help with Make dataset" }));
  const panel = within(screen.getByRole("region", { name: "About Make dataset" }));
  expect(panel.getByText("In detail", { exact: true })).toBeVisible();
  expect(panel.getByText(entry.technical)).toBeVisible();
});

it("links an entry's named terms in its visible line without changing the line's text", async () => {
  const id = "tiny.new.horizon";
  renderWithApp(<Explained id={id}>{control => <label>Planned updates<input {...control} defaultValue="32" /></label>}</Explained>);
  const input = screen.getByRole("textbox", { name: "Planned updates" });
  expect(await screen.findByRole("link", { name: "warm-up" })).toHaveAttribute("href", "/guides/glossary#warm-up-steps-warmup_steps-warm-up");
  expect(screen.getByRole("link", { name: "learning rate" })).toHaveAttribute("href", "/guides/glossary#learning-rate-learning_rate");
  expect(input.getAttribute("aria-describedby")).toBeTruthy();
  expect(input).toHaveAccessibleDescription(/^The run's fixed number of training updates, N\. During warm-up, update n uses a learning rate of/);
});

it("finds every linked term in its entry's visible line and in the glossary", async () => {
  const { controls: all } = await import("../content/controls");
  const { glossaryAnchor } = await import("../features/guides/guideGlossary");
  const problems = Object.entries(all).flatMap(([id, entry]) => (entry.linkTerms ?? []).flatMap(term => {
    const line = (entry.kind === "action" ? entry.does : entry.short).toLowerCase();
    return [...(line.includes(term.toLowerCase()) ? [] : [`${id}: "${term}" is not in its line`]),
      ...(glossaryAnchor(term) ? [] : [`${id}: "${term}" has no glossary entry`])];
  }));
  expect(problems).toEqual([]);
});
