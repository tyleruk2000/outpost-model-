import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, expect, it } from "vitest";
import { focusIsLost, installFocusKeeper } from "./focusKeeper";

let stop: () => void = () => {};
beforeEach(() => { stop = installFocusKeeper(document); });
afterEach(() => stop());

/** Wait for the keeper's mutation observer to have run. */
const settle = () => act(async () => { await Promise.resolve(); });

function Pending({ fieldset = false }: { fieldset?: boolean }) {
  const [busy, setBusy] = useState(false);
  const button = <button type="button" disabled={!fieldset && busy} onClick={() => setBusy(true)}>Preview</button>;
  return <>
    <section aria-label="Actions">
      <button type="button">Before</button>
      {fieldset ? <fieldset disabled={busy}>{button}</fieldset> : <div className="row">{button}</div>}
    </section>
    <button type="button" onClick={() => setBusy(false)}>Finish</button>
    <button type="button">Elsewhere</button>
  </>;
}

it("holds focus beside a pressed button while it is disabled, then gives it back", async () => {
  render(<Pending />);
  const preview = screen.getByRole("button", { name: "Preview" });
  preview.focus();
  await userEvent.keyboard("{Enter}");
  await settle();
  expect(preview).toBeDisabled();
  const holder = preview.parentElement!;
  expect(document.activeElement).toBe(holder);
  expect(holder).toHaveAttribute("tabindex", "-1");
  expect(focusIsLost()).toBe(true);
  act(() => screen.getByRole("button", { name: "Finish" }).click());
  await settle();
  expect(preview).toBeEnabled();
  expect(document.activeElement).toBe(preview);
  expect(holder).not.toHaveAttribute("tabindex");
  expect(holder).not.toHaveAttribute("data-focus-held");
  expect(focusIsLost()).toBe(false);
});

it("holds focus when a fieldset around the focused control is disabled", async () => {
  render(<Pending fieldset />);
  const preview = screen.getByRole("button", { name: "Preview" });
  preview.focus();
  await userEvent.keyboard("{Enter}");
  await settle();
  const fieldset = preview.closest("fieldset")!;
  expect(fieldset).toBeDisabled();
  expect(document.activeElement).toBe(fieldset.parentElement);
  act(() => screen.getByRole("button", { name: "Finish" }).click());
  await settle();
  expect(document.activeElement).toBe(preview);
});

it("leaves focus where the person moved it, and ends the hold", async () => {
  render(<Pending />);
  const preview = screen.getByRole("button", { name: "Preview" });
  preview.focus();
  await userEvent.keyboard("{Enter}");
  await settle();
  const holder = preview.parentElement!;
  const elsewhere = screen.getByRole("button", { name: "Elsewhere" });
  elsewhere.focus();
  expect(holder).not.toHaveAttribute("tabindex");
  act(() => screen.getByRole("button", { name: "Finish" }).click());
  await settle();
  expect(document.activeElement).toBe(elsewhere);
});

it("does not move focus when a control without focus is disabled", async () => {
  render(<Pending />);
  const preview = screen.getByRole("button", { name: "Preview" });
  const elsewhere = screen.getByRole("button", { name: "Elsewhere" });
  // Pressed by pointer elsewhere's way: focus is on Elsewhere when Preview is disabled.
  elsewhere.focus();
  act(() => preview.click());
  await settle();
  expect(preview).toBeDisabled();
  expect(document.activeElement).toBe(elsewhere);
});

it("does not pull focus back to a control the person left for the page before it was disabled", async () => {
  // Seen in Chrome in review: a click on the header's empty space puts focus on the body;
  // the control focused before it, disabled later, must not take focus back.
  render(<Pending />);
  const preview = screen.getByRole("button", { name: "Preview" });
  preview.focus();
  preview.blur();
  expect(document.activeElement).toBe(document.body);
  act(() => preview.click());
  await settle();
  expect(preview).toBeDisabled();
  expect(document.activeElement).toBe(document.body);
  expect(document.querySelector("[data-focus-held]")).toBeNull();
});

it("keeps an element's own tabindex when it holds focus", async () => {
  render(<Pending />);
  const preview = screen.getByRole("button", { name: "Preview" });
  const holder = preview.parentElement!;
  holder.setAttribute("tabindex", "-1");
  preview.focus();
  await userEvent.keyboard("{Enter}");
  await settle();
  expect(document.activeElement).toBe(holder);
  screen.getByRole("button", { name: "Elsewhere" }).focus();
  expect(holder).toHaveAttribute("tabindex", "-1");
});

it("counts the body and a disabled control as lost focus", () => {
  render(<><button type="button" disabled>Off</button><button type="button">On</button></>);
  (document.activeElement as HTMLElement | null)?.blur();
  expect(focusIsLost()).toBe(true);
  screen.getByRole("button", { name: "On" }).focus();
  expect(focusIsLost()).toBe(false);
});
