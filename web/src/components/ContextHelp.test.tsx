import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Link } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { ContextHelp } from "./ContextHelp";

it("opens inline by keyboard, keeps focus, and closes from the guide link without fetching", async () => {
  const fetch = fakeFetch({});
  const user = userEvent.setup();
  renderWithApp(<ContextHelp term="Dataset split">
    <p>How the split works.</p>
    <Link to="/guides/data-pipeline">Read the data pipeline guide</Link>
  </ContextHelp>);

  const control = screen.getByRole("button", { name: "Help with Dataset split" });
  expect(control).toHaveAttribute("aria-expanded", "false");
  expect(screen.queryByRole("region", { name: "About Dataset split" })).not.toBeInTheDocument();
  await user.tab();
  expect(control).toHaveFocus();
  await user.keyboard("{Enter}");

  const panel = screen.getByRole("region", { name: "About Dataset split" });
  expect(panel.id).toBe(control.getAttribute("aria-controls"));
  expect(control).toHaveAttribute("aria-expanded", "true");
  expect(control).toHaveFocus();

  const guide = within(panel).getByRole("link", { name: "Read the data pipeline guide" });
  await user.tab();
  expect(guide).toHaveFocus();
  expect(guide).toHaveAttribute("href", "/guides/data-pipeline");
  await user.keyboard("{Escape}");
  expect(control).toHaveFocus();
  expect(control).toHaveAttribute("aria-expanded", "false");
  expect(screen.queryByRole("region", { name: "About Dataset split" })).not.toBeInTheDocument();
  expect(fetch).not.toHaveBeenCalled();
});

it("gives repeated terms independent controls and panel IDs", async () => {
  const user = userEvent.setup();
  renderWithApp(<>
    <ContextHelp term="Dataset split"><p>First explanation</p></ContextHelp>
    <ContextHelp term="Dataset split"><p>Second explanation</p></ContextHelp>
  </>);
  const [first, second] = screen.getAllByRole("button", { name: "Help with Dataset split" });
  expect(first!.getAttribute("aria-controls")).not.toBe(second!.getAttribute("aria-controls"));
  await user.click(second!);
  expect(first).toHaveAttribute("aria-expanded", "false");
  expect(screen.getByRole("region", { name: "About Dataset split" })).toHaveTextContent("Second explanation");
  await user.click(second!);
  expect(second).toHaveAttribute("aria-expanded", "false");
});
