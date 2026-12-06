import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { expect, it, vi } from "vitest";
import { AskFirst } from "./AskFirst";

function Harness({ onGo }: { onGo: () => void }) {
  const [asking, setAsking] = useState(false);
  return <>
    <button type="button" onClick={() => setAsking(true)}>Clear</button>
    {asking && <AskFirst title="Clear the notes?" onKeep={() => setAsking(false)}
      confirm={<button type="button" onClick={() => { onGo(); setAsking(false); }}>Clear the notes</button>}>
      <p>The three notes on screen are kept nowhere else.</p>
    </AskFirst>}
  </>;
}

it("names what will be lost, takes focus on its heading and gives it back when kept", async () => {
  const user = userEvent.setup();
  const go = vi.fn();
  render(<Harness onGo={go} />);
  await user.click(screen.getByRole("button", { name: "Clear" }));
  const question = screen.getByRole("group", { name: "Clear the notes?" });
  expect(question).toHaveTextContent("kept nowhere else");
  expect(screen.getByRole("heading", { name: "Clear the notes?" })).toHaveFocus();
  await user.click(screen.getByRole("button", { name: "Keep it" }));
  expect(screen.queryByRole("group")).toBeNull();
  expect(screen.getByRole("button", { name: "Clear" })).toHaveFocus();
  expect(go).not.toHaveBeenCalled();
});

it("closes on Escape without acting, and acts only from its confirm button", async () => {
  const user = userEvent.setup();
  const go = vi.fn();
  render(<Harness onGo={go} />);
  await user.click(screen.getByRole("button", { name: "Clear" }));
  await user.keyboard("{Escape}");
  expect(screen.queryByRole("group")).toBeNull();
  expect(screen.getByRole("button", { name: "Clear" })).toHaveFocus();
  await user.click(screen.getByRole("button", { name: "Clear" }));
  await user.click(screen.getByRole("button", { name: "Clear the notes" }));
  expect(go).toHaveBeenCalledOnce();
});
