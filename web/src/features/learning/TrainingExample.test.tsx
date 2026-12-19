import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { ReadingPlayback } from "./ReadingPlayback";
import { pieceName, TrainingExample } from "./TrainingExample";

const ids = [1, 2, 1, 3];
const props = { inputs: ids.slice(0, -1), targets: ids.slice(1),
  pieces: ids.map(id => ({ id, text: ({1:"a", 2:" ", 3:"\n"})[id]!, kind:"piece" })),
  decoded: "a a\n", position: 2, select: vi.fn(), source: "Test window" };

it("marks the exact repeated occurrence and reveals the final target with its original whitespace", () => {
  render(<TrainingExample {...props} />);
  const passage = screen.getByLabelText("Decoded training window");
  expect(passage.textContent).toBe("a a\n");
  expect(passage.querySelector("mark")?.previousSibling?.textContent).toBe("a ");
  expect(screen.queryByRole("status")).toBeNull();
  expectEveryControlExplained();
  fireEvent.change(screen.getByLabelText("Your choice"), {target:{value:"1"}});
  fireEvent.click(screen.getByRole("button", {name:"Reveal the answer"}));
  expect(screen.getByRole("status")).toHaveTextContent("ID 3");
  expect(within(passage).getByLabelText("Expected next token").textContent).toBe("\n");
});

it("counts positions from 0 everywhere a person reads them, as the server and the Microscope do", () => {
  render(<TrainingExample {...props} />);
  expect(screen.getByRole("button", { name: "Position 2, token 1" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText(/^Position 2 reads/)).toHaveTextContent('Position 2 reads "a" (ID 1).');
  expect(screen.queryByText(/zero-based/)).toBeNull();
});

it("keeps partial byte tokens separate from a full Unicode decode", () => {
  render(<TrainingExample {...props} position={0} decoded="éa" pieces={[
    {id:1,text:"c3",kind:"partial_utf8"}, {id:2,text:"a9",kind:"partial_utf8"},
    {id:1,text:"a",kind:"piece"}, {id:3,text:"",kind:"unknown"},
  ]} />);
  expect(screen.getByLabelText("Decoded training window")).toHaveTextContent("éa");
  expect(screen.getByLabelText("Decoded training window").querySelector("mark")).toBeNull();
  expect(screen.getByText(/byte fragments/)).toBeVisible();
});

it("names the pages it turns: stages on Follow, lessons elsewhere", () => {
  render(<ReadingPlayback index={0} count={3} move={vi.fn()} unit="stage" />);
  expectEveryControlExplained();
  expect(screen.getByRole("group", { name: "Stage playback" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Play stages" })).toBeVisible();
  expect(screen.getByLabelText("Time per stage")).toBeVisible();
  expect(screen.queryByText(/lesson/i)).toBeNull();
});

it("explains the playback pace and buttons, and plays only through open lessons", () => {
  vi.useFakeTimers();
  const move = vi.fn();
  render(<ReadingPlayback index={0} count={3} move={move} />);
  expectEveryControlExplained();
  fireEvent.change(screen.getByLabelText("Time per lesson"), { target: { value: "2" } });
  const play = screen.getByRole("button", { name: "Play lessons" });
  expect(play).toHaveAttribute("aria-pressed", "false");
  fireEvent.click(play);
  expect(play).toHaveAttribute("aria-pressed", "true");
  expectEveryControlExplained();
  vi.advanceTimersByTime(2000);
  expect(move).toHaveBeenCalledWith(1);
  fireEvent.click(screen.getByRole("button", { name: "Restart reading" }));
  expect(move).toHaveBeenLastCalledWith(0);
  vi.useRealTimers();
});

it("names tokens that have no visible text in words, using the glossary's term for the unknown token", () => {
  expect(pieceName({ id: 0, text: "\ufffd", kind: "unknown" })).toBe("unknown token");
  expect(pieceName({ id: 2, text: " ", kind: "piece" })).toBe("space");
  expect(pieceName({ id: 3, text: "\n", kind: "piece" })).toBe("line break");
  expect(pieceName({ id: 4, text: "\t", kind: "piece" })).toBe("tab");
  expect(pieceName({ id: 1, text: "a", kind: "piece" })).toBe('"a"');
});
