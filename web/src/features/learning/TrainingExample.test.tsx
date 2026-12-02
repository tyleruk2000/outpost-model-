import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { TrainingExample } from "./TrainingExample";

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
  fireEvent.change(screen.getByLabelText("Your choice"), {target:{value:"1"}});
  fireEvent.click(screen.getByRole("button", {name:"Reveal the answer"}));
  expect(screen.getByRole("status")).toHaveTextContent("ID 3");
  expect(within(passage).getByLabelText("Expected next piece").textContent).toBe("\n");
});

it("keeps partial byte pieces separate from a full Unicode decode", () => {
  render(<TrainingExample {...props} position={0} decoded="éa" pieces={[
    {id:1,text:"c3",kind:"partial_utf8"}, {id:2,text:"a9",kind:"partial_utf8"},
    {id:1,text:"a",kind:"piece"}, {id:3,text:"",kind:"unknown"},
  ]} />);
  expect(screen.getByLabelText("Decoded training window")).toHaveTextContent("éa");
  expect(screen.getByLabelText("Decoded training window").querySelector("mark")).toBeNull();
  expect(screen.getByText(/byte fragments/)).toBeVisible();
});
