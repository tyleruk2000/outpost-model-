import { useQuery } from "@tanstack/react-query";
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import type { Merge, Token } from "../../api/types";
import { renderWithApp } from "../../test/render";
import { buildRuleIndex, type RuleIndex } from "./tokeniserOriginModel";
import { VocabTable } from "./VocabTable";

const first = { id: 226, text: "�" };
const second = { id: 130, text: "�" };
const partial = { id: 256, text: "�" };
const euro = { id: 257, text: "€" };
const third = { id: 172, text: "�" };
const rules: Merge[] = [
  { index: 0, left: first, right: second, new: partial, count: 9 },
  { index: 1, left: partial, right: third, new: euro, count: 4 },
];

function fixture({ type = "bpe", tokens = [first, second, third, partial, euro], graph, selectedId,
  revision = "saved-fixture", read = async () => ({ revision, tokens }) }: {
    type?: string; tokens?: Token[]; graph?: RuleIndex; selectedId?: number; revision?: string;
    read?: () => Promise<{ revision: string; tokens: Token[] }>;
  } = {}) {
  const onSelect = vi.fn();
  const onInspect = vi.fn();

  function Table() {
    const vocab = useQuery({ queryKey: ["vocabulary-test", revision], queryFn: read });
    return <VocabTable {...{ type, vocab, graph, selectedId, onSelect, onInspect }} />;
  }

  return { ...renderWithApp(<Table />), onSelect, onInspect };
}

it("measures saved BPE sizes from rules even when the text is an incomplete UTF-8 sequence", async () => {
  fixture({ graph: buildRuleIndex(rules) });
  expect(await screen.findByRole("button", { name: "1 byte, 3 pieces" })).toBeVisible();
  expect(screen.getByRole("button", { name: "2 bytes, 1 piece" })).toBeVisible();
  expect(screen.getByRole("button", { name: "3 bytes, 1 piece" })).toBeVisible();
  const flow = within(screen.getByRole("list", { name: "How the saved vocabulary was made" }));
  expect(flow.getByText("Starting bytes").parentElement).toHaveTextContent("3");
  expect(flow.getByText("Learned rules").parentElement).toHaveTextContent("2");
  expect(flow.getByText("Saved entries").parentElement).toHaveTextContent("5");
});

it("counts a supplementary character as one code point and leaves the special unknown entry out of the chart", async () => {
  const moon = { id: 1, text: "🌙" };
  const replacementCharacter = { id: 2, text: "�" };
  const unknown = { id: 0, text: "�" };
  fixture({ type: "char", tokens: [unknown, moon, replacementCharacter, { id: 3, text: "\n" }] });
  const user = userEvent.setup();
  expect(await screen.findByText("U+1F319")).toBeVisible();
  expect(screen.getByText("Unknown entry").parentElement).toHaveTextContent("1");
  await user.click(screen.getByRole("button", { name: "1 code point, 3 pieces" }));
  expect(screen.getByRole("button", { name: "Inspect vocabulary ID 1" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Inspect vocabulary ID 2" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "Inspect vocabulary ID 0" })).not.toBeInTheDocument();
});

it("withholds BPE sizes and construction when matching rules are unavailable, while retaining saved counts", async () => {
  fixture({ selectedId: 256 });
  expect(await screen.findByText(/Byte sizes are unavailable without matching saved rules/)).toBeVisible();
  expect(screen.queryByRole("button", { name: /bytes?, .*pieces?/ })).not.toBeInTheDocument();
  expect(screen.queryByRole("heading", { name: "How ID 256 was made" })).not.toBeInTheDocument();
  const flow = within(screen.getByRole("list", { name: "How the saved vocabulary was made" }));
  expect(flow.getByText("Starting bytes").parentElement).toHaveTextContent("3");
  expect(flow.getByText("Entries after starting bytes").parentElement).toHaveTextContent("2");
  expect(flow.getByText("Saved entries").parentElement).toHaveTextContent("5");
});

it("uses the keyboard to combine length and text filters and clears length alone", async () => {
  fixture({ graph: buildRuleIndex(rules) });
  const user = userEvent.setup();
  const bar = await screen.findByRole("button", { name: "2 bytes, 1 piece" });
  bar.focus();
  await user.keyboard("[Space]");
  expect(bar).toHaveAttribute("aria-pressed", "true");
  expect(screen.getAllByRole("button", { name: /Inspect vocabulary ID/ })).toHaveLength(1);
  expect(screen.getByRole("button", { name: "Inspect vocabulary ID 256" })).toBeVisible();

  await user.type(screen.getByRole("searchbox", { name: "Find a token" }), "€");
  expect(screen.getByText("No tokens match the current filters.")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Clear length filter" }));
  expect(bar).toHaveAttribute("aria-pressed", "false");
  expect(screen.getAllByRole("button", { name: /Inspect vocabulary ID/ })).toHaveLength(1);
  expect(screen.getByRole("button", { name: "Inspect vocabulary ID 257" })).toBeVisible();
  expect(screen.getByRole("searchbox")).toHaveValue("€");
});

it("shows the selected merge in operand order and reuses revision-aware selection", async () => {
  const { onSelect, onInspect } = fixture({ graph: buildRuleIndex(rules), selectedId: 257 });
  const group = await screen.findByRole("group", { name: "How ID 257 was made" });
  expect(group).toHaveTextContent("4 neighbouring pairs counted when this rule was learned.");
  const construction = within(group);
  expect(construction.getAllByRole("listitem").map(item => item.textContent)).toEqual([
    "Left piece�ID 256", "Right piece�ID 172", "Result€ID 257",
  ]);
  await userEvent.click(construction.getByRole("button", { name: "Inspect left piece, ID 256" }));
  expect(onSelect).toHaveBeenCalledWith(partial, "saved-fixture");
  expect(onInspect).toHaveBeenCalledOnce();
});

it("bounds rows and bars while keeping a filter for long byte pieces", async () => {
  const tokens = Array.from({ length: 320 }, (_, id) => ({ id, text: "a" }));
  const array: Merge[] = tokens.slice(256).map((token, index) => ({
    index, count: 1, new: token, left: index === 0 ? tokens[97]! : tokens[token.id - 1]!, right: tokens[97]!,
  }));
  fixture({ tokens, graph: buildRuleIndex(array) });
  expect(await screen.findByRole("button", { name: "9 or more bytes, 57 pieces" })).toBeVisible();
  expect(screen.getAllByRole("row")).toHaveLength(301);
  expect(screen.getAllByRole("button", { name: /bytes?, .*pieces?/ })).toHaveLength(9);
  await userEvent.click(screen.getByRole("button", { name: "9 or more bytes, 57 pieces" }));
  expect(screen.getAllByRole("row")).toHaveLength(58);
});

it("shows a genuine empty vocabulary state", async () => {
  fixture({ tokens: [] });
  expect(await screen.findByText("No tokens were saved in this vocabulary.")).toBeVisible();
  expect(screen.queryByRole("list", { name: "How the saved vocabulary was made" })).not.toBeInTheDocument();
});

it("preserves loading and error retry", async () => {
  let rejectRead!: (error: Error) => void;
  const read = vi.fn()
    .mockImplementationOnce(() => new Promise((_, reject) => { rejectRead = reject; }))
    .mockResolvedValueOnce({ revision: "saved-fixture", tokens: [first] });
  fixture({ read });
  expect(screen.getByText(/Loading the vocabulary/)).toBeVisible();
  rejectRead(new Error("Could not read saved entries."));
  expect(await screen.findByText("Could not read saved entries.")).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByRole("button", { name: "Inspect vocabulary ID 226" })).toBeVisible();
});
