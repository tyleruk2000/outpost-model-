import { act, fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { TokeniserInfo, TokeniserType } from "../../../api/types";
import { fakeEventSource, fakeFetch, type Route as FakeReply } from "../../../test/fakes";
import { renderWithApp } from "../../../test/render";
import { expectEveryControlExplained } from "../../../test/explained";
import { TokenisersScreen } from "../TokenisersScreen";

const A = "aaaaaaaaaaaa";
const B = "bbbbbbbbbbbb";
const POST = "POST /api/tokenisers/compare";
const TEXT = "é🙂\t";
const revA = "a".repeat(64);
const revB = "b".repeat(64);

function catalogueEntry(id: string, type: TokeniserType): TokeniserInfo {
  return { id, type, dataset_id: "cccccccccccc", vocab_size: type === "bpe" ? 257 : 4,
    status: "ready", created_at: "2026-12-01T10:00:00Z", error: null };
}

const ready = [catalogueEntry(A, "char"), catalogueEntry(B, "bpe")];
const piece = (id: number, text: string, byte_start: number, byte_end: number, kind = "piece") => ({ id, text, byte_start, byte_end, kind });
const reply = {
  input: { code_points: 3, utf8_bytes: 7, sha256: "c".repeat(64) },
  a: { id: A, type: "char", revision: revA, vocab_size: 4, unknown_id: 0, unknown_positions: [1], decoded: "é�\t",
    pieces: [piece(1, "é", 0, 2), piece(0, "�", 2, 6, "unknown"), piece(3, "\t", 6, 7)] },
  b: { id: B, type: "bpe", revision: revB, vocab_size: 257, unknown_id: null, unknown_positions: [], decoded: TEXT,
    pieces: [piece(256, "é", 0, 2), ...[240, 159, 153, 130].map((id, i) =>
      ({ ...piece(id, "�", i + 2, i + 3, "partial_utf8"), bytes_hex: id.toString(16) })), piece(9, "\t", 6, 7)] },
};

function renderAt(path: string, compare: FakeReply | ((init?: RequestInit) => FakeReply | Promise<FakeReply>) = { body: reply },
                  tokenisers = ready) {
  const fetch = fakeFetch({ "/api/tokenisers": { body: tokenisers }, "/api/datasets": { body: [] }, [POST]: compare });
  renderWithApp(<Routes><Route path="/tokenisers/*" element={<TokenisersScreen />} /></Routes>, { path });
  return fetch;
}

const comparePath = "/tokenisers/compare";
const field = () => screen.getByRole("textbox", { name: "Text to compare" });
const submit = () => screen.getByRole("button", { name: "Compare" });
function requests(fetch: ReturnType<typeof fakeFetch>) {
  return fetch.mock.calls.filter(([url]) => url === "/api/tokenisers/compare");
}

async function selectPair(user: ReturnType<typeof userEvent.setup>) {
  await user.selectOptions(await screen.findByRole("combobox", { name: "Tokeniser A" }), A);
  await user.selectOptions(screen.getByRole("combobox", { name: "Tokeniser B" }), B);
  expectEveryControlExplained();
}

beforeEach(() => fakeEventSource());

describe("compare saved tokenisers", () => {
  it("names each tokeniser by its method and dataset, not only its id", async () => {
    const user = userEvent.setup();
    fakeFetch({ "/api/tokenisers": { body: ready }, "/api/datasets": { body: [{ id: "cccccccccccc", name: "Hen story" }] }, [POST]: { body: reply } });
    renderWithApp(<Routes><Route path="/tokenisers/*" element={<TokenisersScreen />} /></Routes>, { path: comparePath });
    const a = await screen.findByRole("combobox", { name: "Tokeniser A" });
    expect(await within(a).findByRole("option", { name: "Byte-pair · Hen story · 257 entries · bbbbbb" })).toBeInTheDocument();
    await selectPair(user);
    fireEvent.change(field(), { target: { value: TEXT } });
    await user.click(submit());
    const arm = await screen.findByRole("region", { name: /^B · Byte-pair/ });
    expect(arm).toHaveTextContent("Fitted on Hen story · 257 entries");
  });

  it("can compare Whole-word and shows the complete unknown input piece", async () => {
    const user = userEvent.setup();
    renderAt(comparePath, { body: {
      input: { code_points: 3, utf8_bytes: 4, sha256: "c".repeat(64) },
      a: { ...reply.a, unknown_positions: [], decoded: "éla", pieces: [piece(1, "é", 0, 2), piece(2, "l", 2, 3), piece(3, "a", 3, 4)] },
      b: { ...reply.b, type: "word", vocab_size: 4, unknown_id: 0, unknown_positions: [0], decoded: "�", pieces: [piece(0, "�", 0, 4, "unknown")] },
    } }, [catalogueEntry(A, "char"), catalogueEntry(B, "word")]);
    await selectPair(user);
    fireEvent.change(field(), { target: { value: "éla" } });
    await user.click(submit());
    const wholeWord = await screen.findByRole("region", { name: "B · Whole-word" });
    await user.click(within(wholeWord).getByRole("option", { name: /unknown token/ }));
    expect(within(wholeWord).getByText('"éla"')).toBeVisible();
    expect(within(wholeWord).getByText(/outside the saved whole-word vocabulary/)).toBeVisible();
    expect(within(wholeWord).getByText("Unknown tokens").nextElementSibling).toHaveTextContent("1");
    const characters = screen.getByRole("region", { name: "A · Character" });
    expect(within(characters).getAllByRole("option", { name: /overlaps the selected source bytes/ })).toHaveLength(3);
  });

  it("links only overlapping source bytes, including partial pieces and repeated occurrences", async () => {
    const user = userEvent.setup();
    const fetch = renderAt(comparePath, { body: {
      input: { code_points: 4, utf8_bytes: 9, sha256: "c".repeat(64) },
      a: { ...reply.a, decoded: `${reply.a.decoded}é`, pieces: [...reply.a.pieces, piece(1, "é", 7, 9)] },
      b: { ...reply.b, decoded: `${reply.b.decoded}é`, pieces: [...reply.b.pieces, piece(256, "é", 7, 9)] },
    } });
    await selectPair(user);
    fireEvent.change(field(), { target: { value: `${TEXT}é` } });
    await user.click(submit());
    const character = await screen.findByRole("region", { name: "A · Character" });
    const bpe = screen.getByRole("region", { name: "B · Byte-pair" });
    expect(within(character).getByRole("listbox", { name: "Pieces from tokeniser A" })).toBeVisible();
    expect(within(bpe).getByRole("listbox", { name: "Pieces from tokeniser B" })).toBeVisible();
    expectEveryControlExplained();
    const charOptions = within(character).getAllByRole("option");
    const bpeOptions = within(bpe).getAllByRole("option");
    const related = (arm: HTMLElement) => within(arm).queryAllByRole("option", { name: /overlaps the selected source bytes/ });

    charOptions[0]?.focus();
    await user.keyboard("{ArrowRight}{Enter}");
    expect(charOptions[1]).toHaveAttribute("aria-selected", "true");
    expect(related(bpe)).toEqual(bpeOptions.slice(1, 5));
    expect(related(bpe).every(option => option.getAttribute("aria-selected") === "false")).toBe(true);
    const table = screen.getByRole("table", { name: "Pieces at the selected source bytes" });
    expect(within(table).getByRole("row", { name: /Byte-pair.*240.*2 to 3.*partial UTF-8/i })).toBeVisible();
    expect(within(table).getByRole("row", { name: /Character.*0.*2 to 6.*Unknown token/ })).toBeVisible();
    // Each tokeniser by its method, its dataset when the lab lists it (not here) and a short id.
    expect(within(table).getAllByRole("rowheader")[0]).toHaveTextContent("A · Character · aaaaaa");
    expect(table).not.toHaveTextContent(A);

    await user.click(bpeOptions[2]!);
    expect(related(character)).toEqual([charOptions[1]]);
    expect(charOptions[1]).toHaveAccessibleName(/unknown token.*overlaps the selected source bytes/);
    expect(bpeOptions[2]).toHaveAttribute("aria-selected", "true");

    charOptions[0]?.focus();
    await user.keyboard("{End}{Enter}");
    expect(related(bpe)).toEqual([bpeOptions[6]]);
    expect(within(table).getByRole("row", { name: /Byte-pair.*256.*7 to 9/ })).toBeVisible();
    expect(requests(fetch)).toHaveLength(1);
    fireEvent.change(field(), { target: { value: `${TEXT} é` } });
    expect(table).not.toBeInTheDocument();
    expect(requests(fetch)).toHaveLength(1);
  });
  it("asks for some text and two different tokenisers before Compare is offered, saying which is missing", async () => {
    const user = userEvent.setup();
    const fetch = renderAt("/tokenisers/compare");
    await selectPair(user);
    expect(submit()).toBeDisabled();
    expect(screen.getByText("Type some text to compare: an empty text has no pieces to cut.")).toBeVisible();
    fireEvent.change(field(), { target: { value: TEXT } });
    expect(submit()).toBeEnabled();
    await user.selectOptions(screen.getByRole("combobox", { name: "Tokeniser B" }), A);
    expect(submit()).toBeDisabled();
    expect(screen.getByText("Choose two different tokenisers: the same one twice cuts the text identically on both sides.")).toBeVisible();
    await user.click(submit());
    expect(requests(fetch)).toHaveLength(0);
  });

  it("opens a discoverable route and sends only one comparison on explicit submit", async () => {
    const user = userEvent.setup();
    const fetch = renderAt("/tokenisers");
    await user.click(await screen.findByRole("link", { name: "Compare saved tokenisers" }));
    await screen.findByRole("heading", { name: "Compare saved tokenisers" });
    expect(screen.getByRole("link", { name: "Compare from a terminal" })).toHaveAttribute("href", "/guides/compare-tokenisers");
    await selectPair(user);
    fireEvent.change(field(), { target: { value: TEXT } });
    expect(requests(fetch)).toHaveLength(0);
    expect(fetch.mock.calls.map(([url]) => String(url)).some(url => url.includes("/encode"))).toBe(false);
    await user.click(submit());
    expect(requests(fetch)).toHaveLength(1);
    expect(JSON.parse(String(requests(fetch)[0]?.[1]?.body))).toEqual({ text: TEXT, a: { id: A }, b: { id: B } });

    const char = await screen.findByRole("region", { name: "A · Character" });
    const bpe = screen.getByRole("region", { name: "B · Byte-pair" });
    expect(within(char).getByText("2.33", { exact: true })).toBeVisible();
    expect(within(bpe).getByText("1.17", { exact: true })).toBeVisible();
    expect(within(char).getByRole("link", { name: "Open current catalogue entry" })).toHaveAttribute("href", `/tokenisers/${A}`);
    expect(within(bpe).getByRole("link", { name: "Open current catalogue entry" })).toHaveAttribute("href", `/tokenisers/${B}`);

    const known = within(char).getByRole("option", { name: /é\s*1/ });
    known.focus();
    await user.keyboard("{ArrowRight}{Enter}");
    expect(within(char).getByText("f0 9f 99 82", { exact: true })).toBeVisible();
    expect(within(char).getByText(/unseen code point.*unknown ID/i)).toBeVisible();
    const partial = within(bpe).getByRole("option", { name: /�\s*240/ });
    await user.click(partial);
    expect(within(bpe).getByText("f0", { exact: true })).toBeVisible();
    expect(within(bpe).getByText(/can also contain complete code points/i)).toBeVisible();
  });

  it("labels a mixed complete and partial piece as a text preview alongside its exact bytes", async () => {
    const user = userEvent.setup();
    renderAt(comparePath, { body: {
      input: { code_points: 2, utf8_bytes: 3, sha256: "c".repeat(64) },
      a: { ...reply.a, decoded: "a�", pieces: [piece(2, "a", 0, 1), piece(0, "�", 1, 3, "unknown")] },
      b: { ...reply.b, decoded: "aê", pieces: [
        { ...piece(256, "a�", 0, 2, "partial_utf8"), bytes_hex: "61 c3" },
        { ...piece(170, "�", 2, 3, "partial_utf8"), bytes_hex: "aa" },
      ] },
    } });
    await selectPair(user);
    fireEvent.change(field(), { target: { value: "aê" } });
    await user.click(submit());
    const bpe = await screen.findByRole("region", { name: "B · Byte-pair" });
    await user.click(within(bpe).getByRole("option", { name: /a�\s*256/ }));
    expect(within(bpe).getByText("Text preview", { exact: true })).toBeVisible();
    expect(within(bpe).getByText('"a�"', { exact: true })).toBeVisible();
    expect(within(bpe).getByText("61 c3", { exact: true })).toBeVisible();
    expect(within(bpe).getByText(/can also contain complete code points/i)).toBeVisible();
  });

  it("pins both old revisions through different text and reopens them explicitly after a conflict", async () => {
    const user = userEvent.setup();
    let index = 0;
    const edited = "è🙂\t";
    const fetch = renderAt(comparePath, () => ++index === 2
      ? { status: 409, body: { error: { code: "tokeniser_compare_changed", message: "Tokeniser B changed." } } }
      : index === 1 ? { body: reply } : { body: { ...reply, b: { ...reply.b, decoded: edited } } });
    await selectPair(user);
    fireEvent.change(field(), { target: { value: TEXT } });
    await user.click(submit());
    await screen.findByRole("region", { name: "A · Character" });
    fireEvent.change(field(), { target: { value: edited } });
    expect(screen.queryByRole("region", { name: "A · Character" })).not.toBeInTheDocument();
    await user.click(submit());
    await screen.findByText("Tokeniser B changed.");
    expect(JSON.parse(String(requests(fetch)[1]?.[1]?.body))).toEqual({
      text: edited, a: { id: A, expected_revision: revA }, b: { id: B, expected_revision: revB },
    });
    await user.click(screen.getByRole("button", { name: "Reload both and compare" }));
    await screen.findByRole("region", { name: "A · Character" });
    expect(JSON.parse(String(requests(fetch)[2]?.[1]?.body))).toEqual({ text: edited, a: { id: A }, b: { id: B } });
  });

  it("aborts pending work on edit, keeps oversized text intact and never shows a late pair", async () => {
    const user = userEvent.setup();
    let complete!: (value: FakeReply) => void;
    let sent: AbortSignal | null | undefined;
    const late = new Promise<FakeReply>(done => { complete = done; });
    const fetch = renderAt(comparePath, init => { sent = init?.signal; return late; });
    await selectPair(user);
    fireEvent.change(field(), { target: { value: TEXT } });
    await user.click(submit());
    await screen.findByText(/Comparing the saved tokenisers/);
    const long = "🙂".repeat(121) + " ";
    fireEvent.change(field(), { target: { value: long } });
    expect(field()).toHaveValue(long);
    expect(sent?.aborted).toBe(true);
    expect(submit()).toBeDisabled();
    expect(screen.getByText(/Shorten your text to compare/)).toBeVisible();
    await act(() => complete({ body: reply }));
    expect(screen.queryByRole("region", { name: "A · Character" })).not.toBeInTheDocument();
    expect(requests(fetch)).toHaveLength(1);
  });

  it("does not send an empty string, so no ratio is invented", async () => {
    // Changed on purpose (6 Dec 2026): the page used to send an empty string and show
    // "Empty input has no per-token ratio."; it now asks for some text first.
    const user = userEvent.setup();
    const fetch = renderAt(comparePath);
    await selectPair(user);
    await user.click(submit());
    expect(requests(fetch)).toHaveLength(0);
    expect(screen.queryByText("Bytes per token")).not.toBeInTheDocument();
  });

  it("shows an empty state if no ready supported tokeniser can be read", async () => {
    const fetch = renderAt(comparePath, { body: reply }, [{ ...ready[0]!, status: "training" }]);
    expect(await screen.findByRole("heading", { name: "No ready saved tokenisers" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Make a tokeniser" })).toHaveAttribute("href", "/tokenisers");
    expect(requests(fetch)).toHaveLength(0);
  });

  it("says first what the page is for, then names the token counts and what they mean for a model", async () => {
    const user = userEvent.setup();
    renderAt(comparePath);
    expect(await screen.findByText(/Two tokenisers can cut the same sentence into different pieces/)).toBeVisible();
    await selectPair(user);
    fireEvent.change(field(), { target: { value: TEXT } });
    await user.click(submit());
    const summary = await screen.findByText(/A needed 3 tokens and B needed 6/);
    expect(summary.closest("p")).toHaveTextContent(/for the same 7 bytes of text/);
    expect(summary.closest("p")).toHaveTextContent(/context length on Train is counted in tokens/);
  });
});
