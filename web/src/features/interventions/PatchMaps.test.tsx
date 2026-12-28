import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import fixture from "./interventionsFixture.json";
import type { MapResult } from "./interventionsApi";
import { MAP_TITLES, PatchMaps } from "./PatchMaps";

// The server's own map (server/tests/test_interventions_fixture.py), from a tiny GPT trained in the tests.
const result = fixture.job_ready.result as unknown as MapResult;

it("reads every cell of every map by keyboard, row and column named, exactly as its table twin prints it", async () => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ fillStyle: "", clearRect: vi.fn(), fillRect: vi.fn() } as unknown as CanvasRenderingContext2D);
  const user = userEvent.setup();
  render(<PatchMaps result={result} site={null} onSelect={() => undefined} />);
  let cells = 0;
  for (const title of Object.values(MAP_TITLES)) {
    const region = screen.getByRole("region", { name: title });
    const table = within(region).getByRole("table", { hidden: true });
    const columns = within(table).getAllByRole("columnheader", { hidden: true }).slice(1).map(cell => cell.textContent);
    const rows = within(table).getAllByRole("row", { hidden: true }).slice(1);
    const map = within(region).getByRole("group", { name: new RegExp(`^${title}: the share`) });
    act(() => map.focus());
    for (const [r, row] of rows.entries()) {
      const name = within(row).getByRole("rowheader", { hidden: true }).textContent;
      const twin = within(row).getAllByRole("cell", { hidden: true });
      expect(twin).toHaveLength(columns.length);
      for (const [c, cell] of twin.entries()) {
        await user.keyboard(c === 0 ? (r === 0 ? "{Home}" : "{ArrowDown}{Home}") : "{ArrowRight}");
        const readout = within(region).getByTestId("heatmap-readout").textContent!;
        // The twin's cell is the share and its symbols (▲ above 1, ▼ below −1, ✓ top token is the clean answer), then the raw margin.
        const share = cell.textContent!.slice(0, cell.textContent!.length - (cell.querySelector("span")?.textContent ?? "").length).trim();
        const [printed, ...symbols] = share.split(" ");
        expect(readout.startsWith(`${name} → ${columns[c]}: ${printed}`), `${title}, ${name}, ${columns[c]}: "${readout}" against "${share}"`).toBe(true);
        expect([...readout.matchAll(/[▲▼✓]/g)].map(found => found[0]), `${title}, ${name}, ${columns[c]}`).toEqual(symbols);
        cells++;
      }
    }
  }
  const { resid, outputs, heads, head_by_position } = result.maps;
  const count = (rows: number[][]) => rows.flat().length;
  expect(cells).toBe(count(resid.restored) + count(outputs.restored) + count(heads.restored) + count(head_by_position.map(row => row.restored)));
}, 30_000);
