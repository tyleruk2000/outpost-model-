import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

// How long the suite's lab may take, by its own bounds, to answer a request that asks
// another machine. Read from the fleet client (`server/modellab/fleet/client.py`), so the
// waits move with it: each exchange may wait `BUSY_WAIT_S` for one of the lab's places
// and then runs until its total deadline, `TOTAL_S`. Adding a machine is one exchange
// (hello); a check is two, one after the other (hello, then status: `check_machine` in
// `controller_routes.py`), so a check can take twice as long as one exchange before the
// lab answers. A spec that waited 20 s for a check's answer, as these did, gave up while
// the lab was still within its own deadlines (lab-44b). The 10 s on top is for the
// lab's thread pool and the page to show the answer; it is a margin, not a measurement.

const source = readFileSync(fileURLToPath(new URL("../../server/modellab/fleet/client.py", import.meta.url)), "utf8");

function seconds(name: string): number {
  const found = new RegExp(`^${name} = ([0-9.]+)$`, "m").exec(source);
  const value = found ? Number(found[1]) : NaN;
  if (!(value > 0)) throw new Error(`${name} is not in server/modellab/fleet/client.py as a plain positive number.`);
  return value;
}

const EXCHANGE_MS = (seconds("BUSY_WAIT_S") + seconds("TOTAL_S")) * 1000;
const PAGE_MS = 10_000;

/** The longest the lab may take to answer adding a machine (one exchange), and the page to show it. */
export const ADD_ANSWER_MS = EXCHANGE_MS + PAGE_MS;

/** The longest the lab may take to answer one check of a machine (two exchanges), and the page to show it. */
export const CHECK_ANSWER_MS = 2 * EXCHANGE_MS + PAGE_MS;
