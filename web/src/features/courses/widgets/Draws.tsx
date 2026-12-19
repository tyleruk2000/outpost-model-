/**
 * 100 tokens drawn in proportion to the newest run's own chances after a prompt (its
 * twenty likeliest from `POST /api/inspect`, and all the others together), counted beside
 * those chances. The draws are made here in the browser, by the rule the lab's sampler
 * uses at temperature 1 (`server/modellab/model/sampling.py`: each token in proportion to
 * its chance); nothing is sent to the lab, and each press draws a new 100.
 */
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import type { Candidate, RunInfo } from "../../../api/types";
import { BarList } from "../../../components/BarList";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { chancesAt, oddsQuery, percent, savedAt, shownToken } from "./Odds";

export const DRAWS = 100;
/** A share of the draws: a count out of 100, so a whole percentage. */
const share = (value: number) => `${Math.round(value * 100)}%`;
/** The row that stands for every token outside the likeliest the lab sends. */
const REST = -1;

/**
 * `count` draws from `chances` (with the rest, 1 minus their sum, as one more outcome), using
 * `random` for each. `whole`: the chances are every token's, so the rest is only rounding
 * (each chance comes to four decimal places) and every draw goes to one of them.
 */
export function draw(chances: readonly Candidate[], count: number, random: () => number = Math.random, whole = false): Map<number, number> {
  const tally = new Map<number, number>();
  const total = whole ? chances.reduce((sum, candidate) => sum + candidate.prob, 0) : 1;
  for (let index = 0; index < count; index += 1) {
    let left = random() * total;
    let picked = whole && chances.length > 0 ? chances.at(-1)!.id : REST;
    for (const candidate of chances) {
      if (left < candidate.prob) { picked = candidate.id; break; }
      left -= candidate.prob;
    }
    tally.set(picked, (tally.get(picked) ?? 0) + 1);
  }
  return tally;
}

export function DrawsWidget({ run, prompt, onRan }: { run: RunInfo; prompt: string; onRan: () => void }) {
  const result = useQuery(oddsQuery(run, prompt, 1));
  const [tally, setTally] = useState<Map<number, number> | null>(null);
  const [presses, setPresses] = useState(0);
  if (result.isPending) return <Loading label="Asking your model" />;
  if (result.isError) return <ErrorState error={result.error} retry={() => void result.refetch()} />;
  const chances = chancesAt(result.data, 1);
  const rest = Math.max(0, 1 - chances.reduce((sum, candidate) => sum + candidate.prob, 0));
  const v = result.data.arch.vocab_size;
  const others = v - chances.length;
  const rows = [...chances.map(candidate => ({ key: candidate.id, text: shownToken(candidate.text), chance: candidate.prob })),
    ...(others > 0 ? [{ key: REST, text: `the other ${others.toLocaleString("en-GB")}`, chance: rest }] : [])];
  const drawn = (key: number) => tally?.get(key) ?? 0;
  // The token with the smallest chance that was drawn at least once.
  const rarest = tally ? rows.filter(row => row.key !== REST && drawn(row.key) > 0).sort((a, b) => a.chance - b.chance)[0] : undefined;
  return <figure className="course-widget course-odds">
    <figcaption>Your model's chances for the next token after {shownToken(prompt)}: {others > 0
      ? `its ${chances.length} likeliest, and the other ${others.toLocaleString("en-GB")} of its ${v.toLocaleString("en-GB")} tokens together.`
      : `every one of its ${v.toLocaleString("en-GB")} tokens.`} {savedAt(run)}</figcaption>
    <div className="course-exercise__actions">
      <Explained action="courses.draws.draw">
        {control => <button {...control} type="button" className="button button--primary" onClick={() => { setTally(draw(chances, DRAWS, Math.random, others <= 0)); setPresses(count => count + 1); onRan(); }}>
          {presses === 0 ? `Draw ${DRAWS} tokens` : `Draw ${DRAWS} more`}</button>}
      </Explained>
    </div>
    <BarList label={tally ? `Each token's chance, and the share of the ${DRAWS} draws it got` : "Each token's chance"} format={percent} compareFormat={share}
      valueName="Chance" {...(tally ? { compareName: `Share of ${DRAWS} draws` } : {})}
      items={rows.map(row => ({ key: row.key, label: <span className="course-token">{row.text}</span>, value: row.chance, ...(tally ? { compare: drawn(row.key) / DRAWS } : {}) }))} />
    {tally && <p role="status">{`Draw ${presses}: `}{rows.filter(row => drawn(row.key) > 0).length} different rows got at least one of the {DRAWS} draws.
      {rarest ? ` The rarest of the listed tokens drawn: ${rarest.text}, with a chance of ${percent(rarest.chance)}, drawn ${drawn(rarest.key)} time${drawn(rarest.key) === 1 ? "" : "s"}.` : " None of the listed tokens was drawn this time; draw again."}
      {drawn(REST) > 0 ? ` ${drawn(REST)} of the draws went to the other tokens together.` : ""}</p>}
    <p className="course-widget__note">The draws are made in your browser by the rule the lab's sampler uses at temperature 1: each token in proportion to its chance. Each press draws a new {DRAWS}, so the shares change; with more draws they come closer to the chances.</p>
  </figure>;
}
