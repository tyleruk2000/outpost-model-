/**
 * The outside work the lesson rests on where it does not rest on the lab's own runs (the design's
 * phase 6): `outsideSources.json`, read by section 9 here and by the guide's test
 * (`server/tests/test_activation_patching_guide.py`), which rebuilds the guide's list from it.
 * Each page was opened and the named part read on the date given; `says` puts it in plain words.
 * The lab never fetches an address: it is shown as a link the person may follow.
 */
import data from "./outsideSources.json";

export type ClaimId = "method" | "runs" | "directions" | "margin" | "ablation" | "probe";

export interface Claim { id: ClaimId; words: string }

export interface OutsideSource {
  id: string;
  claims: ClaimId[];
  authors: string;
  title: string;
  year: number;
  where: string;
  address: string;
  part: string;
  read: string;
  says: string;
}

export const READ: string = data.read;
export const CLAIMS = data.claims as Claim[];
export const SOURCES = data.sources as OutsideSource[];

/** "Cited here for …": the claims a source supports, in the list's order. */
export function citedFor(source: OutsideSource, claims: readonly Claim[] = CLAIMS): string {
  const words = claims.filter(claim => source.claims.includes(claim.id)).map(claim => claim.words);
  return `Cited here for ${words.join("; ")}.`;
}

/** Year, where it was published, the part read and the date: the line after the title. */
export function citation(source: OutsideSource): string {
  return `${source.year}, ${source.where}; ${source.part}, read ${source.read}.`;
}
