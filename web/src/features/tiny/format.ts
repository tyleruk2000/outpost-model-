/**
 * Readable numbers for the Tiny lesson. The saved values are float32 numbers printed
 * with up to 17 digits; four significant figures is enough to read them, and the exact
 * saved values stay one action away in the Weights and Gradients tables.
 */
export function rounded(value: number, digits = 4): string {
  if (!Number.isFinite(value)) return String(value);
  return Number(value.toPrecision(digits)).toString();
}

/** A before and after pair, with as many figures as it takes for a real change to show. */
export function roundedPair(before: number, after: number): [string, string] {
  for (let digits = 4; digits < 17; digits++) {
    const pair: [string, string] = [rounded(before, digits), rounded(after, digits)];
    if (before === after || pair[0] !== pair[1]) return pair;
  }
  return [String(before), String(after)];
}
