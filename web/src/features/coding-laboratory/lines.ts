/**
 * Line counting as the server does it: Python's `str.splitlines()`
 * (`server/modellab/coding_laboratory/commands.py`), so a breakpoint the page offers is
 * one the server accepts. A final line break does not start another line, and `\r\n`,
 * `\r`, `\v`, `\f`, `\x1c` to `\x1e`, `\x85`, `\u2028` and `\u2029` each end a line.
 */
const BREAK = /\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]/;

export function pythonLineCount(source: string): number {
  if (source === "") return 0;
  const parts = source.split(BREAK);
  // A source ending in a line break leaves an empty last part, which splitlines() drops.
  return parts.at(-1) === "" ? parts.length - 1 : parts.length;
}
