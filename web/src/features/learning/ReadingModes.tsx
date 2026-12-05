import "./workspace.css";

export type ReadingMode = "Learn" | "Explore" | "Inspect";
const purpose: Record<ReadingMode, string> = {
  Learn: "Start with what is happening and why, then follow the example into its numbers.",
  Explore: "Connect parts of the model to the information they receive and produce.",
  Inspect: "Read the detailed arrays and recorded measurements. Unavailable evidence stays labelled as unavailable.",
};
export function ReadingModes({ mode, change }: {mode: ReadingMode; change: (mode: ReadingMode) => void}) {
  return <><div className="reading-modes" role="group" aria-label="How to read this model">
    {(["Learn", "Explore", "Inspect"] as const).map(value => <button key={value} type="button" className="button" aria-pressed={mode === value} data-no-explain="view" onClick={() => change(value)}>{value}</button>)}
  </div><p className="learning-source">{purpose[mode]}</p></>;
}
