import "./workspace.css";

export type ReadingMode = "Learn" | "Explore" | "Inspect";
export function ReadingModes({ mode, change }: {mode: ReadingMode; change: (mode: ReadingMode) => void}) {
  return <div className="reading-modes" role="group" aria-label="How to read this model">
    {(["Learn", "Explore", "Inspect"] as const).map(value => <button key={value} type="button" className="button" aria-pressed={mode === value} onClick={() => change(value)}>{value}</button>)}
  </div>;
}
