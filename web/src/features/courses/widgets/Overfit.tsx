/**
 * Two recorded curves that part: the lab's overfitting experiment's baseline, as its
 * calibration recorded it (`../overfitRecording.ts`, labelled with machine and date).
 * The person moves a marker along the evaluations (a slider, or the chart itself with
 * the arrow keys) and reads both losses and the gap at each.
 */
import { useId, useState } from "react";
import { Explained } from "../../../components/ControlHelp";
import { LineChart } from "../../../components/LineChart";
import { OVERFIT_CURVE, OVERFIT_SOURCE } from "../overfitRecording";

export function Overfit() {
  const [at, setAt] = useState(0);
  const sliderId = useId();
  const row = OVERFIT_CURVE[at]!;
  const [step, train, val] = row;
  const series = [
    { name: "Training loss", points: OVERFIT_CURVE.map(([x, y]) => ({ x, y })), dots: true, dash: "4 3" },
    { name: "Validation loss (held-back text)", points: OVERFIT_CURVE.map(([x, , y]) => ({ x, y })), dots: true },
  ];
  const choose = (x: number) => { const index = OVERFIT_CURVE.findIndex(([each]) => each === x); if (index >= 0) setAt(index); };
  return <figure className="course-widget course-overfit">
    <LineChart series={series} xLabel="Update" yLabel="Loss" height={200} selectedMarkers={[{ x: step, label: "Your marker" }]}
      selectedX={step} onReadX={choose} exactReadout />
    <Explained id="courses.overfit.evaluation">
      {control => <div className="field">
        <label className="field__label" htmlFor={sliderId}>Evaluation to read</label>
        <span className="course-window__slider">
          <input {...control} id={sliderId} type="range" min={0} max={OVERFIT_CURVE.length - 1} step={1} value={at}
            aria-valuetext={`Update ${step}`} onChange={event => setAt(Number(event.target.value))} />
          <output className="num" htmlFor={sliderId}>update {step.toLocaleString("en-GB")}</output>
        </span>
      </div>}
    </Explained>
    <p className="course-overfit__reading" role="status">At update <span className="num">{step.toLocaleString("en-GB")}</span>: training <span className="num">{train.toFixed(3)}</span>, validation <span className="num">{val.toFixed(3)}</span>, gap <span className="num">{(val - train).toFixed(3)}</span>.</p>
    <figcaption>{OVERFIT_SOURCE} Each dot is an evaluation, every 50 updates.</figcaption>
  </figure>;
}
