import { useState } from "react";
import { Explained } from "../../components/ControlHelp";

export function DescentIllustration() {
  const [rate,setRate] = useState(0.25);
  const before = { x:1, y:-1 }, after = {x:1-2*rate,y:-1+2*rate};
  const loss = ({x,y}:{x:number;y:number})=>x*x+y*y;
  return <details className="tiny-detail"><summary>Try a two-weight illustration of gradient descent</summary>
    <p>This hypothetical model has two adjustable numbers and loss x² + y². Each table cell gives its loss for one pair of weights.
      The minimum is zero at (0, 0). This illustration uses plain gradient descent and has no connection to the selected run.</p>
    <table><caption>Illustrative loss for each x column and y row</caption><thead><tr><th>y / x</th>{[-1,0,1].map(x=><th scope="col" key={x}>{x}</th>)}</tr></thead>
      <tbody>{[1,0,-1].map(y=><tr key={y}><th scope="row">{y}</th>{[-1,0,1].map(x=><td key={x}>{loss({x,y})}</td>)}</tr>)}</tbody></table>
    <Explained id="tiny.course.illustrative_rate">{control => <label>Illustrative learning rate <select {...control} value={rate} onChange={event=>setRate(Number(event.target.value))}>
      <option value={0.05}>0.05</option><option value={0.25}>0.25</option><option value={1.5}>1.5</option></select></label>}</Explained>
    <p>Start at (1, −1), loss {loss(before)}. The gradient is (2x, 2y) = (2, −2). Subtract {rate} times each gradient.
      The new pair is ({after.x}, {after.y}) and its illustrative loss is {loss(after)}.</p>
  </details>;
}
