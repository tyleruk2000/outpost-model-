import { useEffect, useState } from "react";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";

/**
 * This clock moves only through already-open pages. `unit` names those pages as the
 * screen does: Follow one example has stages, the other screens lessons. Each unit has
 * its own literal control ids, so the controls inventory can check both.
 */
export function ReadingPlayback({ index, count, move, unit = "lesson" }: {
  index: number; count: number; move: (next: number) => void; unit?: "lesson" | "stage";
}) {
  const [playing, setPlaying] = useState(false);
  const [seconds, setSeconds] = useState(5);
  useEffect(() => {
    if (!playing || index >= count - 1) return;
    const timer = window.setTimeout(() => {
      move(index + 1);
      if (index + 1 === count - 1) setPlaying(false);
    }, seconds * 1000);
    return () => clearTimeout(timer);
  }, [playing, index, count, move, seconds]);
  const playLessons = useExplained("learning.playback.play", "action");
  const playStages = useExplained("learning.stages.play", "action");
  const paces = [2, 5, 10, 20].map(n => <option key={n} value={n}>{n} seconds</option>);
  const toggle = () => setPlaying(!playing);
  const restart = () => { setPlaying(false); move(0); };
  const last = index >= count - 1;
  if (unit === "stage") return <div className="reading-playback" role="group" aria-label="Stage playback">
    <div className="explained">
      <button className="button" type="button" {...playStages.control} data-action="learning.stages.play" aria-pressed={playing} disabled={last} onClick={toggle}>Play stages</button>
      <ControlHelp {...playStages.help} />
    </div>
    <Explained id="learning.stages.seconds">{control => <label>Time per stage <select {...control} value={seconds} onChange={event => setSeconds(Number(event.target.value))}>{paces}</select></label>}</Explained>
    <Explained action="learning.stages.restart">
      {control => <button {...control} className="button" type="button" onClick={restart}>Restart reading</button>}
    </Explained>
  </div>;
  return <div className="reading-playback" role="group" aria-label="Lesson playback">
    <div className="explained">
      <button className="button" type="button" {...playLessons.control} data-action="learning.playback.play" aria-pressed={playing} disabled={last} onClick={toggle}>Play lessons</button>
      <ControlHelp {...playLessons.help} />
    </div>
    <Explained id="learning.playback.seconds">{control => <label>Time per lesson <select {...control} value={seconds} onChange={event => setSeconds(Number(event.target.value))}>{paces}</select></label>}</Explained>
    <Explained action="learning.playback.restart">
      {control => <button {...control} className="button" type="button" onClick={restart}>Restart reading</button>}
    </Explained>
  </div>;
}
