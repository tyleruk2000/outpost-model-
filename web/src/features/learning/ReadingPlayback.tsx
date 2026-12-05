import { useEffect, useState } from "react";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";

/** This clock moves only through already-open lesson pages. */
export function ReadingPlayback({ index, count, move }: {index: number; count: number; move: (next:number) => void}) {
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
  const play = useExplained("learning.playback.play", "action");
  return <div className="reading-playback" role="group" aria-label="Lesson playback">
    <div className="explained">
      <button className="button" type="button" {...play.control} data-action="learning.playback.play" disabled={index >= count - 1} onClick={() => setPlaying(!playing)}>{playing ? "Pause lessons" : "Play lessons"}</button>
      <ControlHelp {...play.help} />
    </div>
    <Explained id="learning.playback.seconds">
      {control => <label>Time per lesson <select {...control} value={seconds} onChange={event => setSeconds(Number(event.target.value))}>{[2,5,10,20].map(n => <option key={n} value={n}>{n} seconds</option>)}</select></label>}
    </Explained>
    <Explained action="learning.playback.restart">
      {control => <button {...control} className="button" type="button" onClick={() => { setPlaying(false); move(0); }}>Restart reading</button>}
    </Explained>
  </div>;
}
