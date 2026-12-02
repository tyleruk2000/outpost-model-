import { useEffect, useState } from "react";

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
  return <div className="reading-playback" role="group" aria-label="Lesson playback">
    <button className="button" type="button" disabled={index >= count - 1} onClick={() => setPlaying(!playing)}>{playing ? "Pause lessons" : "Play lessons"}</button>
    <label>Time per lesson <select value={seconds} onChange={event => setSeconds(Number(event.target.value))}>{[2,5,10,20].map(n => <option key={n} value={n}>{n} seconds</option>)}</select></label>
    <button className="button" type="button" onClick={() => { setPlaying(false); move(0); }}>Restart reading</button>
  </div>;
}
