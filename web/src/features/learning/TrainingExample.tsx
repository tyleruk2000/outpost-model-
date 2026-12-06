import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import "./workspace.css";
import { partNumber } from "../../components/partNumbers";

type Piece = { id: number; text: string; kind?: string; bytes_hex?: string | null };
export const pieceName = (piece: Piece) => {
  if (piece.kind === "unknown") return "unknown piece";
  if (piece.kind === "partial_utf8") return piece.bytes_hex ? `bytes ${piece.bytes_hex}` : piece.text + " (byte fragment)";
  return piece.text === " " ? "space" : piece.text === "\n" ? "line break" : piece.text === "\t" ? "tab" : JSON.stringify(piece.text);
};

export function TrainingExample({ inputs, targets, pieces, decoded, position, select, source, exercise = true, disabled = false }: {
  inputs: readonly number[]; targets: readonly number[]; pieces: readonly Piece[]; decoded?: string; position: number;
  select: (position: number) => void; source: string; exercise?: boolean; disabled?: boolean;
}) {
  const [revealed, setRevealed] = useState(false);
  const [guess, setGuess] = useState("");
  const current = pieces[position];
  const next = pieces[position + 1];
  if (!current || !next || current.id !== inputs[position] || next.id !== targets[position]) {
    return <p>The saved pieces do not identify this occurrence and its following target.</p>;
  }
  const whole = pieces.every(piece => !piece.kind || piece.kind === "piece") && pieces.map(piece => piece.text).join("") === decoded;
  const choices = [...new Map(pieces.map(piece => [piece.id, piece])).values()];
  const answer = exercise && revealed;
  return <section className="learning-example" aria-label="Training example">
    <p className="learning-source">{source}</p>
    {exercise && <h3>What follows this piece in the training text?</h3>}
    {decoded !== undefined && <blockquote aria-label="Decoded training window">{whole
      ? <>{pieces.slice(0, position).map(piece => piece.text).join("")}<mark aria-label="Selected piece">{current.text}</mark>
        {answer ? <><mark className="learning-target" aria-label="Expected next piece">{next.text}</mark>{pieces.slice(position + 2).map(piece => piece.text).join("")}</> : pieces.slice(position + 1).map(piece => piece.text).join("")}</>
      : decoded}</blockquote>}
    {!whole && <p>Read the pieces below in order. An older capture or byte fragments can prevent an exact highlight in the decoded passage.</p>}
    <div className="learning-pieces" role="group" aria-label="Select an input position">{inputs.map((id, i) => <button type="button" className="button button--small"
      key={i} aria-pressed={position === i} data-no-explain="selection" aria-label={`Position ${partNumber(i)}, token ${id}`} disabled={disabled} onClick={() => select(i)}>
      <small>{partNumber(i)}</small> {pieces[i] ? pieceName(pieces[i]!) : `ID ${id}`}</button>)}</div>
    <p>Position {partNumber(position)} reads <strong>{pieceName(current)}</strong> (ID {current.id}).</p>
    {exercise && <><Explained id="learning.example.guess">
      {control => <label>Your choice <select {...control} value={guess} onChange={event => { setGuess(event.target.value); setRevealed(false); }}>
        <option value="">Choose a piece</option>{choices.map(piece => <option key={piece.id} value={piece.id}>{pieceName(piece)} · ID {piece.id}</option>)}</select></label>}
      </Explained>
      <button className="button" type="button" data-no-explain="disclosure" onClick={() => setRevealed(!revealed)}>{revealed ? "Hide the answer" : "Reveal the answer"}</button>
      {revealed && <p role="status">{guess && (Number(guess) === next.id ? "Your choice matches the text. " : "Your choice differs from the text. ")}
        The next piece was <strong>{pieceName(next)}</strong> (ID {next.id}). The training target comes from shifting this same window forward by one piece.</p>}</>}
  </section>;
}
