/**
 * Section 8: near or far, what one computer cannot show. Each part of the person's wait is
 * labelled: measured here, your figure, worked out from both, or unavailable. The round
 * trip is kept in this component's state only: never sent, never saved.
 */
import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { timeChatReplyThroughLab, vocabQuery, type Bench } from "./edgeApi";
import { ms, parseRoundTrip, speed, withRoundTrip } from "./edgeMath";

/** `recorded`: a bench recorded elsewhere, whose run is not in this lab, so no reply can be sent through it here. */
export function NearOrFar({ bench, confirmedPrivate, recorded = false }: { bench: Bench; confirmedPrivate: boolean; recorded?: boolean }) {
  const [roundTrip, setRoundTrip] = useState("");
  const [how, setHow] = useState("");
  const run = bench.runs[0]!;
  const vocab = useQuery({ ...vocabQuery(run.run_id, run.step), enabled: !recorded });
  const prompt = vocab.data ? bench.settings.prompt_ids.map(id => vocab.data[id]?.text ?? "").join("") : null;
  const loopback = useMutation({
    mutationFn: () => timeChatReplyThroughLab({ runId: run.run_id, step: run.step, text: prompt ?? "", confirmPrivate: run.private && confirmedPrivate }),
  });
  const f32 = bench.variants.find(variant => variant.id === "f32");
  const timed = f32 ? speed(f32) : null;
  const warm = timed?.warmFirstToken?.median ?? null;
  const cold = timed?.fromNothing?.median ?? null;
  const typed = parseRoundTrip(roundTrip);
  const invalid = roundTrip.trim() !== "" && typed === null;
  const timing = loopback.data;
  return <section className="edge-section" aria-labelledby="edge-near-heading">
    <h2 id="edge-near-heading">Near or far: what one computer cannot show</h2>
    <p>The person’s wait has more parts than one computer can measure. Each row says where its figure comes from. The figures are the 32-bit variant’s medians.</p>
    <div className="edge-fields">
      <Explained id="edge.near.round_trip">{control => <label>Your round trip in milliseconds<input {...control} type="number" inputMode="decimal" min={0} step="any" value={roundTrip} onChange={event => setRoundTrip(event.target.value)} /></label>}</Explained>
      <Explained id="edge.near.how">{control => <label>How you measured it<input {...control} type="text" maxLength={200} value={how} onChange={event => setHow(event.target.value)} /></label>}</Explained>
    </div>
    {invalid && <p role="alert">Type a number of milliseconds, zero or more, or leave the field empty.</p>}
    <TableScroll label="The parts of the person's wait">
      <table className="data-table teaching-table">
        <caption>The parts of the person’s wait, and where each figure comes from</caption>
        <thead><tr><th scope="col">Part of the wait</th><th scope="col">Here</th><th scope="col">Label</th></tr></thead>
        <tbody>
          <tr><th scope="row">The model’s own work (the first token, warm)</th><td className="edge-figure">{warm === null ? "Not timed" : ms(warm)}</td><td>Measured on the computer that made the bench</td></tr>
          <tr><th scope="row">A cold start, if the copy was idle (from a new process to the first token)</th><td className="edge-figure">{cold === null ? "Not timed" : ms(cold)}</td><td>Measured on the computer that made the bench, with this lab’s Python and PyTorch</td></tr>
          <tr><th scope="row">The lab’s own HTTP and the browser</th><td>{timing
            ? <>First token {timing.browser_first_token_ms === null ? "not received" : ms(timing.browser_first_token_ms)} on this browser’s clock; {timing.server?.time_to_first_token_ms == null ? "the server sent no measurement" : <>{ms(timing.server.time_to_first_token_ms)} on the server’s clock{timing.outside_server_ms !== null && <>, so {ms(timing.outside_server_ms)} outside the server’s clock</>}</>}.</>
            : recorded ? "Not measured with this recorded bench: its run is not in this lab. Open a bench of your own to time one." : "Press Time one Chat reply through the lab"}</td><td>{recorded ? "Not measured" : "Measured over the loopback (127.0.0.1), on this computer"}</td></tr>
          <tr><th scope="row">The network between the person and the machine</th><td className="edge-figure">{typed === null ? "—" : `${ms(typed)}${how.trim() ? ` (${how.trim()})` : ""}`}</td><td>Your figure, kept in this browser tab only</td></tr>
          {typed !== null && warm !== null && <tr><th scope="row">The wait for the first token if the machine were that far away</th><td className="edge-figure">{ms(withRoundTrip(typed, warm)!)} warm{cold !== null && `; ${ms(withRoundTrip(typed, cold)!)} from a new process`}</td><td>Worked out from your figure and the bench’s measurement (a sum)</td></tr>}
          <tr><th scope="row">Waiting behind other people’s requests</th><td>Not measured: the lab answers one request at a time</td><td>Unavailable</td></tr>
          <tr><th scope="row">A phone’s or another device’s processor</th><td>Not measured</td><td>Unavailable</td></tr>
          <tr><th scope="row">A hosting platform’s own start (its runtime, fetching the model)</th><td>Not measured here</td><td>Unavailable</td></tr>
        </tbody>
      </table>
    </TableScroll>
    <p>A <GlossaryTerm term="Round-trip time">round trip</GlossaryTerm> is the time for a request to reach a machine and the first reply to come back. To measure your own, you could time a small request to a server in the place you have in mind; the lab does not contact one.</p>
    {!recorded && <>
    <div className="edge-actions">
      <Explained action="edge.near.loopback">{control => <button {...control} type="button" className="button" disabled={loopback.isPending || prompt === null} onClick={() => loopback.mutate()}>Time one Chat reply through the lab</button>}</Explained>
    </div>
    {vocab.isPending && <Loading label="Reading the run’s tokens to write out the bench’s prompt" />}
    {vocab.isError && <p role="status">The run’s tokeniser could not be read, so the lab cannot write out the bench’s prompt to send through Chat.</p>}
    <div role="status" aria-live="polite" className="edge-status">
      {loopback.isPending && "Sending one reply through Chat…"}
      {timing && <>Sent the bench’s prompt as text, greedy, at most {bench.settings.max_new_tokens} tokens; the whole reply took {ms(timing.browser_total_ms)} on this browser’s clock{timing.stop_reason === "newline" ? ", ending at a new line as Chat does" : ""}.</>}
    </div>
    {loopback.isError && <ErrorState error={loopback.error} retry={() => loopback.mutate()} />}
    </>}
  </section>;
}
