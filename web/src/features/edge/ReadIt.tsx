/**
 * Section 10: read it. The saved `bench.json`, the exact request each child process was
 * sent, the code that makes the variants and times the ladder, and a `curl` command that
 * starts the same bench through the lab's own route. Each part is behind a disclosure.
 */
import { CodeExcerpt } from "../../components/CodeExcerpt";
import type { Bench } from "./edgeApi";

/** The body `POST /api/edge/benches` would need to make this bench again. */
export function startBody(bench: Bench): Record<string, unknown> {
  const body: Record<string, unknown> = { run_ids: bench.runs.map(run => run.run_id), step: bench.runs[0]!.step,
    device: bench.settings.device, threads: bench.settings.threads };
  if (bench.runs.some(run => run.private)) body.confirm_private = true;
  return body;
}

export function curlCommand(bench: Bench, origin: string): string {
  return `curl -X POST ${origin}/api/edge/benches -H 'content-type: application/json' -d '${JSON.stringify(startBody(bench))}'`;
}

/** `recorded`: a bench recorded elsewhere; its runs are not in this lab, so the command to make it again is left out. */
export function ReadIt({ bench, recorded = false }: { bench: Bench; recorded?: boolean }) {
  const run = bench.runs[0]!;
  const quality = bench.quality[run.run_id];
  const requests = bench.variants.map(variant => ({
    variant,
    timing: variant.timing?.request,
    quality: quality && !("unavailable" in quality) ? quality.variants[variant.id]?.request : undefined,
  })).filter(entry => entry.timing || entry.quality);
  return <section className="edge-section" aria-labelledby="edge-read-heading">
    <h2 id="edge-read-heading">Read it</h2>
    <details>
      <summary>The saved bench.json</summary>
      <div><pre tabIndex={0} aria-label="bench.json">{JSON.stringify(bench, null, 1)}</pre></div>
    </details>
    <details>
      <summary>The exact request each process was sent</summary>
      <div>
        <p>Each process receives one request as JSON after it says it is ready, then the variant’s file and, for quality, the held-back windows as bytes, which are not shown here.</p>
        {requests.length ? requests.map(({ variant, timing, quality: asked }) => <div key={variant.id} className="edge-part">
          <h3>{variant.label}</h3>
          {timing && <pre tabIndex={0} aria-label={`${variant.label}: the timing request`}>{JSON.stringify(timing)}</pre>}
          {asked && <pre tabIndex={0} aria-label={`${variant.label}: the quality request`}>{JSON.stringify(asked)}</pre>}
        </div>) : <p role="status">This bench was made before the lab kept each request, so it does not hold them.</p>}
      </div>
    </details>
    <details>
      <summary>The code</summary>
      <div>
        <CodeExcerpt name="edge_variants" disclosureTitle="One trained model in five number formats, and an 8-bit compute copy" />
        <CodeExcerpt name="quantise_affine" disclosureTitle="Storing weights in 8 or 4 bits" />
        <CodeExcerpt name="edge_ladder" disclosureTitle="Timing a cold start in a new process, rung by rung" />
      </div>
    </details>
    {!recorded && <details>
      <summary>Start the same bench from a terminal</summary>
      <div>
        <p>This asks the lab on this computer to make the same bench again, with the same runs, step, device and threads. It runs the same new processes and writes a new bench.{bench.settings.prompt_source === "typed" ? " This bench’s prompt was typed, and the bench keeps its tokens, not the text: add it to the command as \"prompt\"." : " Without a prompt it uses the run’s held-back text, as this bench did."}</p>
        <pre tabIndex={0} aria-label="curl command">{curlCommand(bench, window.location.origin)}</pre>
      </div>
    </details>}
  </section>;
}
