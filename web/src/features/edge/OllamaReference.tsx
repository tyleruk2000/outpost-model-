/**
 * Section 9: an Ollama model for reference, collapsed. Opening it contacts nothing: the
 * model list comes from the Agents lab's Connect, and the reply from
 * `POST /api/edge/ollama-reference`, each only from the person's button. The reply is kept
 * on this page beside the bench; the saved bench is not changed.
 */
import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { formatBytes, formatCount, formatDuration } from "../../components/format";
import { OllamaLocalOnly } from "../../components/OllamaLocalOnly";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { listOllamaModels, ollamaTokensPerSecond, timeOllamaReply, type OllamaReferenceReply } from "./edgeApi";
import { ms } from "./edgeMath";

const nanoseconds = (value: number | null) => value === null ? "Not reported" : formatDuration(value, "ns");

export function ReferenceFigures({ reply }: { reply: OllamaReferenceReply }) {
  const rate = ollamaTokensPerSecond(reply.metrics);
  const memory = reply.memory_after ?? reply.memory_before;
  const rows: [string, string, string][] = [
    ["Load time (load_duration)", `${nanoseconds(reply.metrics.load_duration)}. ${reply.loaded_before ? "Ollama listed the model as loaded before the reply" : "Ollama did not list the model as loaded before the reply"}. Listed or not, this load time is Ollama’s own figure for this reply.`, "Reported by Ollama"],
    ["Reading the prompt (prompt_eval_duration)", `${nanoseconds(reply.metrics.prompt_eval_duration)} for ${reply.metrics.prompt_eval_count === null ? "a number of tokens it did not report" : `${formatCount(reply.metrics.prompt_eval_count)} tokens`}`, "Reported by Ollama"],
    ["Tokens written a second (eval_count over eval_duration)", rate === null ? "Not reported" : `${formatCount(Math.round(rate))} (${formatCount(reply.metrics.eval_count ?? 0)} tokens in ${nanoseconds(reply.metrics.eval_duration)})`, "Worked out from figures reported by Ollama"],
    ["Whole reply (total_duration)", nanoseconds(reply.metrics.total_duration), "Reported by Ollama"],
    ["Memory (size, and size_vram on the graphics processor)", memory ? `${memory.size === null ? "not reported" : formatBytes(memory.size)}; ${memory.size_vram === null ? "not reported" : formatBytes(memory.size_vram)}` : "Not listed by Ollama", "Reported by Ollama"],
    ["Model size and number format (parameter_size, quantization_level)", `${reply.details.parameter_size ?? "not reported"}; ${reply.details.quantization_level ?? "not reported"}`, "Reported by Ollama"],
    ["First text and whole reply on the lab’s clock", `${reply.lab_clock.first_token_ms === null ? "no text" : ms(reply.lab_clock.first_token_ms)}; ${ms(reply.lab_clock.total_ms)}`, "Measured by the lab server, over the loopback"],
  ];
  return <TableScroll label={`One reply from ${reply.model}`}>
    <table className="data-table teaching-table">
      <caption>One reply from {reply.model}, at {reply.made_at.replace("T", " ").slice(0, 16)}</caption>
      <thead><tr><th scope="col">Figure</th><th scope="col">Value</th><th scope="col">Label</th></tr></thead>
      <tbody>{rows.map(([name, value, label]) => <tr key={name}><th scope="row">{name}</th><td>{value}</td><td>{label}</td></tr>)}</tbody>
    </table>
  </TableScroll>;
}

export function OllamaReference() {
  const [model, setModel] = useState("");
  const [prompt, setPrompt] = useState("Being ready means");
  const look = useMutation({ mutationFn: listOllamaModels });
  const time = useMutation({ mutationFn: () => timeOllamaReply(chosen, prompt) });
  const models = look.data?.local_only_attested ? look.data.models : [];
  const chosen = models.some(entry => entry.name === model) ? model : models[0]?.name ?? "";
  return <section className="edge-section" aria-labelledby="edge-ollama-heading">
    <h2 id="edge-ollama-heading">An Ollama model for reference</h2>
    <details>
      <summary>Time one reply in a model Ollama runs</summary>
      <div>
        <p>One reply from a model you already have in Ollama, timed once, puts another program’s figures beside your GPT’s, each labelled as Ollama reported it. Opening this contacts nothing; the lab asks Ollama only when you press a button, never downloads or unloads a model, and keeps the reply on this page only. There is no quality figure: Ollama’s model has another <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm> and was trained on other text, so its loss and your GPT’s mean nothing side by side.</p>
        <div className="edge-actions">
          <Explained action="edge.ollama.look">{control => <button {...control} type="button" className="button" disabled={look.isPending} onClick={() => look.mutate()}>List Ollama’s models</button>}</Explained>
        </div>
        {look.isPending && <Loading label="Asking the Ollama on this computer for its models" />}
        {look.isError && <ErrorState error={look.error} retry={() => look.mutate()} />}
        {look.data && !look.data.local_only_attested && <OllamaLocalOnly title="Reference replies need one setting first"
          check="Reload this page, open Time one reply in a model Ollama runs and press List Ollama’s models again: this box is gone and, if Ollama lists a local model, Time one reply in Ollama is offered." />}
        {look.data?.local_only_attested && !models.length && <p role="status">Ollama answered but lists no local model. The lab never downloads one; install one with Ollama yourself if you want a reference.</p>}
        {models.length > 0 && <form className="edge-fields" onSubmit={event => { event.preventDefault(); if (chosen && prompt.trim()) time.mutate(); }}>
          <Explained id="edge.ollama.model">{control => <label>Ollama model<select {...control} value={chosen} onChange={event => setModel(event.target.value)}>
            {models.map(entry => <option key={entry.name} value={entry.name}>{[entry.name, entry.parameter_size, entry.quantization].filter(Boolean).join(" · ")}</option>)}
          </select></label>}</Explained>
          <Explained id="edge.ollama.prompt">{control => <label>Prompt for Ollama<input {...control} type="text" maxLength={2000} value={prompt} onChange={event => setPrompt(event.target.value)} /></label>}</Explained>
          <div className="edge-actions edge-wide">
            <Explained action="edge.ollama.time">{control => <button {...control} className="button" disabled={time.isPending || !prompt.trim()}>Time one reply in Ollama</button>}</Explained>
          </div>
        </form>}
        <div role="status" aria-live="polite" className="edge-status">{time.isPending && "Waiting for Ollama’s reply. It can take up to 7 minutes in all and cannot be stopped from here."}</div>
        {time.isError && <ErrorState error={time.error} retry={() => time.mutate()} />}
        {time.data && <>
          <ReferenceFigures reply={time.data} />
          <p className="edge-caption">Not saved: this reply is kept on this page only, and the saved bench is unchanged. Reply: “{time.data.reply.content}”.</p>
        </>}
      </div>
    </details>
  </section>;
}
