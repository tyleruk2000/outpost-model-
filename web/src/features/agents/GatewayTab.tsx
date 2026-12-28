/**
 * A gateway (`/agents/gateway`, lab-4gh.8): one place in front of the local Ollama that
 * every model call goes through, with a request log, an exact-match cache, a rate limit per
 * caller, time limits per attempt and overall, and a fallback to a second model. The
 * gateway is code in the lab's own server (`server/modellab/agents/gateway/`).
 *
 * Opening the tab reads `GET /api/gateway`, the log and the kept experiments (files and
 * memory); it sends no chat, and only a running experiment's record is read again on a
 * timer. Saving the settings sends nothing. Only a Send button (to the front door, which
 * contacts Ollama on a miss) or a Start button (an experiment) makes the gateway contact
 * Ollama.
 *
 * The sections are one list, numbered in order after Connect, so a later phase adds its
 * sections by adding entries where the design puts them without renumbering anything by
 * hand. Phase 5 added the real runs (after the experiments) and the same idea elsewhere
 * (before the terminal); both are fixed content and read nothing from the lab.
 */
import { useState, type ReactNode } from "react";
import { ApiError } from "../../api/client";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState, Loading } from "../../components/StateViews";
import { formatCount } from "../../components/format";
import type { Connection, Overview } from "./api";
import { type GatewayOverview, useGateway } from "./gatewayApi";
import { GatewayDiagram } from "./GatewayDiagram";
import { GatewayCost } from "./GatewayCost";
import { GatewayElsewhere } from "./GatewayElsewhere";
import { GatewayExperiments } from "./GatewayExperiments";
import { damageWords, GatewayLog } from "./GatewayLog";
import { GatewayRecorded } from "./GatewayRecorded";
import { GatewaySame } from "./GatewaySame";
import { GatewaySend, type Sent } from "./GatewaySend";
import { GatewaySettingsForm } from "./GatewaySettings";
import { GatewayTerminal } from "./GatewayTerminal";
import { ttlWords } from "./gatewayWords";
import "./gateway.css";

/** One section of the tab: its id (the heading's), its title, and what it draws. */
export interface GatewaySection { id: string; title: string; body: ReactNode }

function Purpose({ gateway }: { gateway: GatewayOverview }) {
  const s = gateway.settings;
  return <>
    <p>A small company has three programs that call a <GlossaryTerm term="Language model">language model</GlossaryTerm>: a help page on its website, a tool its support staff use, and a nightly
      script that writes summaries. Each calls the model directly. In one month the help page is asked the same question hundreds of times a day,
      and every answer is paid for and waited for; a bug sends the nightly script’s request in a loop and spends the quota, so the help page is
      refused; the model is slow one afternoon and the help page hangs, because nothing says how long to wait; and nobody can say which program
      spent the money, because nothing kept a record.</p>
    <p>The usual answer is to send every model call through one place in front of the models: an <GlossaryTerm term="AI gateway">AI gateway</GlossaryTerm>.
      It keeps a <GlossaryTerm term="Request log">request log</GlossaryTerm> of every request; answers a request it has seen before from a kept copy,
      an <GlossaryTerm term="Exact-match cache">exact-match cache</GlossaryTerm> whose copies expire after their{" "}
      <GlossaryTerm term="Time to live">time to live</GlossaryTerm>; refuses a caller that asks too often, a{" "}
      <GlossaryTerm term="Rate limit">rate limit</GlossaryTerm> kept as a <GlossaryTerm term="Token bucket">bucket of permits</GlossaryTerm> per caller,
      with a <GlossaryTerm term="Retry-After">Retry-After</GlossaryTerm> time; gives each request a{" "}
      <GlossaryTerm term="Time limit">time limit</GlossaryTerm>; and when a model fails or is too slow, tries a{" "}
      <GlossaryTerm term="Fallback">fallback</GlossaryTerm>. The people who set one up run several programs that call models; everyone whose
      program goes through it gets faster repeats, a clear refusal instead of a hang, and a record of what was spent.</p>
    <p>This lab’s gateway is real code in the lab’s own server, in front of the Ollama on this computer. Its settings now: the cache is
      {" "}{s.cache.on ? `on, keeping replies for ${ttlWords(s.cache.ttl_seconds)}` : "off"}; each caller’s bucket holds {s.limit.capacity}{" "}
      {s.limit.capacity === 1 ? "permit" : "permits"} and gains one every {s.limit.refill_seconds} s; each attempt may take {s.limits.attempt_seconds} s and
      a whole request {s.limits.overall_seconds} s; {s.route ? `the first model is ${s.route.first.name}${s.route.fallback ? ` and the fallback ${s.route.fallback.name}` : ", with no fallback"}` : "no model is routed yet"}.</p>
    <p className="ag-note">The lab’s other screens call Ollama directly; only requests sent to this gateway go through it. In this lab a
      {" "}<GlossaryTerm term="Token">token</GlossaryTerm> is always a model’s token: what the bucket holds are called permits.</p>
    <GatewayDiagram />
  </>;
}

export function GatewayTab({ overview, connection }: { overview: Overview; connection: Connection | undefined; model: Connection["models"][number] | undefined }) {
  const gateway = useGateway();
  const [sends, setSends] = useState<Sent[]>([]);
  if (gateway.isPending) return <Loading label="Reading the gateway’s settings and records" />;
  // From another computer every gateway route answers 403 (local_only.py): trying again from there cannot help, so the tab says what it is instead.
  if (gateway.isError && gateway.error instanceof ApiError && gateway.error.code === "gateway_this_computer_only") return <section className="ag-panel" aria-labelledby="ag-gw-elsewhere-only">
    <h2 id="ag-gw-elsewhere-only">A gateway, on this computer only</h2>
    <p>This tab teaches an AI gateway: one place in front of the local model that every call goes through, with a request log, a cache, a rate limit,
      time limits and a fallback. Open it in a browser on the computer the lab runs on to use it; the rest of the lab works from here as before.</p>
    <ErrorState error={gateway.error} />
  </section>;
  if (gateway.isError) return <ErrorState error={gateway.error} retry={() => void gateway.refetch()} />;
  const g = gateway.data;
  const sentHere = new Set(sends.map(s => s.exchange.headers["x-gateway-request"]).filter((id): id is string => !!id));
  const locked = g.experiment ? "A gateway experiment is running, so the settings cannot change until it ends." : null;
  const damage = damageWords(g);
  const origin = typeof window === "undefined" ? "" : window.location.origin;

  const sections: GatewaySection[] = [
    { id: "ag-gw-what", title: "What a gateway is for", body: <Purpose gateway={g} /> },
    { id: "ag-gw-settings", title: "The gateway’s settings", body: <>
      <GatewaySettingsForm gateway={g} connection={connection} locked={locked} />
      <p className="ag-note">The front door’s address and a curl command are under <a href="#ag-gw-terminal">Try it from a terminal</a>.</p>
    </> },
    { id: "ag-gw-send", title: "Send one request", body: <>
      {connection && !connection.local_only_attested && <p className="note">The lab has not been told that Ollama’s cloud features are off (the steps
        are under Connect). Until it is, the gateway refuses every miss with 403 before sending anything; a hit is still answered from the cache.</p>}
      <GatewaySend gateway={g} sends={sends} onSent={sent => setSends(old => [...old, sent])} />
    </> },
    { id: "ag-gw-experiments", title: "Experiments", body: <GatewayExperiments gateway={g} connection={connection} agents={overview.active} /> },
    { id: "ag-gw-measured", title: "Measured on a busy computer", body: <GatewayRecorded /> },
    { id: "ag-gw-same", title: "What counts as the same", body: <GatewaySame sends={sends} version={connection?.version ?? null} /> },
    { id: "ag-gw-log", title: "The request log", body: <GatewayLog gateway={g} sentHere={sentHere} /> },
    { id: "ag-gw-cost", title: "Cost", body: <GatewayCost gateway={g} /> },
    { id: "ag-gw-elsewhere", title: "The same idea elsewhere", body: <GatewayElsewhere /> },
    { id: "ag-gw-terminal", title: "Try it from a terminal", body: <GatewayTerminal gateway={g} origin={origin} /> },
  ];

  return <>
    {damage.length > 0 && <p className="note" role="note">Part of the gateway’s records is damaged ({damage.join("; ")}). Requests are still answered;
      {" "}<a href="#ag-gw-log">The request log</a> says more and offers Delete the gateway’s records.</p>}
    {locked && <p className="note">{locked}</p>}
    {sections.map((section, i) => <section key={section.id} className="ag-panel" aria-labelledby={section.id}>
      <h2 id={section.id}>{i + 2}. {section.title}</h2>
      {section.body}
    </section>)}
    <p className="ag-note">The gateway keeps at most {formatCount(g.limits.cache_entries)} replies, {formatCount(g.limits.log_lines)} log lines and
      buckets for {formatCount(g.limits.callers)} callers besides the lab’s own, and sends at most {formatCount(g.limits.in_flight)} attempts to Ollama at once.</p>
  </>;
}
