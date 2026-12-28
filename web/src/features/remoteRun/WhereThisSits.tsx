/**
 * Part 1 of Train → Run elsewhere (lab-4gh.10, phase 5): where this lesson sits. Who trains
 * an adapter on one machine and runs it on another's, what stays fixed and what moves, what
 * has and has not been run on the Mac the lesson was built on, and the path itself as a
 * process flow from the server's own list of steps (`journeyFlow.ts`), each box marked with
 * what this lab's records hold. Local: the route reads receipts and reports only.
 */
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowNode } from "../../components/processFlow/types";
import { GUIDE, type RemoteRunJourney, remoteRunJourneyQuery } from "./api";
import { journeyFlow, WHERE_WORDS } from "./journeyFlow";

function detailFor(journey: RemoteRunJourney) {
  return (node: FlowNode) => {
    const step = journey.steps.find(item => item.id === node.id);
    if (!step) return null;
    return <div className="run-elsewhere__step">
      <p><strong>Runs on:</strong> {WHERE_WORDS[step.where]}.</p>
      <p><strong>What the code does:</strong> {step.does}</p>
      <p><strong>This lab's records:</strong> {step.note}</p>
    </div>;
  };
}

export function WhereThisSits() {
  const query = useQuery(remoteRunJourneyQuery);
  const record = query.data ? journeyFlow(query.data) : undefined;
  return <section className="run-elsewhere__section" aria-labelledby="run-elsewhere-where">
    <h2 id="run-elsewhere-where">Where this sits</h2>
    <p>
      A small team with a few hundred examples of the answers it wants, and no wish to run its own graphics cards,
      can train an <GlossaryTerm term="LoRA">adapter</GlossaryTerm> on a machine it controls and upload only that
      file to a provider that already serves the <GlossaryTerm term="Base model">base model</GlossaryTerm>.
      This lesson does that with <GlossaryTerm term="Workers AI">Workers AI</GlossaryTerm>, Cloudflare's <GlossaryTerm term="Serverless inference">serverless
      inference</GlossaryTerm> service.
    </p>
    <p>
      What stays fixed is the base: Mistral 7B Instruct v0.2, the lab's downloaded copy on this side and Cloudflare's
      own copy on the other. What moves is the adapter alone: two files, about 6.8 MB worked out from the base's shapes
      (not measured), beside a base of 14.5 GB. The lab cannot see inside Cloudflare's copy; it can only compare what
      comes back.
    </p>
    <p>
      When this part was written, on 28 December 2026, no Mistral adapter had been trained on the Mac the lesson was
      built on: its one probe, meant to time a single update, was stopped by its memory guard while the model was still
      loading. So no
      adapter from this lab has been exported for real, checked on the real base or sent to Cloudflare. The export and
      its checks have run in the lab's tests on its test adapter, which is not a real model, and the deploy and the
      comparison only against the lab's stand-in for Cloudflare.
    </p>
    <ProcessFlow label="From training here to running there" record={record} loading="Reading this lab's records"
      error={query.isError ? query.error : undefined} retry={() => void query.refetch()}
      empty={{ title: "No steps to show", hint: "The server sent an empty list of steps." }}
      detail={query.data ? detailFor(query.data) : undefined} />
    <p><Link to={GUIDE}>Read the guide to running an adapter elsewhere</Link>, with each step's commands and what has and has not been measured.</p>
  </section>;
}
