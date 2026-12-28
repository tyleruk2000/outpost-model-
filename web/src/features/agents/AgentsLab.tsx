/**
 * Agents lab (`/agents`): a local model in a loop with a few safe tools, with nothing hidden.
 * Patterns side by side and the context of every call on the first tab; a planner, parallel
 * workers and a judge on the second. Nothing contacts Ollama until the person presses a button.
 */
import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useLocation } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { guideHref } from "../../content/guideSlugs";
import { connect, useOverview } from "./api";
import { PatternsTab } from "./PatternsTab";
import { BrowserTab } from "./BrowserTab";
import { ActorTab } from "./ActorTab";
import { GatewayTab } from "./GatewayTab";
import { McpTab } from "./McpTab";
import { SafetyTab } from "./SafetyTab";
import { ConnectPanel } from "./shared";
import { TeamTab } from "./TeamTab";
import { WorkflowsTab } from "./WorkflowsTab";
import "./agents.css";

export const agentsGuide = guideHref("docs/concepts/agents.md");

/** The loop every agent here is built from: a conceptual drawing, not data. */
function LoopDiagram() {
  return <figure className="ag-figure">
    <figcaption><strong>The loop around the model</strong> (a drawing of what the lab’s code does, not measured data)</figcaption>
    <ol className="ag-loop">
      <li><strong>Your task</strong> and the tool descriptions go into a request</li>
      <li><strong>The model</strong> reads the whole request and writes a reply: an answer, or a request for a tool</li>
      <li><strong>The host</strong> (the lab’s code) checks the request: is this tool allowed, are the arguments right?</li>
      <li><strong>The tool</strong> runs, and its result is added to the request</li>
      <li className="ag-loop__back">Back to the model with everything so far, until it answers or its budget runs out</li>
    </ol>
  </figure>;
}

export function AgentsLab() {
  const overview = useOverview();
  const link = useMutation({ mutationFn: connect });
  const [modelKey, setModel] = useState("");
  const { pathname } = useLocation();
  const team = pathname.startsWith("/agents/team");
  const flows = pathname.startsWith("/agents/workflows");
  const browsing = pathname.startsWith("/agents/browser");
  const sleeping = pathname.startsWith("/agents/actor");
  const mcpTab = pathname.startsWith("/agents/mcp");
  const gatewayTab = pathname.startsWith("/agents/gateway");
  const safetyTab = pathname.startsWith("/agents/safety");
  const model = link.data?.models.find(m => `${m.name}@${m.digest}` === modelKey);
  const running = !!overview.data?.active && ["running", "stopping"].includes(overview.data.active.state);
  return <Page title="Agents lab"
    lede={<>An agent is ordinary code that calls a <GlossaryTerm term="Language model">language model</GlossaryTerm> again and again and runs the tools the model asks for. Watch every request, tool call and result, and measure how often each way of doing it works.</>}
    actions={<Link className="button button--small" to={agentsGuide}>Agents lab guide</Link>}>
    {/* Shown once, on the first tab; the other tabs link back to it rather than repeat it. */}
    {team || flows || browsing || sleeping || mcpTab || gatewayTab || safetyTab ? <p className="ag-note"><Link to="/agents">What agents are for and the loop they share</Link> are on
      Patterns and context.</p> :
    <section className="ag-panel ag-intro" aria-labelledby="ag-intro">
      <h2 id="ag-intro">What this is for</h2>
      <p>A shop’s help chat that looks up your order, a coding assistant that reads files and runs tests, a research tool that searches and then
        writes a summary: each is an <GlossaryTerm term="Agent">agent</GlossaryTerm>. The language model in it only ever writes text. The program around it
        decides what that text is allowed to make happen. This lab makes that program small enough to read: one local model, three harmless tools,
        fixed tasks with known answers, and every byte sent and received saved.</p>
      <LoopDiagram />
      <p className="ag-note">The model here is whatever you have installed in Ollama on this computer. Small models often fail at choosing tools: the lab
        shows those failures as they happened, because they are what agent code has to handle.</p>
    </section>}
    <nav className="ag-tabs" aria-label="Agents lab views">
      <Link className="button" to="/agents" aria-current={!team && !flows && !browsing && !sleeping && !mcpTab && !gatewayTab && !safetyTab ? "page" : undefined}>Patterns and context</Link>
      <Link className="button" to="/agents/team" aria-current={team ? "page" : undefined}>Planner, workers and judge</Link>
      <Link className="button" to="/agents/workflows" aria-current={flows ? "page" : undefined}>Workflows</Link>
      <Link className="button" to="/agents/browser" aria-current={browsing ? "page" : undefined}>Browser agent</Link>
      <Link className="button" to="/agents/actor" aria-current={sleeping ? "page" : undefined}>An agent that sleeps</Link>
      <Link className="button" to="/agents/mcp" aria-current={mcpTab ? "page" : undefined}>MCP and code mode</Link>
      <Link className="button" to="/agents/gateway" aria-current={gatewayTab ? "page" : undefined}>A gateway</Link>
      <Link className="button" to="/agents/safety" aria-current={safetyTab ? "page" : undefined}>When text gives orders</Link>
    </nav>
    {overview.isPending ? <Loading label="Opening the agents lab" />
      : overview.isError ? <ErrorState error={overview.error} retry={() => void overview.refetch()} />
        : <>
          <ConnectPanel connection={link.data} pending={link.isPending} error={link.error} onConnect={() => link.mutate()}
            modelKey={modelKey} onModel={setModel} disabled={running} headingId="ag-connect" />
          {team ? <TeamTab overview={overview.data} connection={link.data} model={model} />
            : flows ? <WorkflowsTab overview={overview.data} connection={link.data} model={model} />
              : browsing ? <BrowserTab overview={overview.data} connection={link.data} model={model} />
              : sleeping ? <ActorTab overview={overview.data} connection={link.data} model={model} />
              : mcpTab ? <McpTab overview={overview.data} connection={link.data} model={model} />
              : gatewayTab ? <GatewayTab overview={overview.data} connection={link.data} model={model} />
              : safetyTab ? <SafetyTab overview={overview.data} connection={link.data} model={model} />
              : <PatternsTab overview={overview.data} connection={link.data} model={model} />}
        </>}
  </Page>;
}
