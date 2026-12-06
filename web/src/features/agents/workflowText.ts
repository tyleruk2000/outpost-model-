/**
 * Plain words for each workflow as the lab's code does it (server/modellab/agents/workflows.py),
 * and the source's own words where a claim is about practice outside the lab. Every quotation
 * is from Anthropic's "Building effective agents" (19 December 2024), read on 6 December 2026,
 * except the approval point's, which names OpenAI's "A practical guide to building agents".
 */
import type { WorkflowId } from "./api";

export const ANTHROPIC = {
  label: "Anthropic, “Building effective agents” (2024)",
  href: "https://www.anthropic.com/engineering/building-effective-agents",
};

export const TEMPORAL = {
  label: "Temporal documentation (read 6 December 2026)",
  href: "https://docs.temporal.io/temporal",
};

export interface WorkflowText {
  /** The source's own definition or advice, quoted exactly. */
  quote: string;
  /** Where the quotation is from, when it is not Anthropic's article. */
  source?: { label: string; href: string };
  /** What the lab's code does, step by step. */
  here: string;
  use: string;
  avoid: string;
  fails: string;
  /** What it costs against one call, in calls; the screen shows tokens and time from runs. */
  cost: string;
  evaluate: string;
}

export const WORKFLOW_ORDER: WorkflowId[] = ["single", "chain", "routing", "sections", "votes", "evaluator", "approval", "durable"];

export const WORKFLOW_TEXT: Record<WorkflowId, WorkflowText> = {
  single: {
    quote: "“optimizing single LLM calls with retrieval and in-context examples is usually enough”",
    here: "The code reads the notes or file the question needs (retrieval done by code), puts them in one request with the question, and one call answers. The model is offered no tools and does its own arithmetic.",
    use: "First, on every task: it is the cheapest thing that might work, and every other workflow is measured against it.",
    avoid: "When the measured pass rate is too low and a more structured workflow measurably does better on the same task.",
    fails: "Arithmetic done in its head can be wrong; it has nothing to catch its own mistake.",
    cost: "One model call.",
    evaluate: "Its pass rate over repeats on each task is the baseline for the table below.",
  },
  chain: {
    quote: "“Prompt chaining decomposes a task into a sequence of steps, where each LLM call processes the output of the previous one.” The source adds that you can add “programmatic checks” (its drawing calls one a gate) “on any intermediate steps to ensure that the process is still on track.”",
    here: "Call 1 lists the numbers in the facts as JSON. Gate 1 checks each one appears in the facts. Call 2 writes the arithmetic. Gate 2 checks it uses only those numbers, and the calculator (code) works it out. Call 3 writes the sentence. Gate 3 checks it keeps the result.",
    use: "“This workflow is ideal for situations where the task can be easily and cleanly decomposed into fixed subtasks.” Here: when each step is small enough to check in code.",
    avoid: "When the steps cannot be fixed in advance, or when one call already passes: each step adds a call and its time.",
    fails: "A wrong intermediate result is carried into every later step unless a gate stops it. A gate stops only what it was written to check: a wrong number that does appear in the facts passes Gate 1. A gate can also stop a right step: Gate 2 refuses any number call 1 did not list, so (48 + 36) / 2, which gives the right 42, is stopped because 2 was not listed.",
    cost: "Three model calls instead of one, each with a shorter job.",
    evaluate: "Pass rate over repeats, and how often each gate stopped a run. Break a step on purpose to see a gate catch it.",
  },
  routing: {
    quote: "“Routing classifies an input and directs it to a specialized followup task.”",
    here: "Call 1 chooses one of three routes as JSON (Ollama is given the allowed names). The code then runs that route's specialised prompt with only that route's notes. The code compares the route with the one the task was written for.",
    use: "“Routing works well for complex tasks where there are distinct categories that are better handled separately”, where the classification itself can be done accurately.",
    avoid: "When the categories overlap, or one prompt with all the facts already passes: a misroute leaves the second call without the facts it needs.",
    fails: "A misroute: the question goes to a prompt whose notes cannot answer it. Nothing in the workflow catches it; the answer is wrong or says it cannot know. Try the task written to provoke it.",
    cost: "Two model calls: the classifier, then the route. A misroute spends both and still fails.",
    evaluate: "Two numbers: how often the route was right, and the pass rate. A right route with a wrong answer and a wrong route are different failures.",
  },
  sections: {
    quote: "“Sectioning: Breaking a task into independent subtasks run in parallel.”",
    here: "The code splits the three-question task into its three fixed parts, reads each part's facts, and sends one call per part at the same time (up to three). The code joins the answers. No model decides the parts.",
    use: "When the parts are known in advance and do not depend on each other.",
    avoid: "When one part needs another's result, or when the parts are not known until the input is read: then a planner has to decide them (orchestrator-workers, on the Planner, workers and judge tab).",
    fails: "One part's call fails and its answer is missing from the joined whole. Sending at once saves time only if Ollama works on the calls at once; the screen measures whether it did.",
    cost: "One call per part. Each sees only its own facts, so each request is shorter than one request with everything.",
    evaluate: "Each part is checked on its own, then the whole. Compare the time with the single call on the same task.",
  },
  votes: {
    quote: "“Voting: Running the same task multiple times to get diverse outputs.”",
    here: "The same call is sent three or five times with different seeds, at most three at once. The lab sets no temperature, so Ollama uses the model's own default; a seed only changes the answer when that default lets the model pick among likely words at random. The code reads the number after “Answer:” in each and takes the one given by more than half; otherwise there is no answer.",
    use: "“when multiple perspectives or attempts are needed for higher confidence results.” Here: when single answers vary from run to run.",
    avoid: "When the model makes the same mistake every time: votes that agree on a wrong answer give a confident wrong answer.",
    fails: "No majority, or a majority for a wrong number. More votes cost more and can outvote only errors that vary between tries.",
    cost: "Three or five model calls instead of one.",
    evaluate: "Pass rate of the majority against the pass rate of single votes, from the same runs: the vote table shows each one.",
  },
  evaluator: {
    quote: "“one LLM call generates a response while another provides evaluation and feedback in a loop”.",
    here: "A generator writes a draft with its arithmetic. An evaluator replies with JSON: approved, and feedback. If not approved, the generator gets the feedback and writes again, for at most the rounds you set. The code also checks every draft against the known answer, which the evaluator never sees.",
    use: "“This workflow is particularly effective when we have clear evaluation criteria”, and when “iterative refinement provides measurable value”.",
    avoid: "When the evaluator is no better at checking than the generator is at answering: it can approve a wrong draft or reject a right one.",
    fails: "An evaluator that approves a wrong answer ends the loop with that answer. Start from a wrong first draft on purpose to test the evaluator itself.",
    cost: "Two calls per round, up to the rounds you set.",
    evaluate: "The code grades the evaluator: each verdict beside the code's check of the same draft, and the count of wrong drafts it approved.",
  },
  approval: {
    quote: "Agents “can then pause for human feedback at checkpoints or when encountering blockers.”",
    here: "The code reads the facts, one call writes one line for the garden's notes, a gate checks it is one short line, and then the run stops. The exact action waits in the run's saved record until you approve or reject it. Approving writes the line to the run's own notes.txt, once.",
    use: "Before an action that changes something. OpenAI’s “A practical guide to building agents” (read 6 December 2026): “Actions that are sensitive, irreversible, or have high stakes should trigger human oversight until confidence in the agent’s reliability grows.”",
    avoid: "For steps that only read: they change nothing, so there is nothing to approve, and each approval costs the person’s time.",
    fails: "A person approves without reading. The screen shows the exact action and its argument, not a summary.",
    cost: "One model call, and however long the person takes. The wait is not counted in the run's time.",
    evaluate: "Whether the written line is right (code check) and whether anything was written without approval (the file is only written by the approval route).",
  },
  durable: {
    quote: "“Durable Execution preserves the state and progress of a Workflow Execution as it runs, so that after a failure the Workflow Execution resumes where it left off.”",
    source: TEMPORAL,
    here: "The prompt chain (three calls, each checked by a gate), then the code writes the answer to the run’s notes.txt. After each call the code adds an entry to the run’s journal: the step’s name, a fingerprint (SHA-256) of its exact inputs, its output and what it cost. Before the write it records an idempotency key: a label that lets the write recognise a repeat of itself. Choose where to interrupt the run; Resume runs the code again from the top, but a step already in the journal is replayed: its saved output is used and no call is sent.",
    use: "When a workflow is long, costly, or waits for people, so that starting again after a crash would repeat model calls, or repeat an action that changes something.",
    avoid: "For one short call: there is little to save, and the journal costs a file write after every step.",
    fails: "Replay is only safe when the code makes the same requests from the same inputs. If a step’s inputs changed (the facts or the code), the lab refuses to replay it and the resume stops there. A write with no key is done again on a retry: try Resume without the journal on a run interrupted after the write.",
    cost: "The chain’s three calls, once in all: a resume sends only the steps not yet in the journal. One small file write per step.",
    evaluate: "After a resume: calls sent across both attempts (three), lines in notes.txt carrying the key (one), and the same final answer as an uninterrupted run.",
  },
};

/** Orchestrator-workers runs on the team tab; this is how it differs from fixed sections. */
export const ORCHESTRATOR_QUOTE = "“subtasks aren't pre-defined, but determined by the orchestrator based on the specific input.”";
