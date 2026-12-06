/** Plain-words descriptions of each pattern as the lab's code does it (server/modellab/agents/runner.py). */
import type { PatternId } from "./api";

export interface PatternText { flow: string[]; loops: boolean; use: string; avoid: string; fails: string }

export const PATTERN_TEXT: Record<PatternId, PatternText> = {
  fixed: {
    flow: ["The code calls the tools the task needs, in an order written in advance", "The code puts the results into one message",
      "One model call writes the answer; it is offered no tools"],
    loops: false,
    use: "When the steps are known in advance. It is the baseline every other pattern is compared with here.",
    avoid: "When the steps depend on what an earlier result says, so nobody can write them down in advance.",
    fails: "It cannot adapt: a task the code did not foresee gets the wrong steps. Text inside a tool result cannot make it call anything, because the model is offered no tools.",
  },
  tool_loop: {
    flow: ["Send the instructions, the task and the tool definitions", "The model replies with a tool request or with an answer",
      "The host checks the request and, if allowed, runs the tool", "Add the request and the result, and send everything again"],
    loops: true,
    use: "When the model has to decide which tool to use next from what it has seen so far.",
    avoid: "When a fixed sequence would do: every round sends the whole conversation again, so tokens and time grow with each step.",
    fails: "Answering without using a tool, asking for a tool that does not exist, wrong arguments, the same request again and again until the budget runs out, and obeying instructions that arrive inside a tool result.",
  },
  react: {
    flow: ["Send instructions that describe the tools in text and the Thought, Action, Action Input format",
      "The model writes a thought and an action as plain text", "The host reads the action out of the text, checks it and runs it",
      "Send back “Observation: …” and repeat until a Final Answer line"],
    loops: true,
    use: "With a model or service that has no tool-calling field, or when you want the model’s stated reason beside each action.",
    avoid: "When native tool calling is available: reading actions out of free text is fragile, and the written thought is not a record of how the model computed its choice.",
    fails: "Broken format (no Action line, arguments that are not JSON), inventing its own observation, and a final answer that ignores the observations.",
  },
  plan_execute: {
    flow: ["A planner call writes the steps as JSON (Ollama is given a schema for it)", "The code checks the plan; each step then gets its own short tool loop, with the results so far",
      "A writer call turns the step results into the answer"],
    loops: false,
    use: "When a task splits into steps that can be listed up front, and you want to check or approve the plan before anything runs.",
    avoid: "For a short task: the planner and writer calls cost tokens and time even when one loop would do.",
    fails: "A plan that is not valid JSON, a step that is wrong or missing, and a wrong early result carried into every later step (a compounding error).",
  },
};
