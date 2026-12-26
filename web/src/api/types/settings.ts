// ---------------------------------------------------------------- settings and the local chat API

/** The saved settings returned by GET and PUT /api/settings (settings.py). */
export interface LabSettings {
  archive_dir?: string | null;
  openai_api: boolean;
  /** Whether the lab's MCP server answers at /mcp (mcp_server/endpoint.py). Off by default. */
  mcp_server: boolean;
}

/** One entry of the MCP server's in-memory call log (mcp_server/calls.py). Method, tool and
 * arguments are what the caller sent, cut short: show them as text only. */
export interface McpCall {
  at: string;
  from: "this computer" | "network" | "agents tab";
  method: string | null;
  tool: string | null;
  arguments: string | null;
  outcome: "answered" | "refused" | "error" | "switched on" | "switched off";
  reason: string | null;
  status: number | null;
  bytes: number;
  ms: number;
}

/** GET /api/mcp-server (mcp_server/calls.py state). */
export interface McpServerState {
  enabled: boolean;
  network: boolean;
  token_required: boolean;
  /** The lab runs in a container (MODELLAB_CONTAINER=1): a program on the host is not "this computer". */
  container: boolean;
  path: "/mcp";
  kept: number;
  kept_in_memory: true;
  since: string;
  calls: McpCall[];
}

export interface PrivateModelWarning {
  code: "private_training_data";
  dataset_id: string;
  dataset_name: string;
  message: string;
}

/** Names served at GET /v1/models (openai/routes.py). */
export interface ChatApiModels {
  object: "list";
  data: { id: string; object: "model"; created: number; owned_by: string; privacy_warning?: PrivateModelWarning }[];
}

/** The lab's non-streamed POST /v1/chat/completions response (openai/routes.py). */
export interface ChatApiCompletion {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: [{ index: 0; message: { role: "assistant"; content: string }; logprobs: null; finish_reason: "stop" | "length" }];
  usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
}
