// ---------------------------------------------------------------- settings and the local chat API

/** The saved settings returned by GET and PUT /api/settings (settings.py). */
export interface LabSettings {
  archive_dir?: string | null;
  openai_api: boolean;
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
