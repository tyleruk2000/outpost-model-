/**
 * Talking to the lab's server: JSON requests, and the event streams that generation
 * and chat answer with.
 *
 * Every refusal reaches the caller as an `ApiError` carrying the server's own code,
 * message and hint (`{"error": {"code", "message", "hint"}}`), so a screen can show
 * what happened and what to do without knowing which request failed.
 */

import { requireAccess, sessionGeneration } from "./accessSession";
import type { ErrorInfo } from "./types";

export interface ApiErrorInit {
  /** The HTTP status, or 0 when the server could not be reached. */
  status: number;
  code: string;
  message: string;
  hint?: string | null;
  /** The error's other fields, beside its code (a fleet refusal's `reason`, say). */
  fields?: Readonly<Record<string, unknown>>;
}

/** An error the server sent (or one standing in for a server that did not answer). */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly hint: string | null;
  /** The error object's fields other than code, message and hint, as the server sent them
   * (unchecked: a screen that reads one checks its type). */
  readonly fields: Readonly<Record<string, unknown>>;

  constructor({ status, code, message, hint = null, fields = {} }: ApiErrorInit) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.hint = hint;
    this.fields = fields;
  }
}

export interface RequestOptions {
  signal?: AbortSignal;
}

function isErrorInfo(value: unknown): value is ErrorInfo {
  if (typeof value !== "object" || value === null) return false;
  const info = value as Record<string, unknown>;
  return typeof info.code === "string" && typeof info.message === "string";
}

/** The lab's error out of a parsed body, if it holds one. */
function errorInBody(body: unknown): ErrorInfo | null {
  if (typeof body !== "object" || body === null || !("error" in body)) return null;
  const error = (body as { error: unknown }).error;
  return isErrorInfo(error) ? error : null;
}

/** An `ApiError` for a response that was not ok, from its body if it is the lab's shape. */
async function errorFromResponse(response: Response, generation: number): Promise<ApiError> {
  const text = await response.text().catch(() => "");
  let info: ErrorInfo | null = null;
  try {
    info = errorInBody(JSON.parse(text));
  } catch {
    // Not JSON: something other than the lab answered (a proxy, a crash page).
  }
  if (info) {
    if (response.status === 401 && info.code === "access_required" && generation === sessionGeneration()) requireAccess(true);
    const { code, message, hint, ...fields } = info as ErrorInfo & Record<string, unknown>;
    return new ApiError({ status: response.status, code, message, hint: hint ?? null, fields });
  }
  return new ApiError({
    status: response.status,
    code: "server_error",
    message: `The server answered with an error (status ${response.status}).`,
    hint: "Try again; if it keeps happening, the lab's log in the terminal has the details.",
  });
}

/**
 * Sent on every request, so the server knows the lab's own page asked. A page on another
 * site cannot send it without the browser first asking the lab, which refuses; the
 * lookups that connect out need it (`require_page` in server/modellab/hosts.py).
 */
export const PAGE_HEADER = "X-Modellab-Page";

/** `fetch`, with a failure to connect turned into an `ApiError`. An abort is passed on as it is. */
async function send(path: string, init: RequestInit): Promise<Response> {
  const generation = sessionGeneration();
  const headers = new Headers(init.headers);
  headers.set(PAGE_HEADER, "1");
  let response: Response;
  try {
    response = await fetch(path, { ...init, headers });
  } catch (error) {
    // An abort rejects with the signal's reason, whatever it is; pass it on as it is.
    if (init.signal?.aborted) throw init.signal.reason ?? error;
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw unreachable("The lab's server did not answer.");
  }
  if (!response.ok) throw await errorFromResponse(response, generation);
  return response;
}

function unreachable(message: string): ApiError {
  return new ApiError({
    status: 0,
    code: "server_unreachable",
    message,
    hint: "Check that the lab's server is running (scripts/dev.sh starts it), then try again.",
  });
}

async function request<T>(method: "GET" | "POST" | "PUT" | "DELETE", path: string, body: unknown, options: RequestOptions): Promise<T> {
  const init: RequestInit = { method, headers: { Accept: "application/json" }, signal: options.signal ?? null };
  if (method === "POST" || method === "PUT") {
    init.headers = { Accept: "application/json", "Content-Type": "application/json" };
    init.body = JSON.stringify(body ?? {});
  }
  const response = await send(path, init);
  return (await response.json()) as T;
}

export const api = {
  /** GET `path` and return its JSON body; throws `ApiError` if the server refuses. */
  get<T>(path: string, options: RequestOptions = {}): Promise<T> {
    return request<T>("GET", path, undefined, options);
  },
  /** Download the exact bytes of an explicitly requested export. */
  async getBlob(path: string, options: RequestOptions = {}): Promise<Blob> {
    const response = await send(path, { method: "GET", signal: options.signal ?? null });
    return response.blob();
  },
  /** POST `body` as JSON to `path` and return the JSON answer; throws `ApiError` if refused. */
  post<T>(path: string, body?: unknown, options: RequestOptions = {}): Promise<T> {
    return request<T>("POST", path, body, options);
  },
  /**
   * POST raw bytes (a picture) with their content type, or no body, and the request's
   * own headers; return the JSON answer. The bytes are sent as they are, never encoded.
   */
  async postBytes<T>(path: string, body: Blob | null, headers: Record<string, string>, options: RequestOptions = {}): Promise<T> {
    const response = await send(path, {
      method: "POST", headers: { Accept: "application/json", ...headers }, body, signal: options.signal ?? null, cache: "no-store",
    });
    return (await response.json()) as T;
  },
  /** Keep the original JSON text, including integers beyond JavaScript's exact range. */
  async postJsonText(path: string, body: unknown, { signal, cache }: RequestOptions & { cache?: RequestCache } = {}): Promise<string> {
    const response = await send(path, {
      method: "POST", headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify(body), signal, cache,
    });
    return response.text();
  },
  /** Send the selected file bytes as NDJSON without wrapping or rewriting them. */
  async postJsonLines<T>(path: string, file: File, options: RequestOptions = {}): Promise<T> {
    const response = await send(path, {
      method: "POST", headers: { Accept: "application/json", "Content-Type": "application/x-ndjson" },
      body: file, signal: options.signal, cache: "no-store",
    });
    return (await response.json()) as T;
  },
  /** Download NDJSON and keep the server's attachment header with its bytes. */
  async postJsonLinesAttachment(path: string, body: unknown, options: RequestOptions = {}) {
    const response = await send(path, {
      method: "POST", headers: { Accept: "application/x-ndjson", "Content-Type": "application/json" },
      body: JSON.stringify(body), signal: options.signal, cache: "no-store",
    });
    return { blob: await response.blob(), disposition: response.headers.get("Content-Disposition") };
  },
  /** POST JSON and receive the exported dataset archive. */
  async postBlob(path: string, body: unknown, options: RequestOptions = {}): Promise<Blob> {
    const response = await send(path, {
      method: "POST", headers: { Accept: "application/zip", "Content-Type": "application/json" },
      body: JSON.stringify(body), signal: options.signal,
    });
    return response.blob();
  },
  /**
   * POST JSON text exactly as given and return the answer whatever its status, with its
   * headers and its body as text: for a screen that shows what a route answered, a refusal
   * included (the gateway's front door). Throws only when the server cannot be reached, or
   * when it asks for the access token (which opens the sign-in, as every other request does).
   */
  async postJsonExchange(path: string, text: string, headers: Record<string, string> = {}, options: RequestOptions = {}):
    Promise<{ status: number; headers: Headers; text: string }> {
    const generation = sessionGeneration();
    const sent = new Headers({ Accept: "application/json", "Content-Type": "application/json", ...headers });
    sent.set(PAGE_HEADER, "1");
    let response: Response;
    try {
      response = await fetch(path, { method: "POST", headers: sent, body: text, signal: options.signal ?? null, cache: "no-store" });
    } catch (error) {
      if (options.signal?.aborted) throw options.signal.reason ?? error;
      if (error instanceof DOMException && error.name === "AbortError") throw error;
      throw unreachable("The lab's server did not answer.");
    }
    if (response.status === 401) {
      const refused = await errorFromResponse(response.clone(), generation);
      if (refused.code === "access_required") throw refused;
    }
    return { status: response.status, headers: response.headers, text: await response.text() };
  },
  /** PUT a JSON settings change and return the saved values. */
  put<T>(path: string, body: unknown, options: RequestOptions = {}): Promise<T> {
    return request<T>("PUT", path, body, options);
  },
  /** DELETE `path` and return the JSON answer; throws `ApiError` if refused. */
  delete<T>(path: string, options: RequestOptions = {}): Promise<T> {
    return request<T>("DELETE", path, undefined, options);
  },
};

/** The browser reports outbound byte progress on XMLHttpRequest.upload. Let it
 * supply the multipart boundary when sending the file. */
export function uploadFile(
  file: File, onProgress: (percent: number) => void, signal: AbortSignal,
): Promise<{ id: string; name: string; bytes: number }> {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const generation = sessionGeneration();
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/uploads");
    xhr.setRequestHeader("Accept", "application/json");
    const abort = () => xhr.abort();
    signal.addEventListener("abort", abort, { once: true });
    xhr.onloadend = () => signal.removeEventListener("abort", abort);
    xhr.onerror = () => reject(unreachable("The upload could not reach the lab."));
    xhr.onabort = () => reject(signal.reason ?? new DOMException("Upload stopped.", "AbortError"));
    xhr.upload.onprogress = event => {
      if (event.lengthComputable && event.total > 0) onProgress(Math.round(100 * event.loaded / event.total));
    };
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        void errorFromResponse(new Response(xhr.responseText, { status: xhr.status }), generation).then(reject);
        return;
      }
      try {
        const receipt = JSON.parse(xhr.responseText);
        if (typeof receipt?.id !== "string" || typeof receipt.name !== "string" || typeof receipt.bytes !== "number") {
          throw new Error("Missing upload id, name or byte count.");
        }
        resolve(receipt);
      } catch {
        reject(new ApiError({ status: xhr.status, code: "server_error", message: "The server returned an unreadable upload receipt." }));
      }
    };
    const data = new FormData();
    data.append("file", file);
    xhr.send(data);
  });
}

/**
 * POST `body` to a route that answers with a `text/event-stream`, and call `onEvent`
 * with each JSON object as it arrives.
 *
 * Resolves when the stream ends. Rejects with an `ApiError` if the request is
 * refused (a JSON error body) or if the stream itself ends with an `{"error": ...}`
 * event; events before the error have already been delivered. Aborting `signal`
 * stops reading and rejects with the abort.
 */
export async function streamPost<E = unknown>(
  path: string,
  body: unknown,
  onEvent: (event: E) => void,
  options: RequestOptions = {},
): Promise<void> {
  const { signal } = options;
  const response = await send(path, {
    method: "POST",
    headers: { Accept: "text/event-stream", "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
    signal: signal ?? null,
  });
  if (!response.body) return;

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  // The body only stops on its own when the server ends it; an abort has to cancel it.
  const cancel = () => {
    reader.cancel().catch(() => undefined);
  };
  signal?.addEventListener("abort", cancel, { once: true });

  // An event is a block of lines ended by a blank line; only `data:` lines matter
  // here (`:` lines are comments). Chunks can end anywhere, even mid-line, so
  // whatever follows the last blank line waits for the next chunk.
  let buffer = "";
  const deliver = (block: string) => {
    const data = block
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).replace(/^ /, ""))
      .join("\n");
    if (data === "") return;
    let event: unknown;
    try {
      event = JSON.parse(data);
    } catch {
      throw new ApiError({
        status: response.status,
        code: "server_error",
        message: "The server sent an event this app cannot read.",
        hint: "Try again; if it keeps happening, the lab's log in the terminal has the details.",
      });
    }
    const error = errorInBody(event);
    if (error) {
      throw new ApiError({ status: response.status, code: error.code, message: error.message, hint: error.hint ?? null });
    }
    onEvent(event as E);
  };

  try {
    for (;;) {
      if (signal?.aborted) break;
      let chunk: ReadableStreamReadResult<string>;
      try {
        chunk = await reader.read();
      } catch {
        if (signal?.aborted) break; // cancelled by the abort, reported below
        throw unreachable("The connection to the lab's server was lost part-way through.");
      }
      const { value, done } = chunk;
      if (done) break;
      // Line ends may be "\r\n", "\r" or "\n". A "\r" at the very end may be the
      // first half of a "\r\n" split across chunks, so it waits for the next one.
      buffer += value;
      const tail = buffer.endsWith("\r") ? "\r" : "";
      buffer = buffer.slice(0, buffer.length - tail.length).replace(/\r\n?/g, "\n") + tail;
      let end = buffer.indexOf("\n\n");
      while (end !== -1) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        deliver(block);
        // A handler may abort; nothing after that point is delivered.
        if (signal?.aborted) break;
        end = buffer.indexOf("\n\n");
      }
    }
    if (signal?.aborted) throw signal.reason ?? new DOMException("The stream was stopped.", "AbortError");
    // A last event the server did not follow with a blank line still counts.
    if (buffer.trim() !== "") deliver(buffer);
  } catch (error) {
    cancel();
    throw error;
  } finally {
    signal?.removeEventListener("abort", cancel);
  }
}
