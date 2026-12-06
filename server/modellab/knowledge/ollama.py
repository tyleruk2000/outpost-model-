"""An explicitly selected, installed Ollama model for knowledge-base comparisons."""

from collections import Counter
from contextlib import aclosing
from hashlib import sha256
import os
import re

from modellab.errors import LabError
from modellab.generation_limits import OLLAMA_CONTEXT, OLLAMA_LIMITS
from modellab.knowledge.ollama_transport import chat_frames, endpoint, large_reply, metadata, reply_error, run


DEFAULT_URL = "http://127.0.0.1:11434"
MAX_PROMPT_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 1024 * 1024
MAX_DISCOVERY_MODELS = 32
MAX_TEMPLATE_BYTES = 16 * 1024
# Confirmed against the installed runtime and verified local model in the provider report.
CHECKED_CONTEXT_GUARDS = {
    ("0.40.16", "6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f"),
}
METRICS = ("prompt_eval_count", "eval_count", "total_duration", "load_duration", "prompt_eval_duration", "eval_duration")
# Prompt tokens Ollama read from its cache rather than computing again, part of
# prompt_eval_count. Seen in Ollama 0.40.16's chat reply; kept only for callers that ask.
CACHED_METRIC = "prompt_eval_cached_count"
TAG_PART = r"[A-Za-z0-9][A-Za-z0-9._-]*"
NAMESPACE = r"[A-Za-z0-9][A-Za-z0-9_-]*"
MODEL_TAG = re.compile(rf"(?:registry\.ollama\.ai/)?(?:{NAMESPACE}/)?{TAG_PART}:{TAG_PART}")
MODEL_DIGEST = re.compile(r"(?:sha256:)?[a-f0-9]{64}")
REMOTE_FIELDS = {"remote", "cloud", "remotehost", "remotemodel", "remotemodelname", "isremote", "iscloud"}
# Each setting's Ollama option and limits (`generation_limits.py OLLAMA_LIMITS`).
SAMPLING_OPTIONS = {
    "max_new_tokens": ("num_predict", OLLAMA_LIMITS.max_new_tokens.minimum, OLLAMA_LIMITS.max_new_tokens.maximum),
    "temperature": ("temperature", OLLAMA_LIMITS.temperature.minimum, OLLAMA_LIMITS.temperature.maximum),
    "top_k": ("top_k", OLLAMA_LIMITS.top_k.minimum, OLLAMA_LIMITS.top_k.maximum),
    "seed": ("seed", OLLAMA_LIMITS.seed.minimum, OLLAMA_LIMITS.seed.maximum),
    "num_ctx": ("num_ctx", OLLAMA_CONTEXT.minimum, OLLAMA_CONTEXT.maximum),
}


def _invalid_model() -> LabError:
    return LabError("ollama_model_unsupported", "Choose an installed local Ollama model that can complete text.",
                    "Use Connect to see supported models from the configured daemon.", 422)


def _changed_model() -> LabError:
    return LabError("ollama_model_changed", "The selected Ollama tag or digest changed or disappeared.",
                    "Connect again and choose the installed model before comparing answers.", 409)


def _local_tag(tag) -> bool:
    if not isinstance(tag, str) or len(tag) > 256 or not MODEL_TAG.fullmatch(tag):
        return False
    return not (set(re.split(r"[/.:_-]", tag.casefold())) & {"cloud", "remote"})


def _digest(digest) -> bool:
    return isinstance(digest, str) and MODEL_DIGEST.fullmatch(digest) is not None


def _remote_fields(value) -> bool:
    # A local tag may be a cloud alias. Check metadata from both the list and show calls.
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            for key, field in item.items():
                normalised = key.replace("_", "").replace("-", "").casefold()
                if normalised in REMOTE_FIELDS and field is not None and field is not False and field != "":
                    return True
                pending.append(field)
    return False


def _tag(entry):
    name = entry.get("name", entry.get("model"))
    if _local_tag(name) and entry.get("model", name) == name:
        return name
    return None


def _bounded_text(value, limit=128):
    if isinstance(value, str) and len(value) <= limit:
        try:
            if len(value.encode("utf-8")) <= limit:
                return value
        except UnicodeError:
            pass
    return None


async def _tags(client):
    entries = (await metadata(client, "/api/tags")).get("models")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise reply_error()
    return entries


async def _version(client):
    version = _bounded_text((await metadata(client, "/api/version")).get("version"))
    if not version:
        raise reply_error()
    return version


async def _verify_tag(client, model, digest):
    entries = [entry for entry in await _tags(client) if _tag(entry) == model]
    if len(entries) != 1 or entries[0].get("digest") != digest:
        raise _changed_model()
    if _remote_fields(entries[0]):
        raise _invalid_model()


async def _model_metadata(client, model, digest):
    shown = await metadata(client, "/api/show", {"model": model})
    capabilities = shown.get("capabilities")
    if (_remote_fields(shown) or shown.get("model", model) != model
            or not isinstance(capabilities, list) or len(capabilities) > 32
            or "completion" not in capabilities or not all(_bounded_text(value, 48) for value in capabilities)
            or any(value.casefold() in {"remote", "cloud"} for value in capabilities)):
        raise _invalid_model()
    template = shown.get("template")
    try:
        template_bytes = template.encode("utf-8") if isinstance(template, str) else None
    except UnicodeError:
        raise reply_error() from None
    info = shown.get("model_info")
    info = info if isinstance(info, dict) else {}
    arch = _bounded_text(info.get("general.architecture"), 64)
    context = info.get(f"{arch}.context_length") if arch else None
    details = shown.get("details")
    details = details if isinstance(details, dict) else {}
    return {
        "model": model,
        "digest": digest,
        "architecture": arch,
        "capabilities": capabilities,
        "context_length": context if type(context) is int and 0 < context <= 2**31 - 1 else None,
        "template": template if template_bytes is not None and len(template_bytes) <= MAX_TEMPLATE_BYTES else None,
        "template_sha256": sha256(template_bytes).hexdigest() if template_bytes is not None else None,
        "details": {key: _bounded_text(details.get(key)) for key in
                    ("family", "format", "parameter_size", "quantization_level")},
    }


def _prompt(messages):
    invalid = LabError("ollama_prompt", "The Ollama prompt requires a bounded list of text messages.",
                       "Use system, user or assistant roles with text content and no extra fields.", 422)
    if not isinstance(messages, (list, tuple)) or not 1 <= len(messages) <= 64:
        raise invalid
    prompt = []
    size = 0
    for item in messages:
        if not isinstance(item, dict) or item.keys() != {"role", "content"}:
            raise invalid
        role, content = item["role"], item["content"]
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise invalid
        try:
            size += len(role) + len(content.encode("utf-8"))
        except UnicodeError:
            raise invalid from None
        if size > MAX_PROMPT_BYTES:
            raise LabError("ollama_prompt_large", "The Ollama prompt exceeds the 64 KiB text limit.",
                           "Shorten the question or reduce the supplied passage text.", 422)
        prompt.append({"role": role, "content": content})
    return prompt


def _options(settings):
    invalid = LabError("ollama_settings", "The Ollama sampling settings are unsupported or out of range.",
                       "Check the output limit, temperature, top k, seed and context size.", 422)
    if not isinstance(settings, dict) or settings.keys() - SAMPLING_OPTIONS.keys():
        raise invalid
    options = {"num_predict": OLLAMA_LIMITS.max_new_tokens.default}
    for key, value in settings.items():
        if value is None:
            continue
        option, minimum, maximum = SAMPLING_OPTIONS[key]
        if (type(value) is not int and not (key == "temperature" and type(value) is float)
                or not minimum <= value <= maximum):
            raise invalid
        options[option] = value
    return options


def _no_thinking() -> LabError:
    return LabError("ollama_no_thinking", "This Ollama model does not list the thinking capability.",
                    "Choose a model whose capabilities include thinking, or run it with thinking off.", 422)


def _chat_payload(model, prompt, options, identity, think=None):
    payload = {"model": model, "messages": prompt, "stream": True, "options": options}
    thinking_model = "thinking" in identity.get("capabilities", ())
    if think is None:
        # The knowledge-base lab's choice: a thinking Qwen answers without its thinking section.
        if thinking_model and (identity.get("architecture") or "").startswith("qwen"):
            payload["think"] = False
    elif think and not thinking_model:
        raise _no_thinking()
    else:
        # Sent as asked. Ollama's `think` field: true or false; left out, the model's default.
        payload["think"] = bool(think)
    selected = (identity.get("version"), identity.get("digest", "").removeprefix("sha256:"))
    if selected in CHECKED_CONTEXT_GUARDS:
        payload.update(truncate=False, shift=False)
    return payload


def chat_payload(model, messages, settings, identity, *, think=None) -> dict:
    """Preview the exact chat JSON from the selected model's observed metadata, offline.

    `think` None keeps the knowledge-base lab's choice; True or False is sent as Ollama's
    `think` field, and True is refused for a model without the thinking capability."""
    if not _local_tag(model):
        raise _invalid_model()
    return _chat_payload(model, _prompt(messages), _options(settings), identity, think)


def _terminal(frame, report_cached=False):
    metrics = {key: frame.get(key) for key in METRICS + ((CACHED_METRIC,) if report_cached else ())}
    if any(value is not None and (type(value) is not int or not 0 <= value <= 2**53 - 1) for value in metrics.values()):
        raise reply_error()
    reason = frame.get("done_reason")
    truncation = frame.get("truncated")
    if (reason is not None and _bounded_text(reason) is None
            or truncation is not None and type(truncation) is not bool):
        raise reply_error()
    return metrics, reason, truncation


async def _generate(client, model, payload, check_stop, on_piece, report_cached=False):
    answer, thinking = [], []
    size = 0
    terminal = None
    async with aclosing(chat_frames(client, payload)) as frames:
        async for frame in frames:
            if check_stop is not None:
                check_stop()
            if terminal is not None or type(frame.get("done")) is not bool:
                raise reply_error()
            if frame.get("model") != model or _remote_fields(frame):
                raise _changed_model()
            message = frame.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise reply_error()
            if "tools" in message or "tool_calls" in message or "images" in message:
                raise reply_error()
            content, thought = message.get("content", ""), message.get("thinking", "")
            if not isinstance(content, str) or not isinstance(thought, str):
                raise reply_error()
            try:
                size += len(content.encode("utf-8")) + len(thought.encode("utf-8"))
            except UnicodeError:
                raise reply_error() from None
            if size > MAX_OUTPUT_BYTES:
                raise large_reply()
            if content or thought:
                answer.append(content)
                thinking.append(thought)
                if on_piece is not None:
                    on_piece({"content": content, "thinking": thought})
            if frame["done"]:
                terminal = _terminal(frame, report_cached)
    if terminal is None:
        raise reply_error()
    return "".join(answer), "".join(thinking), terminal


class OllamaProvider:
    """Worker-facing local provider with configuration fixed at construction."""

    def __init__(self, *, transport=None):
        self._address = os.environ.get("MODELLAB_OLLAMA_URL", DEFAULT_URL)
        self._local_only_attested = os.environ.get("MODELLAB_OLLAMA_LOCAL_ONLY") == "1"
        self._transport = transport

    def discover(self, *, check_stop=None) -> dict:
        """Read the daemon version and inspect a bounded set of eligible installed tags."""
        target = endpoint(self._address)

        async def read(client):
            version = await _version(client)
            entries = await _tags(client)
            names = Counter(_tag(entry) for entry in entries)
            candidates = [(name, entry["digest"]) for entry in entries if (name := _tag(entry)) is not None
                          and names[name] == 1 and _digest(entry.get("digest")) and not _remote_fields(entry)]
            models = []
            for model, digest in sorted(candidates)[:MAX_DISCOVERY_MODELS]:
                try:
                    models.append(await _model_metadata(client, model, digest))
                except LabError as error:
                    if error.code != "ollama_model_unsupported":
                        raise
            return {"version": version, "endpoint": target, "local_only_attested": self._local_only_attested,
                    "models": models, "listing_truncated": len(candidates) > MAX_DISCOVERY_MODELS}

        return run(target, read, check_stop, transport=self._transport)

    def describe(self, model, digest, *, check_stop=None) -> dict:
        """Read metadata for an exact eligible model tag and its observed digest."""
        if not _local_tag(model) or not _digest(digest):
            raise _invalid_model()
        target = endpoint(self._address)

        async def read(client):
            version = await _version(client)
            await _verify_tag(client, model, digest)
            details = await _model_metadata(client, model, digest)
            await _verify_tag(client, model, digest)
            return {**details, "kind": "ollama", "version": version, "endpoint": target}

        return run(target, read, check_stop, transport=self._transport)

    def generate(self, model, digest, messages, settings, *, check_stop=None, on_piece=None, deadline=None,
                 expected_payload=None, expected_identity=None, think=None, on_request=None,
                 report_cached=False) -> dict:
        """Stream one actual chat call and recheck its tag before returning completed evidence.

        `think` is passed to the payload as in `chat_payload`. `on_request` is called once,
        immediately before the chat request is sent, so a caller can time the reply alone.
        `report_cached` adds Ollama's `prompt_eval_cached_count` (None when not reported)."""
        if not self._local_only_attested:
            raise LabError("ollama_local_only", "Ollama generation requires local-only configuration.",
                           "Disable cloud features in your daemon and set MODELLAB_OLLAMA_LOCAL_ONLY=1 before starting the lab.", 403)
        if not _local_tag(model) or not _digest(digest):
            raise _invalid_model()
        target = endpoint(self._address)
        prompt, options = _prompt(messages), _options(settings)

        async def attempt(client):
            version = await _version(client)
            await _verify_tag(client, model, digest)
            details = await _model_metadata(client, model, digest)
            identity = {**details, "kind": "ollama", "version": version, "endpoint": target}
            payload = _chat_payload(model, prompt, options, identity, think)
            if (expected_identity is not None and expected_identity != identity
                    or expected_payload is not None and expected_payload != payload):
                raise LabError("ollama_preview_changed", "The Ollama model or submitted input changed after the preview.",
                               "Preview the exact model and input again before comparing answers.", 409)
            await _verify_tag(client, model, digest)
            if check_stop is not None:
                check_stop()
            if on_request is not None:
                on_request()
            output, thinking, (metrics, reason, truncation) = await _generate(client, model, payload, check_stop, on_piece,
                                                                        report_cached)
            await _verify_tag(client, model, digest)
            return {
                "payload": payload,
                "output": output,
                "thinking": thinking,
                "identity": identity,
                "metrics": metrics,
                "done_reason": reason,
                "context": {"fit": "unverified", "configured_num_ctx": options.get("num_ctx"),
                            "reported_truncation": truncation, "truncate_disabled": payload.get("truncate") is False,
                            "shift_disabled": payload.get("shift") is False},
            }

        return run(target, attempt, check_stop, deadline=deadline, transport=self._transport)
