# Actual Python chat client verification

On 30 November 2026, OpenAI's Python package 3.60.0 ran against a disposable
local lab with strict response validation enabled. The package was installed
only into `/private/tmp/modellab-openai-client-check/venv` (Python 3.13.5).
The lab retained its own Python 3.15.2 environment and project dependencies.

The actual local route created a text dataset, trained a byte-pair tokeniser
and trained/saved a six-step Tiny GPT. The API was explicitly enabled. An HTTP
request hook rejected every destination except the selected loopback port;
proxy-environment discovery was disabled and a dummy local API key was used.
No model data went to OpenAI or Outpost.

Verified through the installed client:

- `models.list` and `models.retrieve` parsed the actual saved model.
- `chat.completions.create` returned an actual text continuation and usage.
- Streaming with `stream_options={"include_usage": True}` returned the same
  deterministic text and final usage as the non-streamed request.
- Text-part message content produced the same continuation as plain text.
- Unsupported `n=2` raised `BadRequestError`, status 400, code
  `unsupported_parameter`.
- After turning the API off, listing models raised `PermissionDeniedError`,
  status 403, code `api_switched_off`.

The fixture returned 15 prompt tokens and 5 completion tokens (20 total), with
seven stream chunks including control/usage chunks. Its text was “after watering
the plants.” This is a continuation from repetitive training text, not evidence
of instruction following, factual reliability or useful generalisation.

The server stopped and the fixture data was deleted. Evidence and executable
harness remain at `/private/tmp/modellab-openai-client-check/{evidence.json,
check.py,server.log}`. No SDK dependency was added to the project. This verifies
that exact client's tested methods and the existing text-only API subset; it
does not establish compatibility with every OpenAI feature, an actual Ollama
client/server, or live Outpost. Network-mode bearer behaviour has separate
server/network tests and was not exercised by this loopback client check.

## After the final request bound

The complete harness passed again after the final API change. An additional
actual SDK completion whose message alone was 1 MiB received `APIStatusError`,
HTTP 413, code `request_too_large`; normal and streamed replies retained the
15+5=20 token usage above. The earlier result is preserved as
`evidence-before-final-wave.json`, with the new run in `evidence.json`. The
private server stopped and its data was removed again.
