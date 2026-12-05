### OpenAI-compatible API

A set of web routes that take and return the same request and reply shapes as
OpenAI's chat completions endpoint (`POST /chat/completions`), so a program written
for that API can talk to another server by changing its address. The lab's routes
are under `/v1` and honour only some fields: its `temperature` accepts 0 to 100,
where OpenAI's accepts 0 to 2. Source: OpenAI API reference, Chat Completions
(https://developers.openai.com/api/reference/resources/chat); the lab's side is
`server/modellab/openai/routes.py`.
