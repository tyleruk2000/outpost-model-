"""The gateway lesson (ticket lab-4gh.8): one place in front of the local Ollama that keeps a
request log, answers repeats from an exact-match cache, limits how often each caller asks,
gives each attempt a time limit and falls back from one local model to another.

The design is ``docs/superpowers/specs/2026-12-26-gateway-lesson-design.md``. The parts:
``request`` (checks and the cache key), ``bucket`` (the rate limit), ``cache`` (kept
replies on disk), ``upstream`` (one attempt to Ollama with its own time limit), ``log``
(the request log) and ``core`` (``Gateway.handle``, which puts them together). Its files
live under ``<data>/agents/gateway/``.
"""
