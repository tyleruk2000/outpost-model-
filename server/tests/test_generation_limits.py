"""One definition of each generation limit, used by every route and advertised (lab-koq).

`generation_limits.py` defines each setting's limits once per kind of model; every
route's request model takes them from there, and `GET /api/limits` reports them. These
tests check that every route of a kind refuses the same values and accepts the same
boundaries, so a screen, its explanation and the server cannot disagree.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from modellab import generation_limits as limits
from modellab.chat.routes import ChatRequest, GenerateRequest
from modellab.inspect.model_prompt_types import MAX_VOCAB as MICROSCOPE_MAX_VOCAB, Sample
from modellab.inspect.routes import InspectRequest
from modellab.knowledge import ollama
from modellab.knowledge.generation_types import GenerationSettings as KnowledgeSettings
from modellab.ngram import limits as ngram_limits
from modellab.ngram.routes import Continue
from modellab.openai.routes import CompletionRequest
from modellab.snippets.routes import SnippetRequest

RUN = "0123456789ab"

# Each GPT route's request model, a body it accepts, and its names for the settings.
GPT_ROUTES = {
    "/api/generate": (GenerateRequest, {"run_id": RUN, "text": "a"},
                      {"temperature": "temperature", "top_k": "top_k", "seed": "seed", "max_new_tokens": "max_new_tokens"}),
    "/api/chat": (ChatRequest, {"run_id": RUN, "messages": []},
                  {"temperature": "temperature", "top_k": "top_k", "seed": "seed", "max_new_tokens": "max_new_tokens"}),
    "/api/inspect": (InspectRequest, {"run_id": RUN}, {"temperature": "temperature", "top_k": "top_k"}),
    "/api/snippets/{name}": (SnippetRequest, {"run_id": RUN},
                             {"temperature": "temperature", "top_k": "top_k", "seed": "seed", "max_new_tokens": "new_tokens"}),
    "/v1/chat/completions": (CompletionRequest, {"model": "m", "messages": []},
                             {"temperature": "temperature", "top_k": "top_k", "seed": "seed"}),
}


def _outside(limit: limits.Limit) -> list:
    """Values just outside `limit`: below its minimum and, if it has one, above its maximum."""
    step = 1 if limit.whole else 0.001
    values = [limit.minimum - step]
    if limit.maximum is not None:
        values.append(limit.maximum + step)
    return values


def _edges(limit: limits.Limit) -> list:
    return [limit.minimum] + ([limit.maximum] if limit.maximum is not None else [])


def _cases(kind: limits.GenerationLimits, routes: dict):
    for route, (model, body, names) in routes.items():
        for setting, field in names.items():
            yield route, model, body, field, getattr(kind, setting)


@pytest.mark.parametrize(("route", "model", "body", "field", "limit"), list(_cases(limits.GPT_LIMITS, GPT_ROUTES)),
                         ids=lambda value: value if isinstance(value, str) else None)
def test_every_gpt_route_refuses_and_accepts_the_same_values(route, model, body, field, limit):
    for value in _outside(limit):
        with pytest.raises(ValidationError):
            model(**body, **{field: value})
    for value in _edges(limit):
        assert getattr(model(**body, **{field: value}), field) == value


def test_temperature_refuses_infinity_and_nan_everywhere():
    for model, body, _ in GPT_ROUTES.values():
        for value in (float("inf"), float("nan")):
            with pytest.raises(ValidationError):
                model(**body, temperature=value)
    for value in (float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            Continue(temperature=value)


@pytest.mark.parametrize("setting", ["temperature", "top_k", "seed", "max_new_tokens"])
def test_the_ngram_route_takes_the_ngram_limits(setting):
    limit = getattr(limits.NGRAM_LIMITS, setting)
    for value in _outside(limit):
        with pytest.raises(ValidationError):
            Continue(**{setting: value})
    for value in _edges(limit):
        assert getattr(Continue(**{setting: value}), setting) == value
    assert getattr(Continue(), setting) == limit.default


def test_the_ngram_default_reply_length_is_the_one_advertised():
    assert Continue().max_new_tokens == ngram_limits.advertised()["default_new_tokens"] == 256


@pytest.mark.parametrize("setting", ["temperature", "top_k", "seed", "max_new_tokens"])
def test_the_knowledge_route_takes_the_knowledge_limits(setting):
    limit = getattr(limits.KNOWLEDGE_LIMITS, setting)
    for value in _outside(limit):
        with pytest.raises(ValidationError):
            KnowledgeSettings(**{setting: value})
    for value in _edges(limit):
        assert getattr(KnowledgeSettings(**{setting: value}), setting) == value


def test_knowledge_temperature_top_k_and_seed_are_within_what_ollama_takes():
    # One set of settings goes to either answer model: every value Knowledge accepts
    # must be one the lab can pass to Ollama.
    for setting in ("temperature", "top_k", "seed", "max_new_tokens"):
        mine, theirs = getattr(limits.KNOWLEDGE_LIMITS, setting), getattr(limits.OLLAMA_LIMITS, setting)
        assert theirs.minimum <= mine.minimum and mine.maximum <= theirs.maximum
        _, minimum, maximum = ollama.SAMPLING_OPTIONS[setting]
        assert (minimum, maximum) == (theirs.minimum, theirs.maximum)


def test_the_microscope_sample_mode_takes_its_named_limits():
    sample = {"mode": "sample", "steps": 1, "seed": "0", "temperature": 1.0}
    for setting, value in (("temperature", 0), ("temperature", 100.001), ("top_k", 0), ("top_k", 2049), ("steps", 9)):
        with pytest.raises(ValidationError):
            Sample(**{**sample, setting: value})
    with pytest.raises(ValidationError):
        Sample(**{**sample, "seed": str(limits.MAX_GPT_SEED + 1)})
    assert Sample(**{**sample, "seed": str(limits.MAX_GPT_SEED), "top_k": 2048, "steps": 8, "temperature": 100}).steps == 8
    # Its top-k reaches the largest vocabulary the route accepts, and no further.
    assert limits.MICROSCOPE_SAMPLE_LIMITS.top_k.maximum == MICROSCOPE_MAX_VOCAB


def test_the_limits_route_reports_every_kind_and_text_field(lab):
    response = lab.client.get("/api/limits")
    assert response.status_code == 200
    body = response.json()
    assert set(body["generation"]) == {"gpt", "microscope_sample", "ngram", "ollama", "knowledge"}
    gpt = body["generation"]["gpt"]
    assert gpt["temperature"] == {"minimum": 0, "maximum": 100.0, "default": 1.0, "whole": False}
    assert gpt["max_new_tokens"] == {"minimum": 1, "maximum": 500, "default": 100, "whole": True}
    # Beyond 2^53 - 1 a browser would round the number, so it is sent as a string.
    assert gpt["seed"]["maximum"] == "9223372036854775807"
    assert body["generation"]["ngram"]["seed"]["minimum"] == str(-(2**63))
    assert body["generation"]["knowledge"]["native_max_new_tokens"] == 500
    assert body["generation"]["knowledge"]["num_ctx"]["maximum"] == 32768
    assert body["text"]["prompt"] == {"bytes": 4096, "characters": None}
    assert body["text"]["knowledge_question"] == {"bytes": 8192, "characters": 2048}


def test_the_ngram_catalogue_advertises_the_same_limits(lab):
    advertised = lab.client.get("/api/ngram/models").json()["limits"]
    assert advertised["max_new_tokens"] == limits.NGRAM_LIMITS.max_new_tokens.maximum
    assert advertised["default_new_tokens"] == limits.NGRAM_LIMITS.max_new_tokens.default
    assert advertised["max_prompt_bytes"] == lab.client.get("/api/limits").json()["text"]["ngram_prompt"]["bytes"]


def test_a_temperature_beyond_the_ngram_limit_is_refused_over_http(lab):
    response = lab.client.post(f"/api/ngram/models/{RUN}/continue", json={"text": "a", "temperature": 101})
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_request"


def test_the_web_tests_copy_of_the_limits_is_the_servers(lab):
    # `web/src/test/fakes.ts` answers `GET /api/limits` with this copy in every web test.
    # Regenerate it with: PYTHONPATH=server python -c "import json; from modellab import
    # generation_limits as g, text_limits as t; from modellab.datasets import limits as d;
    # print(json.dumps({'generation': g.advertised(), 'text': t.advertised(), 'datasets':
    # d.advertised()}, indent=1))" > web/src/test/limits.json
    copy = Path(__file__).resolve().parents[2] / "web/src/test/limits.json"
    assert json.loads(copy.read_text(encoding="utf-8")) == lab.client.get("/api/limits").json()
