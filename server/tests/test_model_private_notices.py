"""Private refusal and provenance copy for real initial and trained saves."""

import pytest

from conftest import running_lab
from test_generate_api import chat, ok_stream
from test_openai_api import complete, openai_error
from test_training_lesson_inspection import saved_lesson  # noqa: F401


@pytest.fixture
def private_lab(saved_lesson):
    directory, run = saved_lesson
    with running_lab(directory) as lab:
        yield lab, run


def test_model_state_refuses_private_initial_and_trained_checkpoints(private_lab):
    lab, run = private_lab
    route = f"/api/runs/{run['id']}/model-state"
    for step in (0, 24):
        refused = lab.client.post(route, json={"step": step, "confirm_private": False})
        assert refused.status_code == 403
        assert refused.headers["cache-control"] == "no-store"
        assert refused.json()["error"] == {
            "code": "private_training_data",
            "message": "This run uses a private dataset.",
            "hint": "Confirm viewing this run's private model state.",
        }
        allowed = lab.client.post(route, json={"step": step, "confirm_private": True})
        assert allowed.status_code == 200, allowed.text
        assert allowed.json()["step"] == step


def test_chat_and_compatible_model_lookup_describe_private_training_input(private_lab):
    lab, run = private_lab
    title = "Private window text"
    notice = (
        f"The training input is the private dataset {title!r}. "
        "A model trained on it may repeat parts of its writing word for word."
    )
    assert lab.client.put("/api/settings", json={"openai_api": True}).status_code == 200
    served = lab.client.get(f"/v1/models/lab-{run['id']}")
    assert served.status_code == 200, served.text
    assert served.json()["privacy_warning"] == {
        "code": "private_training_data",
        "dataset_id": run["config"]["dataset_id"],
        "dataset_name": title,
        "message": notice,
    }
    error = openai_error(complete(lab, run, max_tokens=1), 403)
    assert error["code"] == "private_training_data"
    assert error["param"] == "confirm_private"
    assert notice in error["message"]
    allowed = complete(lab, run, confirm_private=True, max_tokens=1)
    assert allowed.status_code == 200, allowed.text

    messages = [{"role": "you", "text": "The red fox"}]
    for step in (0, 24):
        declined = chat(lab, run, messages, step=step)
        assert declined.status_code == 403, declined.text
        assert declined.json()["error"] == {
            "code": "private_training_data",
            "message": notice,
            "hint": "Set confirm_private to true to continue with this model.",
        }
        stream = ok_stream(chat(lab, run, messages, step=step, confirm_private=True, max_new_tokens=1))
        assert stream[-1]["done"] is True
