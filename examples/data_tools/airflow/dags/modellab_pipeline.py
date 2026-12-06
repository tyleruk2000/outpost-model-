"""The lab's training pipeline as an Apache Airflow Dag, written with Airflow's TaskFlow API.

Written against Apache Airflow 3.4.0 and its TaskFlow tutorial
(https://airflow.apache.org/docs/apache-airflow/stable/tutorial/taskflow.html, read
6 December 2026), which imports `dag` and `task` from `airflow.sdk` and says: "The
function's return value is passed to the downstream task — no manual use of `XComs`
required." Not run on the machine this was written on: Airflow was not installed there.
The four task functions and their order are the plain Python in `pipeline.py`, which
was run and tested without Airflow.

`schedule=None`: Airflow's schedule presets page describes `None` as "Don’t schedule, use for
exclusively “externally triggered” Dags", so a run starts only when you trigger it. The work folder is
a new temporary folder for each run, outside this checkout and outside any lab's data.
"""

import sys
import tempfile
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # This example's folder, for pipeline.py.
import pipeline  # noqa: E402


@dag(schedule=None, start_date=pendulum.datetime(2026, 12, 1, tz="UTC"), catchup=False, tags=["modellab"])
def modellab_training_pipeline():
    """Build a dataset, fit a tokeniser, train a Tiny model, evaluate it on held-back text."""

    @task()
    def build_dataset() -> dict:
        return pipeline.build_dataset(tempfile.mkdtemp(prefix="modellab-airflow-"))

    @task()
    def fit_tokeniser(dataset: dict) -> dict:
        return pipeline.fit_tokeniser(dataset)

    @task()
    def train_tiny(dataset: dict, tokeniser: dict) -> dict:
        return pipeline.train_tiny(dataset, tokeniser)

    @task()
    def evaluate(dataset: dict, tokeniser: dict, model: dict) -> dict:
        return pipeline.evaluate(dataset, tokeniser, model)

    # Passing one task's result to another is what makes it depend on it.
    dataset = build_dataset()
    tokeniser = fit_tokeniser(dataset)
    model = train_tiny(dataset, tokeniser)
    evaluate(dataset, tokeniser, model)


modellab_training_pipeline()
