# The lab's training pipeline as an Airflow Dag

**Build a dataset → fit a tokeniser → train a Tiny model → evaluate on held-back text**

In the lab you press a button for each of these steps, in order. A batch pipeline
orchestrator such as Apache Airflow runs steps like these for you, each when the steps it
needs have finished, on a timetable or when you trigger it. This example writes the lab's
pipeline both ways:

- [`pipeline.py`](pipeline.py): the four steps as plain Python functions that call the
  lab's own code, and the order they depend on (`UPSTREAM`). No Airflow is needed.
- [`dags/modellab_pipeline.py`](dags/modellab_pipeline.py): the same four functions wired
  into an Airflow Dag with Airflow's TaskFlow API (Airflow 3.4.0).

The guide [Airflow and the lab's pipeline](../../../docs/airflow-pipeline.md) explains what a
Dag and a scheduler are, and how this differs from the workflows in the Agents lab.

## What was run on the machine this was written on

On 6 December 2026, on an Apple Silicon Mac (macOS 15.6.1) with the lab's own environment
(Python 3.15.2, PyTorch 2.15.0):

- The plain Python pipeline, end to end on the lab's sample text: 17,801 characters to
  train on and 1,978 held back; a character tokeniser of 57 ids; 40 training updates of a
  GPT with the Tiny preset's shape (2 layers, 2 heads, width 64, context 64), loss 4.07 on
  the first batch and 2.70 on the last; then a loss of 2.62 on the training text and 2.67
  on the held-back text. It took 0.9 seconds. Those are one run's numbers; another machine
  or another PyTorch version can give slightly different ones.
- The tests in [`tests/test_pipeline.py`](tests/test_pipeline.py): the graph has no cycle,
  and a small runner starts each task once its upstream tasks have finished, on authored
  text, in the order build, fit, train, evaluate.

**Not run there: Airflow itself.** Airflow was not installed, so the Dag file was not
loaded, no scheduler ran, and the test of the Dag file was skipped with its reason.

## Run the plain Python version

From the checkout's `server/` folder, with the lab's environment (nothing is downloaded):

```sh
uv run python -m unittest discover -s ../examples/data_tools/airflow/tests -v
```

## Run it in Airflow (downloads packages)

**This downloads Apache Airflow, PyTorch and their dependencies from the internet**, and
creates `.venv` in this folder with Airflow and the lab's own server package from this
checkout (the tasks import it). It was not run on the machine this was written on. Do it only if you want to. No lock file is included: it
could not be made without downloading. Airflow's PyPI page says "Only `pip` and `uv`
installation is currently officially supported" and shows installing with a constraints
file that fixes every dependency's version.

```sh
cd examples/data_tools/airflow
uv sync --python 3.13
uv run python -m unittest discover -s tests -v
```

The last command runs the same tests, and now also loads the Dag file and checks that it
has the same four tasks and dependencies as `UPSTREAM`. To see the Dag in Airflow's own
screens, start Airflow as its documentation describes and point its Dags folder at `dags/`
here; that was not done or checked on the machine this was written on. Each run writes into a new temporary folder; the tasks pass the folder's
paths to each other, so all four must run on the same computer.

Apache Airflow is licensed under Apache-2.0 (its PyPI page, read 6 December 2026).
[Apache Airflow on PyPI](https://pypi.org/project/apache-airflow/) ·
[TaskFlow tutorial](https://airflow.apache.org/docs/apache-airflow/stable/tutorial/taskflow.html)
