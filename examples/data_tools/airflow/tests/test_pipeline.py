"""The pipeline's tasks and their order, run end to end without Airflow; the Dag file only where Airflow is installed.

Run from the checkout's `server/` folder with the lab's own environment:

    uv run python -m unittest discover -s ../examples/data_tools/airflow/tests -v
"""

import importlib.util
import inspect
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pipeline  # noqa: E402

TEXT = ("The hens laid eggs in the long grass by the gate. The farmer counted them each morning and wrote the "
        "number in a book. On wet days the hens stayed in the barn and laid fewer eggs. ") * 6


def run_in_order(tasks: dict, upstream: dict, first_arguments: dict) -> tuple[list[str], dict]:
    """A tiny topological runner: start each task once every task it needs has finished.

    It refuses a graph with a cycle or a missing task, as an orchestrator would."""
    done, order, results = set(), [], {}
    while len(done) < len(tasks):
        ready = [name for name in tasks if name not in done and all(u in done for u in upstream[name])]
        if not ready:
            raise ValueError("The graph has a cycle or names a task that does not exist.")
        for name in ready:
            arguments = [results[u] for u in upstream[name]]
            results[name] = tasks[name](*arguments, **first_arguments.get(name, {}))
            done.add(name)
            order.append(name)
    return order, results


class PipelineWithoutAirflow(unittest.TestCase):
    def test_the_graph_names_every_task_and_has_no_cycle(self):
        self.assertEqual(set(pipeline.UPSTREAM), set(pipeline.TASKS))
        for name, needs in pipeline.UPSTREAM.items():
            # Each task takes exactly the results of the tasks it depends on, in that order.
            parameters = [p for p in inspect.signature(pipeline.TASKS[name]).parameters.values() if p.default is p.empty]
            self.assertEqual(len(parameters), len(needs) if needs else 1, name)
        with self.assertRaises(ValueError):
            run_in_order({"a": lambda b: b, "b": lambda a: a}, {"a": ["b"], "b": ["a"]}, {})

    def test_the_four_tasks_run_in_dependency_order_end_to_end_on_authored_text(self):
        with tempfile.TemporaryDirectory() as work:
            order, results = run_in_order(pipeline.TASKS, pipeline.UPSTREAM, {
                "build_dataset": {"work": work, "text": TEXT},
                "train_tiny": {"steps": 30, "block_size": 16},
            })
            self.assertEqual(order, ["build_dataset", "fit_tokeniser", "train_tiny", "evaluate"])
            dataset, tokeniser, model, scores = (results[n] for n in order)
            # The held-back tenth is never trained on, and the tokeniser saw only the training part.
            self.assertEqual(dataset["train_characters"] + dataset["held_back_characters"], len(TEXT))
            self.assertEqual(Path(dataset["held_back"]).read_text(encoding="utf-8"), TEXT[dataset["train_characters"]:])
            self.assertEqual(tokeniser["vocab_size"], len(set(TEXT[:dataset["train_characters"]])) + 1)
            # Thirty updates lower the training loss; both losses are measured and finite.
            self.assertLess(model["last_loss"], model["first_loss"])
            for value in scores.values():
                self.assertTrue(0 < value < 10, scores)
            # Everything was written inside the work folder.
            for path in (dataset["train"], dataset["held_back"], tokeniser["tokeniser"], model["model"]):
                self.assertTrue(Path(path).resolve().is_relative_to(Path(work).resolve()))


@unittest.skipUnless(importlib.util.find_spec("airflow"),
                     "Apache Airflow is not installed in this environment; install it in this folder with uv sync to run this test.")
class DagWithAirflow(unittest.TestCase):
    def test_the_dag_has_the_same_four_tasks_and_dependencies(self):
        spec = importlib.util.spec_from_file_location("modellab_pipeline_dag", HERE / "dags" / "modellab_pipeline.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        dag = module.modellab_training_pipeline()
        self.assertEqual(set(dag.task_ids), set(pipeline.TASKS))
        for name, needs in pipeline.UPSTREAM.items():
            self.assertEqual(set(dag.get_task(name).upstream_task_ids), set(needs), name)


if __name__ == "__main__":
    unittest.main()
