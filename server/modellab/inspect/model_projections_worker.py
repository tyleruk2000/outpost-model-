"""Calculate PCA from a bounded snapshot of copied CPU embedding bytes."""

from dataclasses import asdict
import json
import sys

from modellab.inspect.model_projections_math import ProjectionBudget, ProjectionCalculation, ProjectionValues, project_frames
from modellab.inspect.model_projections_protocol import MAX_WORKER_RESULT_BYTES, read_input


def main() -> None:
    try:
        tables, reference_index = read_input(sys.stdin.buffer)
        result = project_frames(tables, reference_index=reference_index)
        data = json.dumps(asdict(result), allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(data) > MAX_WORKER_RESULT_BYTES:
            raise ProjectionBudget()
    except ProjectionBudget:
        data = b'{"error":"projection_budget"}'
    except ProjectionValues:
        data = b'{"error":"projection_values"}'
    except ProjectionCalculation:
        data = b'{"error":"projection_calculation"}'
    except (MemoryError, ValueError):
        data = b'{"error":"projection_worker_failed"}'
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
