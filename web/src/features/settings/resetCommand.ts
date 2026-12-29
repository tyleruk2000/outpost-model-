/**
 * What a person runs on the Docker host, in the lab's folder, to delete lab data from inside the
 * lab's container (`server/modellab/delete_lab_data.py`): the reset answers this computer only, and
 * a browser on the Docker host arrives from Docker's network address. The server's refusal names
 * this exact text (server/tests/test_delete_lab_data.py compares the two).
 */
export const RESET_IN_CONTAINER_COMMAND = "docker compose exec lab python -m modellab.delete_lab_data";
