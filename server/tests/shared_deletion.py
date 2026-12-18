"""Deleting a record the one way the lab offers it: the shared preview, then the
confirmation with the preview's token (`modellab/deletion.py`, `/api/deletions/<kind>/<id>`).
The older direct `DELETE` routes for datasets, tokenisers and n-gram models were removed on
6 December 2026, the temporary uploads' one after security review 5, and those for runs,
run snapshots and recorder captures on 18 December 2026, so tests that clean up or check a
refusal go through this path."""


def delete_item(client, kind: str, item_id: str):
    """Preview the deletion, then confirm it; returns the refused preview, or the confirmation's response."""
    preview = client.get(f"/api/deletions/{kind}/{item_id}")
    if preview.status_code != 200:
        return preview
    return client.post(f"/api/deletions/{kind}/{item_id}", json={"token": preview.json()["token"]})
