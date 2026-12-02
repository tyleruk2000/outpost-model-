# Independent foundation review

## Important findings

1. **An interrupted comparison disappears after a crash.** The job starts in an
   in-memory map, and recovery removes stages. The approved design calls for a
   terminal interrupted attempt without repeating generation. Persist a bounded
   marker before generation and reconcile it with completed evidence on startup.
   [Job registration](../../../../server/modellab/knowledge/service.py#L170)
   [Stage recovery](../../../../server/modellab/knowledge/store.py#L263)
   [Approved crash behaviour](../../specs/2026-12-01-knowledge-base-lab-design.md#builder-check-resolutions-1-december)
2. **Cascade references need to be verified against saved evidence.** A damaged
   `summary.json` can still name a structurally valid but different snapshot or
   search. If deletion trusts it, related records can be orphaned or unrelated
   records can appear in the cascade. Derive the relationship from the canonical
   payload or reject a summary that disagrees with it. Keep catalogue summaries
   restricted to approved fields. [Reference and deletion planning](../../../../server/modellab/knowledge/store.py#L227)
3. **A failed deletion can leave an item visible but unreadable.** Recursive
   deletion can remove one of an item's files and then fail. A retry starts by
   reading that same item, so the route can no longer finish the operation.
   Atomically rename approved records out of the visible catalogue before
   cleanup and recover interrupted removal on startup. [Deletion loop](../../../../server/modellab/knowledge/store.py#L253)

## Integration follow-up

Storage now reports an aggregate `knowledge` item. Until the web contract is
updated, Storage displays an unlabelled kind and offers a Delete button with no
valid endpoint. Use a read-only aggregate row linked to Knowledge-base lab, where
record-level cascade confirmation is available.
[Inventory response](../../../../server/modellab/storage_routes.py#L81)
[Storage row](../../../../web/src/features/storage/StorageItemRow.tsx#L47)

The service holds the work lease through staging and resource cleanup. Stop and
publication use the same lock. Reset's request gate and worker checks cover
both the active job and a thread that is still leaving. Reopening saved private
data through the authorised detail endpoint follows the existing Embeddings
behaviour. Copying from a dataset, using private model evidence and exporting a
saved private record have separate explicit confirmations.
