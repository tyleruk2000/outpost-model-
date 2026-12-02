# Task 2 retrieval implementation

Owner approved the design and explicitly wants real search-only vs model-only vs
RAG teaching. Read the approved spec and plan Task 2/global constraints. Work
in existing main. Root reviews foundation before integrating your worker; you
can implement independent maths and types now. No commits/subagents/deployment.

Own `server/modellab/knowledge/{lexical,dense,retrieval_types,retrieval}.py` and
`server/tests/test_knowledge_retrieval.py`. Do not edit foundation types/service/
routes/app. Send interfaces early to root/foundation. Use existing LabError and
immutable strict Pydantic records. Keep code readable, mathematical operations
explained and correct British teaching text. No new dependencies/downloads.

Foundation contract being produced (confirm before integration): Snapshot has
id,dataset,recipe,private,records,chunks,totals,digest. Each chunk has id,record_id,
split,start,end,text,characters,utf8_bytes,boundary,digest. This is copied saved
text. It is not the PairBundle training/evaluation schema. Chunk IDs are 32hex.

Produce strict `SearchInput` {snapshot_id,question,retrieval,top_k=3,
confirm_private=False}; question <=2048 Unicode chars/8192 UTF8 bytes.
Retrieval is tagged BM25 or scratch encoder {kind,run_id,step,expected_revision}.
`SearchReceipt` must be persistable by store.save('searches', model) with 32hex id,
private,digest and snapshot_id. Include question, exact recipe/model identity,
query terms or encoded query/vector, full bounded ranked candidate rows, actual
per-term contributions or actual vector/cosine evidence, selected top-k chunk IDs,
timing and omission/unknown/invalid details. Choose final exact field names and
send root. At most512 chunks, top_k1..10; tie by chunkID. No negative/zero lexical
matches passed off as relevant. Empty words/invalid vectors have honest no-match.

Public worker `search_snapshot(data_dir, snapshot, body, check_stop, progress)`
returns SearchReceipt. Root route/service loads trusted snapshot and invokes.
Never use user-supplied text as authoritative chunk. Snapshot privacy and private
encoder confirmation before copy/inference. Capture/read/recheck exact encoder
versions using existing embedding_saved, eval/no_grad, <=32 input rows perbatch.
Show actual encoded prefix64chars, unknown pieces,32coords; do not imply full
long chunk encoded. No model weight updates or PairBundle fabrication.

BM25 defaults k1=1.2,b=.75. Expose normalisationversion, term counts, corpusDF,
IDF,lengthcorrection, term score and full-score sum. Formula standard positive
IDF log(1+(N-df+.5)/(df+.5)). No hidden semantic meaning or truth probability.
Dense coordinates/products/norms/cosine agree with native encoder mathematics.

Write failing hand-calculated tests then implement and test real encoder paths,
pin identity stale/private/error/cancel cases. Root can provide real saved-run
fixture pattern from server/tests/test_embedding_training.py if needed. Tests
may use actual model maths directly and route integration will follow foundation.
Report in task-2-report.md in this handoff folder. Keep tests bounded, don't run
full repository suite concurrently. No changes to Outpost or owner data.
