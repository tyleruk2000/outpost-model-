# Clear the lab and start again

In **Settings → Delete lab data**, preview what will be removed. The preview
shows the lab's data folder and the collections found there. Type
`DELETE MODEL LAB DATA`, then use **Permanently delete lab data** to confirm.
Pressing Enter in the confirmation field does not delete anything.

```mermaid
flowchart LR
  A[Preview the local data] --> B[Read what will be removed]
  B --> C[Type the confirmation phrase]
  C --> D[Press Permanently delete lab data]
  D --> E[Start again with an empty lab]
```

This removes the lab's datasets, tokenisers, training runs and checkpoints,
experiments, temporary uploads, downloads and saved lab settings. You cannot undo
this in the app. Save anything you want to keep before confirming.

The preview counts saved N-gram models in `ngram/`. Reset removes that collection and clears its job state. Finish or cancel active work before previewing again. You can also delete a single saved count model in N-gram lab. To keep its counts and frozen tokeniser, export it outside the lab data folder first. To repeat its held-back score later, also preserve the original catalogue, source files and encoded token location. [Count model guide](concepts/ngram-baseline.md)

For **Embeddings**, reset removes `embedding_corpora/`: saved corpora, their
copied source text, questions and grades, and the lab's staged Outpost
copy. Export any corpus you want to keep to a folder outside the lab's data
collections first; a private export asks for confirmation because it includes
text and questions. Reset does not follow import paths back to their originals.
Keep original source folders outside the lab-owned collections, since anything
stored inside one is part of its deletion scope. A connected Outpost and its
source checkout are not reset. [Prepare and export a corpus](embedding-lab.md)

For the Outpost recorder, the preview counts saved sessions in `captures/`. Reset removes their questions, supplied passages, model exchanges and saved Outpost answers, plus the paired `recorder/` preparation and ownership records. Stop the isolated setup and finish pending cleanup first. Configured Ollama model weights, the Outpost source checkout and the original documents supplied to the recorder are outside the recorder’s reset scope. [Export a capture before resetting](outpost-recorder.md#export-and-inspect-the-record-outside-the-lab)

Your original source files outside the lab's data folder, external archive
locations, the application code and a connected Outpost server are not deleted.
Downloaded files, token files, checkpoints and snapshots on named external locations stay there. Reset removes the local catalogue and its connections to those files and to archived runs. Back up the local data folder before resetting if you want to reopen them later. Unrecognised files in the data folder are kept. Your browser's colour theme is
also kept.

Only the computer the lab runs on can delete lab data. The deletion includes the Agents
lab gateway's records, and the gateway answers that computer only, so a browser on another
computer (a lab that listens on the network, or a container that sees the browser arrive
from Docker's network address) is refused, preview and all, and nothing is deleted.

When the lab runs in Docker, a browser on the Docker host is probably refused in this way.
Delete lab data from inside the container instead: on the Docker host, from the repository
(the folder with `compose.yaml`), run

```sh
docker compose exec lab python -m modellab.delete_lab_data
```

It prints the same preview, asks you to type `DELETE MODEL LAB DATA`, and only then deletes,
passing the preview's token on itself; anything else you type, or no input at all, keeps
your data. Input piped in is read as if typed. Removing the
container's data volume removes more, the access token among it. Both are described in
[Run Model lab in Docker](docker.md#delete-lab-data), with what was tried: the command was
tested against a lab outside a container and has not been run in one.

The lab refuses to reset while work is active. Stop or wait for training,
downloads and other background tasks, then preview again. A preview expires after
five minutes; changed files also require a fresh preview. If deletion stops part
way through, the app reports the failure and blocks further data changes until
it is restarted, so it does not continue using stale information.

After a successful reset, open Datasets to create your first dataset again.
Other open tabs refresh to Settings rather than displaying deleted results.
