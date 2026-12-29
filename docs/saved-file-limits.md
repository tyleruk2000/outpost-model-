# Saved-file limits

A training run writes the model to disk at chosen steps so you can look inside it
later or carry training on. Those files add up. A **saved-file limit** lets you
remove the older ones you no longer need, but only the files you preview and then
confirm, every time. Nothing is ever removed on its own: not after a save, not at a
schedule, not when the disk fills.

Open [Storage](http://127.0.0.1:8321/storage), find a run and choose
**Preview saved files**. The panel is called **Saved files and their limit**.

## Two kinds of saved file

| Kind | What it holds | What it is for |
| --- | --- | --- |
| Full checkpoint | The weights, the optimiser's two running averages for every weight, and where the random batches had got to (`training/loop.py` `save_checkpoint`) | Carrying training on exactly, and looking inside the model |
| Snapshot | The weights alone (`training/loop.py` `save_snapshot`) | Looking inside the model at that step; not enough to carry on |

The code's own comment says a full checkpoint is about three times the weights,
because AdamW keeps two running averages for every weight. Measured on this Mac on
6 December 2026, in a disposable data folder, for a run of 2 layers 32 wide with a
context of 64 characters: each later full checkpoint was 382,877 bytes and each
snapshot 126,735 bytes, about 3.0 times. The step 0 checkpoint was 137,993 bytes,
smaller because before the first update the optimiser has no running averages yet.

## How the limit decides

```mermaid
flowchart TD
  accTitle: How a limit chooses files
  A[Every saved file, measured now] --> B{Must it be kept?}
  B -- yes --> C[Kept: counted first]
  B -- no --> D{Does it fit in what the limit leaves? Newest first}
  D -- yes --> E[Kept]
  D -- no --> F[Marked for removal]
  F --> G[You review and confirm]
  G --> H[Removed one at a time, each checked again]
```

The diagram, in words: every file is measured. Files that must be kept are counted
first. Then the other files are taken newest first; each is kept while it still fits
in what the limit leaves, and the rest are marked for removal. The planner is
`plan_retention` in `server/modellab/training/retention/plan.py`.

A file is always kept when it is:

- the newest save, or the newest full checkpoint (training continues from it);
- a full checkpoint, until **Check continued training** has proved the newest one;
- the starting save (step 0, the model before its first training update), always. Lessons read it: the
  first-batch lesson takes the first update again from it, and before-and-after comparisons score it
  against a later step. The removal step itself refuses any step 0 (`Approval` in `training/retention/retire.py`), so the
  panel never offers it. A limit recorded by an earlier version of the lab that asked to remove it still
  works and keeps it, and the panel says so;
- the final checkpoint of a finished run, while **Keep the final full checkpoint** is on;
- open in the lab right now, or protected by a browser tab (**Protect these saved steps**);
- a file the lab has no record of writing, a file it cannot measure, or a file in storage that is being moved, archived or disconnected.

If the files that must be kept are already larger than the limit, the panel says by
how many bytes, and keeps them.

## A worked example, measured on this Mac

The run above was stopped at step 71. It held a full checkpoint at steps 0, 20, 40,
60 and 71 and a snapshot at 10, 30, 50 and 70: 2,176,441 bytes in 9 files. With a
limit of 1,000,000 bytes and **Keep the final full checkpoint** on:

1. Without a check, every full checkpoint is kept (1,669,501 bytes, already over the
   limit), so only snapshots could go.
2. **Check continued training** passed for the step 71 checkpoint. Now only step 71 (newest) and step 0 (starting save) had to be
   kept: 520,870 bytes, leaving 479,130.
3. Newest first: snapshot 70 fits (126,735), checkpoint 60 does not (382,877),
   snapshot 50 fits, checkpoint 40 does not, snapshot 30 fits, checkpoint 20 does
   not, and snapshot 10 no longer fits.
4. **Review removal** held that list; the question read "Remove 4 files, 1,275,366
   bytes?". **Confirm and apply** removed exactly those four. 901,075 bytes remained,
   as the preview said.

## Use it

1. **Preview saved files**: a picture of every saved file in step order (a bar as
   tall as its size; an empty dashed outline for a file that would be removed), the
   kept bytes against the limit, and a table with the reason each file is kept.
2. Type a **Proposed limit in bytes** and choose **Preview this limit**. Nothing is
   removed or recorded.
3. To let older full checkpoints go, choose **Check continued training**. It starts a
   fresh process on the CPU that loads the newest full checkpoint, checks that it holds
   everything carrying on needs (the weights, the optimiser's running averages at that
   step, where the random batches had got to) and that its training inputs are
   unchanged, then makes the next training update from it on the exact next batch and
   checks every number stays finite. It does not compare that update with one the run
   made, because the run has not made it yet. The lab holds a passed check for 60 seconds. Preview again to see what it allows.
4. **Review removal** asks for a fresh preview and holds exactly its list for 60
   seconds. The question names every file and the total. If the list differs from
   your last preview, it says so.
5. **Confirm and apply** records the limit in the run's `checkpoint-retention.json`
   and removes the named files one at a time. Before each one the lab looks again; if
   the file, the limit, the run or anything protecting it changed, it stops there and
   keeps the rest. The result lists each removed file with its length measured just
   before removal. A removed file cannot be brought back.
6. **Turn the limit off** records Keep all, after the same confirmation. Nothing is removed.

![The saved files of a stopped run: seven bars in step order, three dashed for removal, and the kept bytes against a 600,000-byte limit](screenshots/saved-file-limits-picture-light.png)

The picture above is the run from "Try it on a disposable copy" below, previewed with a
limit of 600,000 bytes after a passed check. The question below names the same three
files before anything is removed.

![The question "Remove 3 files, 330,694 bytes?" naming snapshot 2, full checkpoint 4 and snapshot 6, with Confirm and apply and Keep the files](screenshots/saved-file-limits-question-light.png)

## What it never does

These are the owner's decisions of 6 December 2026:

- **Button only.** Every removal follows a fresh preview and your confirmation. A
  save never starts one, and a save made after your preview makes the held list out
  of date, so applying it is refused.
- **Finished runs keep every full checkpoint.** Only their snapshots can go.
- **A run that trained on MPS or CUDA keeps every full checkpoint**, because the check
  runs on the CPU only and could not prove the same result. The lab judges this from
  the run's own hardware records, not from today's machine.
- **Interrupted removals.** If the lab stops part-way through removing a snapshot, it
  finishes that one removal when it next starts, if it can still verify the file and
  its record; otherwise it keeps both and the panel offers **Finish the interrupted removal**. A full checkpoint's interrupted
  removal is never finished at start-up: it waits until you choose **Check continued
  training** and then **Finish the interrupted removal**, and nothing more happens to
  its file meanwhile. Where the file is depends on when the lab stopped: still in place,
  set aside in the run's private `.retire-` folder (described below) once the move was
  recorded, or already gone if only its record was left to clear. If a file had only
  been moved aside, with the move not yet recorded, it is put back and nothing is removed. A file put back this way is kept for good: the
  panel lists it as not recorded by the lab, and no limit removes it. The lab's record
  of a file is its device, inode, length and modification and change times, with no
  copy of its contents; moving a file back always changes its change time, so the lab
  can no longer prove the bytes are the ones it saved. You can still delete the run.
- **A save whose record was left unfinished.** When the lab saves a file in an
  enrolled data folder it writes a marker, then a small record saying the lab wrote
  that file, then removes the marker. If the lab stops between the two, the save is
  complete and the run opens and continues as before, but the marker stays, and the
  panel treats the run's storage as unfinished, so it previews no removals for it. The
  panel lists such saves under **A save's record was left unfinished** and offers
  **Finish the save records**. That checks each save is still exactly the file its
  record describes (the same device, inode, length and times), then writes its
  record again in full and removes the marker; a save that no longer matches keeps its
  marker. It never removes, moves or changes a saved file. It is a button, not a
  start-up step, so that you see which saves it names before anything is written.
- **An empty staging folder.** A removal first makes a private folder named
  `.retire-` followed by 32 letters and digits inside the run's folder, then writes its
  record. If the lab stops between the two, that folder is left empty. When the lab
  next starts in an enrolled data folder, it removes such a folder only if it is
  empty, is the lab's own private folder directly inside a run's folder, and no record
  names it. Anything else stays where it is. Once a removal's record is cleared the
  file is gone and is listed as removed; if the storage then refuses to let the lab
  tidy the folder away, the folder stays with only the removal's small receipt in it,
  the lab's log says so, and start-up leaves it, because it is not empty.
- The training lesson's run, Tiny laboratory runs, other kinds of model, archived runs and runs
  whose storage is moving cannot have a limit.

## Switch it on

Removing files works only in a data folder the owner has **enrolled**. Enrolment is a
one-time record at the top of the data folder (the file `.retention-enrolment` and the
folder `.retention-admission/`, made by `enrol` in `server/modellab/catalogue/admission.py`; the command below imports it by
its older name, `modellab.retention_admission`, which still works).
It lets this lab, and only this lab, remove files you confirm, and it turns on the
lab's protection of saved files that are being read. Nothing in the lab or the browser
can create it, and there is no way to undo it from the browser. Without it, the panel
still previews and says that removing is switched off.

Only the owner does this, by hand, with the lab stopped, from the repository folder:

```sh
cd server && uv run python -c "from pathlib import Path; from modellab.retention_admission import enrol; enrol(Path('../data').resolve())"
```

Then start the lab again. Read this guide first, and keep a backup of anything you
cannot train again.

What enrolling does and does not do, as tried on a disposable older lab on 29 December 2026:

- It adds exactly two entries at the top of the data folder (`.retention-enrolment`, and the
  folder `.retention-admission` with two empty files in it) and changes nothing else. Running it
  again on an enrolled folder changes nothing.
- It does not check that the lab is stopped. A lab left running carries on as before, with
  removing switched off, until it is started again.
- Saves the lab wrote before enrolment count as written by the lab, so once the lab is started
  again a limit can offer them for removal, each only after your preview and confirmation.

### A copied or restored data folder

The enrolment record names the data folder's own files by their identity on disk, not by
their names. A copy of an enrolled data folder (a backup restored from elsewhere, or the folder
copied to another disk) has new identities, so the lab refuses to start on it and says its
data folder's enrolment cannot be used. To use the copy, with the lab stopped, delete the two
enrolment entries in it and start the lab:

```sh
rm -r "<copy>/.retention-admission" "<copy>/.retention-enrolment"
```

The copy then has removing switched off. You can enrol it with the command above, naming the
copy. Its runs keep every saved file there: the lab's record of each save names the original
folders, so every copied save counts as not recorded by the lab.

The same refusal is given while the lab runs if the drive holding its data folder is
disconnected. Reconnecting the drive is not enough: stop the lab and start it again.

## Try it on a disposable copy

The owner's decision of 6 December 2026: try removing files first on a disposable copy
of the lab with enrolment, and leave the real data folder unenrolled.
`scripts/retention-tryout.sh` makes that copy and starts a second lab on it. From the
repository folder, while no run is training:

```sh
PORT=18330 scripts/retention-tryout.sh
```

It reads the repository's `data` folder (or the folder you name after it) and changes
nothing there. It copies it into a new folder in the temporary directory; on a Mac, when
the copy is on the same volume as the data folder, it is made of clones, which share the
original's space until one side changes. Anywhere else the copy takes the full size, so
the script first checks there is room for it with a tenth of its size (at least 1 MB) to
spare, and stops if there is not, or if the space cannot be measured. It
leaves out `access-token`, `fleet-key`, `fleet-machine-id`, the `fleet` folder (the machines
the lab added, with their keys) and any enrolment, removes the archive folder and named storage
locations from the copy's `settings.json`, and leaves out any link that points outside the
copy (such as a downloads folder kept on another drive), so the copy cannot reach files
kept outside it. A download left unfinished (queued, or cut off mid-transfer) would carry
on when a lab starts, so the copy's are paused: the try-out lab starts no download by
itself, and you can resume one there if you want it. It enrols the copy and starts a lab on it at `http://127.0.0.1:18330`. It refuses ports 8321
and 8399, a port already in use, and a destination that already exists. Add `--no-start`
to make the copy without starting it; the script prints the command that starts it.

Starting the try-out lab runs the lab's own `scripts/start.sh`. That brings the server's
and the web app's packages up to date and rebuilds the web app inside the repository's
`web/dist` folder, which git ignores, so no tracked file changes. The try-out lab then
takes a few seconds to start: about 15 seconds on this Mac on 20 December 2026, with the
packages already installed. Open its address once it answers.

Runs copied this way keep every saved file in the copy. The lab's record of each save
names the folders it was written in, and copied folders are new folders, so the panel
lists every copied save as not recorded by the lab, which no limit removes. To see
files go, train a new run in the try-out lab, on the CPU, with snapshots, stop it part
way, then use **Preview saved files** on its row in Storage.

Tried on 18 December 2026 with a small practice lab as the source: a new run of 1
layer 32 wide, stopped at step 12, held full checkpoints at 0, 4, 8 and 12 and
snapshots at 2, 6 and 10, 871,334 bytes in 7 files. With a limit of 600,000 bytes and
a passed **Check continued training**, **Confirm and apply** removed checkpoint 4 and
snapshots 2 and 6, 330,694 bytes, and left 540,640. The source folder's files were the
same afterwards. To list the sizes yourself, before and after:

```sh
ls -ln "<copy>/runs/<run id>/checkpoints" "<copy>/runs/<run id>/snapshots"
```

When you have finished, stop the try-out lab with Ctrl-C and delete the copy with the
`rm -rf` line the script printed.

## How this compares with standard tools

Hugging Face's `Trainer` has `save_total_limit`: "Maximum number of checkpoints to
keep. Deletes older checkpoints in `output_dir`. When `load_best_model_at_end=True`,
the best checkpoint is always retained plus the most recent ones." It deletes
older checkpoints itself, with no question asked, and counts checkpoints, not bytes. Source: Hugging Face
Transformers documentation, Trainer, TrainingArguments
(https://huggingface.co/docs/transformers/main_classes/trainer).

The lab's version is deliberately slower and stricter: it counts measured bytes,
removes only after you confirm the exact list, checks each file again just before
removing it, and proves continuation before an older full checkpoint can go. That
suits a teaching lab where the files are small and the point is to see each one. A
large training job with checkpoints of many gigabytes would not stop for a person at
every save.

## What this Mac cannot prove

- The removal steps were tested on this Mac's APFS disk. Linux filesystems and their
  access-control lists have not been tested here.
- A real MPS run was checked on a Mac: its check is refused and every full checkpoint is
  kept, while a CPU run is checked and thinned. No real CUDA run was checked; there the
  refusal is tested with recorded devices.
- Unplugging a real external drive mid-removal was not tried; tests detach a temporary location.
- Power loss: tests kill a child process with SIGKILL at each step of a removal, which
  does not prove that data written with `fsync` survives a power cut.
- A full disk is tested by injecting the error and, on a Mac, by filling a small
  disposable disk image, never a real drive.

See also [Storage and training time](storage-and-timing.md) and the
[glossary](glossary.md#checkpoint-retention-policy-retention-policy-save_total_limit-saved-file-limit).
