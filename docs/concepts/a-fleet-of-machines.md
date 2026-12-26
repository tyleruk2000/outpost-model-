# A fleet of machines

Send a training run from this lab to another computer that runs Model lab, follow it
there, and compare it with the same run made here. This guide does it once from nothing,
shows every message that crossed between the two labs with its measured size, and says
what the signature on those messages protects and what it does not.

## Why use a second machine

The most common question after "my run is slow" is "would another computer be faster,
and why?". The honest way to answer it is to train the *same* run on both computers and
compare what each measured. Three situations where that helps:

- You have a laptop and a desktop with a graphics card. You train on the desktop but
  start and watch the runs from the laptop.
- A class or club has a few mixed computers and gives each one the same small run, to
  see how much the hardware matters.
- In industry, the same idea, much larger, is a system that queues training jobs and
  sends each to one of a pool of graphics-card machines. The lab shows the bare bones of it: a queue on each
  machine, one place that decides where work goes, and results that stay where they were
  made.

The lab you use is the **control lab**. Each other computer, started with **fleet access**
on, is a **machine**, and together they are a **fleet**. You add a machine with its
address and its **fleet key**, a secret the machine makes for itself. The run trains
on the machine, in that machine's own queue, and its weights and saves stay there; the
control lab keeps a **copy as fetched** of the rows the machine reports, so it can draw
and compare the run even when the machine is off.

## Try it on one computer

Two labs on one computer are enough to see every step: the second lab, started with
fleet access on, is the machine. Everything below was done this way on 21 December 2026,
and the words in bold are the labels on the screens.

1. Start your usual lab with `scripts/start.sh`; it is the control lab, at
   `http://127.0.0.1:8321`.
2. In a second terminal, in the same repository folder, start a second lab with its own
   port, its own data folder and fleet access on:

   ```sh
   PORT=8322 MODELLAB_DATA="$HOME/modellab-machine" MODELLAB_FLEET_PEER=1 scripts/start.sh
   ```

   Its terminal says where the key is, never the key itself:

   ```text
   Fleet access is on: a control lab that holds this lab's fleet key can send it runs.
     Made a new fleet key in /Users/you/modellab-machine/fleet-key
     Read it with: cat /Users/you/modellab-machine/fleet-key
     Fleet key short id: ce9794dc9545
     Machine identity: 46ec411ac14f9db0c3f618f56f1ff35d
   ```

3. In the control lab, make the run to send: the built-in sample dataset, a character
   tokeniser fitted on it, and a GPT run at Tiny size with 200 steps, seed 0 and device
   auto (the [walkthrough](../walkthrough.md) shows the Datasets, Tokenisers and Train
   screens). Wait until it has finished.
4. Open **Machines** (in the lab menu, between Storage and Settings) and choose **Add a
   machine**. Give a **Name** (here "Desk"), the **Address** `http://127.0.0.1:8322`, and
   paste into **Fleet key** what `cat` printed in the second terminal. Choose **Add the
   machine**. The control lab sends the machine one signed `hello`; the card that appears
   says **Reachable** and lists what the machine reported: its own name (**It calls
   itself** "Model lab"), operating system, lab version, fleet protocol, PyTorch, devices
   (`mps, cpu` on a Mac), memory, free disk and room in its queue. Compare **Key short
   id** with the "Fleet key short id" line in the second terminal: they must match.
5. Open the finished run's page in Runs and choose **Run these settings on another
   machine**. Under **Choose a machine**, choose Desk, then **See what would be sent**. The control
   lab asks the machine which of the run's data it already holds, by sending the SHA-256
   hashes of the text and the tokeniser, and lists under **What
   would be sent** everything that would leave this computer: the dataset "Sample" (35 kB,
   75 passages, one document, `sample.txt`, not private), the character tokeniser (57
   tokens, 542 bytes) and the run with every setting (526 bytes). Only those hashes have
   left; the run and its data have not.
6. Under **Your choices for this send**, leave **Device** at auto, tick **Send the data
   listed above to Desk**, and choose **Send a copy of the data and the run**. The page
   then takes one step every 2 seconds while it is open and in view: **Sending the
   dataset**, **Desk is building it into a dataset**, **Sending the tokeniser** and
   **Queuing the run on Desk**, each marked done, then "Queued on Desk. It trains there
   in its queue, beside that machine's own runs."
7. Choose **Follow the run on Desk**. The page of the copy asks the machine for new rows
   every 2 seconds while it is open and the run has not ended, and draws the loss from
   them. Every figure on it is labelled "Reported by Desk", because this lab did not
   measure it. Runs lists the copy under **Sent to other machines**.
8. To compare the two, choose **Compare with the run it was sent from** on the page of the
   copy. It is there while the run here still exists, and opens
   `/runs/compare?ids=<local run>,m:<machine identity>:<remote run>`: the run here beside
   the copy from Desk.
9. When you have finished, stop the second lab with Ctrl-C. The control lab still shows
   the copy; the machine card says **Not answering**.

On the second lab, the run is listed in its Runs screen as "Sent by Model lab", and the
dataset and tokeniser are in its own Datasets and Tokenisers screens, each marked
"Received from Model lab" there and in Storage; the person at that computer can stop or
delete them there like any of their own.

## What crossed between the two labs

The control lab makes every request; the machine only answers. The sizes are the bytes
of each message's body, counted on the way by a small program that sat between the two
labs and passed every byte on: three repetitions of the example above, and the walk
through the screens, 179 messages in all. A size given as one number was the same every
time. On top of each body, the request's headers, which carry the signature, added 570 to
849 bytes, and the answer's 720 to 726. That was fleet protocol 1; protocol 2 adds one
header, the identity of the machine a request is for, to every request but an add's first
`hello`: 59 bytes more, counted from its text, not measured.

```mermaid
flowchart TD
  accTitle: One send in order, each request with its measured size
  A[Control lab: original data, key, record of the send] -->|1 hello: 31 B| B[Machine says who it is: 340 B]
  B -->|2 have: 247 B| C[Machine says what it holds: 45 to 47 B]
  C -->|3 dataset export ZIP: 35,483 B| D[Machine builds its own copy of the dataset]
  D -->|4 tokeniser: 542 B| E[Machine keeps the tokeniser]
  E -->|5 run: 885 or 886 B| F[Machine queues the run and trains it]
  F -->|6 progress every 2 s: up to 96 kB| G[Control lab keeps the copy as fetched]
  G -->|7 stop: no body| H[Machine stops the run between steps]
```

Each arrow is one request from the control lab with the size of its body; each box says
what the machine does with it and the size of its answer where it is short. Arrows 3 and
4 are sent only when the machine lacks that data, and 7 only if you press Stop. The run's
weights and saves stay on the machine's disk; only reports and rows come back.

| # | Message | What it carries | Request body | Answer body |
|---|---|---|---|---|
| 1 | `hello` | This lab's name; back, the machine's identity, name, versions, devices, memory, free disk and room in its queue | 31 bytes | 340 bytes |
| 2 | `have` | The SHA-256 fingerprints of the training text, the validation text and the tokeniser; back, which of them the machine holds | 247 bytes | 45 to 47 bytes |
| 3 | The dataset | First its name, size and private mark (232 bytes), then the export ZIP, then a check that the machine built it (answer 186 bytes) | 35,483 bytes | 49 bytes |
| 4 | The tokeniser | Its `tokeniser.json` | 542 bytes | 31 bytes |
| 5 | The run | The run's name, this lab's name, every setting and the three fingerprints | 885 or 886 bytes | 44 bytes |
| 6 | Progress | Each time: the run's report (689 to 884 bytes), a page of new loss rows (33 to 95,841 bytes; the largest was every row of the finished run at once) and a page of hardware rows (405 to 3,490 bytes) | none | as listed |
| 7 | Stop | Asks the machine to stop that run | none | 44 or 45 bytes |

A check from the Machines screen is a `hello` and a `status` (answer 125 bytes while the
machine was idle). Following one 200-step run took 4 to 14 rounds of progress, depending
on how long it trained, and 97 to 111 kB of loss rows in all. The whole first send, from
the preview's `hello` to the last progress page, was 19 to 49 messages and about 49 to
67 kB from the control lab and 117 to 168 kB back. Sending the same run a second time sent
no data: `have` found both the dataset and the tokeniser on the machine, and only the
run's settings went.

The ZIP is 35,483 bytes because the export holds the training and validation text three
times over (plain text, JSON lines and Parquet) with a README and a list of sources and
document names, compressed: 17,802 bytes of training text and 1,977 bytes of validation
text in this sample.

## The measured example

Measured on the owner's Mac on 21 December 2026: an Apple M2 Max with 12 processor cores
and 32 GiB of memory (the machine card shows 34.4 GB), every lab at version `0.1.0+4954c978` with PyTorch 2.15.0 and Python
3.15.2, each lab using 6 CPU threads (half the processor's, the lab's default). The run:
the built-in sample, the character tokeniser, Tiny size (2 layers, 2 heads, width 64,
context 64), batch 32, 200 steps, seed 0, an evaluation every 50 steps. The same run was
trained three ways: in the control lab with device auto, which placed it on the CPU; on a
machine with device auto, also the CPU; and on a machine with the device set to `mps`,
the Mac's own graphics processor. That was repeated six times, each time with new labs
and new data folders.

**All the labs ran on the same Mac, so the hardware was the same; and the Mac was shared
with other work the whole time.** Its load average over one minute, the number of
processes running or waiting to run, averaged, was between 6.2 and 22.6 during the
repetitions; with 12 cores, 12 is about one for each core. That is why each figure below is a range of six, not one
number.

| Six repetitions | This lab, CPU | Machine, CPU | Machine, Apple GPU (`mps`) |
|---|---|---|---|
| Mean speed | 41,111 to 153,423 tokens/s | 24,918 to 134,588 tokens/s | 105,912 to 179,536 tokens/s |
| After warm-up (median) | 41,730 to 159,631 tokens/s | 26,249 to 152,092 tokens/s | 122,111 to 202,269 tokens/s |
| Training-step time to reach 2.286 | 2.67 to 9.96 s | 3.04 to 16.44 s | 2.28 to 3.87 s |
| Peak memory of the lab | 569 to 606 MB | 522 to 611 MB | 585 to 735 MB |
| Peak GPU memory | no GPU used | no GPU used | 2.23 to 2.31 MB |
| Final validation loss | 2.2862714171409606 every time | 2.2862714171409606 every time | 2.2862712383 to 2.2862713218 |

How to read each row:

- **Mean speed** is all the tokens trained on (32 × 64 = 2,048 a step) divided by all the
  time the steps took, as each lab measured with its own clock. Evaluations and saves are
  not in a step's time.
- **After warm-up** is the median speed of steps 11 to 200. The first steps also set up
  memory and, on a graphics processor, prepare its programs; the cut at 10 is the lab's
  choice, not a measured boundary. The gap shows on the Apple GPU: in one repetition its
  mean was 119,525 tokens/s but its median after warm-up 186,253.
- **Training-step time to reach 2.286** adds each step's own seconds from step 1 to the
  first evaluation at or below 2.286, the higher of the runs' final validation losses,
  so every run reaches it (here at step 200). It is never a difference between two
  computers' clocks.
- **Peak memory of the lab** is the whole lab process, the server included, sampled every
  2 seconds. In three repetitions the `mps` run was the second run in a machine lab that
  had already trained the CPU run; those are the three highest values, 654 to 735 MB,
  against 585 to 591 MB in a lab that trained only the `mps` run.
- **Peak GPU memory** is what PyTorch allocated on the device, at the same samples every 2
  seconds. A run of about 3 seconds has one or two samples, so the peak depends on where
  they fell: four more `mps` runs of the same settings, in this guide's review on the same
  day, gave 2.29 to 17.7 MB. On a Mac the graphics processor shares the computer's memory;
  on an NVIDIA card it is the card's own. Across kinds of device the comparison says "not
  comparable: different kinds of memory" and does not rank them.

What the numbers show:

- **The same hardware gave very different speeds.** The machine's CPU run went at 24,918
  tokens/s in one repetition (load average 6.2 before it, 22.6 after) and at 76,738 to
  134,588 in the other five. A lab does not record what else its computer was doing,
  so one run on each of two computers cannot say which computer is faster. The
  comparison never says "faster".
- **On a shared Mac these runs cannot say how much the graphics processor helps.** With
  device auto the lab put the run on the CPU on both labs, because it has fewer than a
  million parameters (`AUTO_CPU_BELOW` in `server/modellab/training/worker.py`). Forced
  onto `mps`, its median speed after warm-up was 122,111 to 202,269 tokens/s against
  26,249 to 159,631 for the CPU runs: the two ranges share values.
- **The same settings and data on the same kind of device gave identical losses.** In all
  six repetitions the CPU run in the control lab and the CPU run on the machine recorded
  the same training-batch loss at all 200 steps and the same validation loss at all 4
  evaluations, to the last digit; the comparison says "Identical losses".
- **The graphics processor's losses differed in the last digit.** Against the CPU runs,
  the `mps` runs differed from step 1 (4.0580573081970215 on the CPU, 4.058056831359863
  on `mps`), in 104 to 123 of the 204 values, by at most 4.77e-7, the gap between
  neighbouring 32-bit numbers near 4. The `mps` runs also differed from each other: of
  the ten measured that day (six here, four in the review), no two were identical; each
  pair first differed somewhere from step 8 to step 40, in 33 to 69 of the 204 values, by
  the same at most. These runs do not show why. One possible cause, not tested here, is
  that the graphics processor adds the same numbers in a different order from run to
  run. It is not one device learning better.

Rows for other kinds of machine stay **not measured yet** until someone runs the checks
in [Check it on your own machines](#check-it-on-your-own-machines):

| Machine | Mean and after warm-up speed | Training-step time to 2.286 | Peak memory |
|---|---|---|---|
| Linux with an NVIDIA graphics card | not measured yet | not measured yet | not measured yet |
| Raspberry Pi | not measured yet | not measured yet | not measured yet |
| The lab in a container | not measured yet | not measured yet | not measured yet |

### Check it yourself: the commands and every repetition

Three labs ran with `python -m modellab` from the `server` folder, each with its own new
data folder and `PORT`: the control lab on 18401 (fleet access off), machine A on 18402
and machine B on 18403 (each with `MODELLAB_FLEET_PEER=1`). In the repetitions marked
"relay", B was replaced by the counting program, listening on 18403 and passing every
byte on to A, and the `mps` run went to A after the CPU run. The control lab made the
sample dataset, the character tokeniser and the run through its own API (`POST
/api/datasets`, `POST /api/tokenisers`, `POST /api/runs` with the Train form's defaults,
the Tiny preset, `steps` 200, `seed` 0, `device` auto), added each machine with `POST
/api/fleet/machines`, sent with `POST /api/fleet/machines/<machine>/send-preview`, `POST
/api/fleet/sends` and `POST /api/fleet/sends/<id>/advance` every 2 seconds, followed with
`/api/fleet/runs/<machine>/<run>/progress`
every 2 seconds, and read every figure from
`/api/fleet/compare?ids=<local>,m:<machine>:<run>` (the page header
`X-Modellab-Page: 1` goes with each request that reaches a machine). `uptime` was read
before and after each repetition.

| Repetition | Load average before → after | This lab, CPU | Machine, CPU | Machine, Apple GPU |
|---|---|---|---|---|
| 1 (relay) | 6.75 → 6.85 | 142,881 / 144,114 tokens/s; 2.87 s; 574 MB | 124,303 / 125,430 tokens/s; 3.30 s; 569 MB | 119,525 / 186,253 tokens/s; 3.43 s; 715 MB |
| 2 (three labs) | 6.73 → 6.18 | 135,459 / 136,994 tokens/s; 3.02 s; 596 MB | 130,933 / 135,559 tokens/s; 3.13 s; 586 MB | 179,536 / 192,644 tokens/s; 2.28 s; 585 MB |
| 3 (relay) | 6.18 → 22.56 | 93,532 / 118,051 tokens/s; 4.38 s; 590 MB | 24,918 / 26,249 tokens/s; 16.44 s; 522 MB | 105,912 / 122,111 tokens/s; 3.87 s; 654 MB |
| 4 (three labs) | 22.56 → 17.58 | 41,111 / 41,730 tokens/s; 9.96 s; 606 MB | 134,588 / 135,005 tokens/s; 3.04 s; 568 MB | 171,740 / 202,269 tokens/s; 2.39 s; 591 MB |
| 5 (relay) | 17.58 → 16.28 | 153,423 / 159,631 tokens/s; 2.67 s; 569 MB | 76,738 / 152,092 tokens/s; 5.34 s; 587 MB | 162,169 / 181,785 tokens/s; 2.53 s; 735 MB |
| 6 (three labs) | 16.28 → 14.89 | 98,566 / 128,917 tokens/s; 4.16 s; 591 MB | 87,976 / 117,744 tokens/s; 4.66 s; 611 MB | 162,818 / 182,404 tokens/s; 2.52 s; 588 MB |

Each cell: mean speed / median speed after warm-up; training-step time to reach 2.286;
peak memory of the lab. The load average is the one-minute figure `uptime` printed.

## Signed, not encrypted

Every request and every answer between two labs carries a **message signature**
(HMAC-SHA256) made with the machine's fleet key. Only a holder of the key can make one,
and changing one byte of what it covers breaks it: for a request, the method, the address
and path, the time, the nonce, the control lab's identity, the identity of the machine it
is for and the body; for an answer, its status and body. So nobody without the key can make a
machine train, change a run's settings on the way, or pass off forged results as the
machine's. The key itself never crosses the network: only signatures made with it, and
its short id.

Nothing is encrypted. Anyone who can see the traffic between the two computers can read
it. The capture in this example showed, readable:

- the control lab's name (in every `hello`, announcement and run) and both labs'
  identities, the key's short id, the time and a random **nonce** on every request;
- what the machine reports about itself: its name, operating system, lab and PyTorch
  versions, devices, memory and free disk, and what it is training;
- the fingerprints of the data;
- the dataset's name, size and private mark, and the whole export: the training and
  validation text, source labels, document names and the README. The ZIP is compressed,
  not encrypted: anyone who records it can unpack it;
- the tokeniser;
- the run's name and every setting, the sample prompt among them;
- the run's reports and loss rows as it trains, including the sample text it writes at
  each evaluation.

The fleet key was in none of the 179 messages captured. The computer's own
name (what `hostname` prints) is never sent: a lab calls itself "Model lab" unless it was started with
`MODELLAB_LAB_NAME` set to another name (cut to 80 characters).

### Encrypt the traffic with an SSH tunnel

Where what you send matters, reach the machine through an **SSH tunnel**, or a private
network tool such as Tailscale that encrypts, and the lab does not need to know. On the
control lab's computer, with `name@that-computer` replaced by your SSH login on the
machine's computer:

```sh
ssh -N -L 127.0.0.1:18421:127.0.0.1:8321 name@that-computer
```

Leave it running, start the machine's lab there without network mode (`MODELLAB_FLEET_PEER=1
scripts/start.sh`, which answers only on that computer), and add the machine here as
`http://127.0.0.1:18421`. The send screen then says the address is **This computer
(loopback)**: the traffic leaves this computer only inside SSH's encryption. The first port
is on the control lab's computer and may be any free one; `8321` is the machine's port.
This form of the command was checked on 21 December 2026 with an SSH server on the same
Mac (on its own port, so the command also had `-p` and a key file): a control lab added
the machine as `http://127.0.0.1:` and the tunnel's first port, and checked it, every
message crossing the tunnel.

### Type the key only where it cannot be read on the way

The fleet key goes once from your browser to the control lab, in the add form. If you use
the control lab from another computer over plain HTTP (network mode), that form crosses
the network readable like everything else. Type the key on the control lab's own
computer, or reach the control lab through an SSH tunnel.

### What the key protects, and what it does not

A machine checks every request in this order: the key's short id, the signature over the
headers (the body is covered by its SHA-256, a signed header, so a request without the key
is refused before its body is read), the machine it is for, the time and the nonce. A
request names the **machine identity** it was signed for, so a request recorded on its
way to one machine is refused by another that holds the same key (two computers given
one `fleet-key`): that machine answers, signed, that the request was not signed for it,
and the control lab shows **Identity changed**, because a different machine answered.
Only the first `hello` of an add goes before the identity is known, so it names none; it
only reads. It refuses a time more than
300 seconds from its own clock, which is why a machine whose clock is wrong says by how
many seconds (the **clock difference**), and a nonce it has already accepted in the last
660 seconds. The answer is signed too, over the request's nonce and signature, so an old
answer cannot be passed off as the answer to a new request.

The machine keeps the nonces in memory, so a restart forgets them. A recorded request can
therefore be sent to it once more after a restart, until its time is more than 300
seconds from the machine's clock: a few minutes at most. That is a **replay attack**, and
each operation is written so that doing it twice changes nothing more. Each case below was
tried on 21 December 2026 by sending recorded requests to a machine lab after a restart:

- sending the same run again gives back the same run, never a second one: the machine
  keeps each request's id on disk, and a run deleted since then stays deleted;
- asking to stop a run that has stopped changes nothing;
- `hello`, `status`, `have`, a dataset's status and the progress pages only read;
- a dataset upload names a place the machine made for it in memory, which the restart
  forgot, so a recorded upload is refused;
- a recorded announcement of a dataset the machine holds answers that it holds it. If the
  machine no longer holds it (its person deleted it in those minutes), the announcement
  makes a new place for an upload in memory, which writes nothing and takes one of the
  machine's 2 places for receiving a dataset for up to 10 minutes;
- a recorded tokeniser is the same tokeniser: the machine keeps one copy of it, so the
  only change a replay can make is to put back a tokeniser that the machine's person
  deleted in those few minutes, if the dataset it was fitted on is still there.

The key does not protect against someone who holds it. Anyone with a machine's key can
use that machine as a control lab can, and can claim to be any control lab, so they can
also read and stop the runs other control labs sent it. They can:

- queue GPT runs, up to the machine's ordinary limit of 10 waiting runs, each within the
  size limits below, and at most 100 runs held on the machine from all control labs
  together;
- send it datasets of up to 50,000,000 bytes each, at most 2 at a time and 48 in all, each
  refused unless the machine keeps 1 GiB plus twice its size free; and tokenisers of up to
  8 MiB, at most 48 in all. Dataset after dataset, that can fill its disk down to about those
  margins: a training run is warned about below three checkpoints' worth of free space
  and stopped below two, and the machine's saved-file limits apply to the runs as to its own;
- ask what it is doing and whether it holds data with given fingerprints.

They cannot delete anything, replace a tokeniser or dataset the machine holds, read
files or settings, browse its folders, or read the names or data of the machine's own
runs. If a key was shared or copied, replace it:
stop the machine's lab, delete its `fleet-key` file and start it again. Every control lab
that used the old key is then refused (its card says "Key refused"), and you remove the
machine there and add it again with the new key.

### What a machine takes from a control lab

A machine holds what a control lab sends to the limits below, whoever sends it. They are
named constants in the code, chosen on 24 December 2026 for this lab's own presets and
the guide's example run; none of them was measured as the most a machine can hold. A run
made in the machine's own browser is held to none of them: its person chose it.

| What | Limit | Why this number |
|---|---|---|
| Context length of a sent run | 512 tokens | Twice the Medium preset's 256. Each layer's attention scores grow with the square of the context. |
| Tokens one step trains on (batch size times context length) | 16,384 | Eight times the example run here (32 × 64) and twice the Medium preset with the Train screen's batch of 32 (32 × 256). What a step keeps for its backward pass grows with it. |
| Steps | 20,000 | Forty times the Train screen's 500. A run holds the machine's only training place for as long as its steps take. |
| Parameters | 30,000,000 | Five times the Medium preset (about 6 million): about 480 MB for the weights, their gradients and the optimiser's two running averages, at 4 bytes each. |
| The lab's estimate of the run's peak memory while training | Half the memory the machine reports | The estimate counts the weights, their gradients and the optimiser's two running averages; the batch of token ids; and what each layer keeps for the backward pass: its attention scores (batch × heads × context × context numbers), 16 arrays of batch × context × width numbers, and, for the logits and the loss, four of batch × context × vocabulary. It adds a quarter and working space, and 1 GiB more for a run the machine would train on MPS, so that it came out above the peak physical footprint and the MPS driver's memory of every run measured (below). The other half of the memory is for the operating system, the machine's lab and its person's own programs. |
| Runs a machine holds from one control lab | 30 | Three times the queue of 10. |
| Runs a machine holds from all control labs | 100 | Its person sees each one on Runs; the bound on what a key holder can leave there. |
| Tokenisers a machine keeps from one control lab | 16 | One send carries at most one tokeniser, and none when the machine has it already. |
| Tokenisers a machine keeps from all control labs | 48 | At most 8 MiB each: 384 MiB of tokenisers in all. |
| Datasets a machine keeps from one control lab | 16 | As for tokenisers; uploads still to arrive count too. |
| Datasets a machine keeps from all control labs | 48 | Each is also refused unless the disk keeps 1 GiB plus twice its size free; the count bounds how many builds and Datasets rows a key holder can leave. |

The Train screen shows this estimate too, under **Memory and saved files**, as the
**estimated peak while training**, for the device the lab would train the run on, from
the same code as the check. Beside it are the figures the screen showed alone before,
which count the weights, gradients, optimiser state and batch and leave out activations
and working space. Until 25 December 2026 a machine checked those against a quarter of
its memory, which did not protect a small machine: a run
within every other limit (12 layers of width 448 with 8 heads, context 512, batch 32, a
vocabulary of 256) had an estimate of 0.47 GB and took 10.4 GB at its peak on a Mac's CPU.

The present estimate was fitted on 25 December 2026 to 15 runs, from 1 layer of width 8
to that one, each trained for three steps through the lab's own training code in a fresh
process on a Mac (PyTorch 2.15), on its CPU and on its graphics processor (MPS). Each was
measured four ways: the process's peak resident memory, its peak physical footprint, the
memory the MPS driver held, and PyTorch's own count of the CPU arrays it had made and not
yet freed. Counting what each layer keeps came to 4 to 22% more than PyTorch's count in
every run; with its margin and working space the estimate was 8% to 2.4 times the largest
of the measurements, the most for the smallest runs, where the fixed working space of
256 MiB is most of it. For the run above it is 14.4 GB. Training it grew the process's
resident memory by 9.6 and 10.5 GB in two measurements on the CPU, and the MPS driver held
11.0 GB, so a machine with 16 GB refuses it and one with 32 GiB takes it. Most of that
run's memory is not its attention scores (3.8 GB counted) but the 16 width-sized arrays
of each layer (5.9 GB). Dropout adds more: with a dropout of 0.2 PyTorch counted 16.7 GB
for the same run, and resident memory grew by 16.2 GB (and by only 11.6 GB in an earlier
measurement, when macOS was compressing memory: resident memory then reads low).
A review that day trained 44 more runs for six steps each, chosen to stress each part
of the estimate (context 512 with a small width, 29 million parameters at a context of
32, vocabularies of 8,192 to 50,257 with tied and untied embeddings, 64 heads, 16,384
tokens a step, dropout on and off). On MPS the physical footprint of some came out above
the estimate as it then was, by up to 9%: small runs, and runs of one or two layers with a
large vocabulary. PyTorch's MPS allocator places every array of 10 MiB to 512 MiB in a
block of 1 GiB that it reserves whole, so up to 1 GiB can be reserved and not used. The
estimate now adds 1 GiB for a run the machine would train on MPS (a run that names MPS, or
one left to choose of a million parameters or more, on a machine that reports MPS
first); with it, the estimate was at least 1.23 times the footprint of every run in that
review on MPS and at least 1.28 times that of every run on the CPU. A whole lab training two of those runs
with an evaluation and a checkpoint saved every three steps grew by no more than the
same run trained alone, give or take 0.1 GB; the lab itself took about 0.3 GB before
the run. Resident memory is not what the estimate keeps under on macOS: trained for 200
steps on the CPU, the resident memory of two small runs kept growing, to 1.3 and 2.3 GB
against estimates of 0.66 and 1.54 GB, while their physical footprint stayed at 0.2 and
0.9 GB. macOS goes on counting memory a program has freed for reuse as resident until it
needs that memory back.
When a run is too large, the refusal says which part of the estimate is largest and
which settings shrink it.

Not measured: Linux (a Raspberry Pi among them), an NVIDIA card, or another PyTorch
version. On an NVIDIA card the run's arrays are in the card's own memory, which the
machine does not report, so the check does not keep such a run within the card. The
machine's figure is its whole memory, not what is free when a run arrives, so a machine
already busy with other programs can still run short: the check makes running out less
likely, and does not rule it out.

The size limits are checked twice. When you choose **See what would be sent**, the
control lab checks the run against them, with the memory the machine reported in its
`hello`; a run past one is refused there, before any export is made, and the send screen
says "Too large for that machine", which limit the run passed, with the run's figure
and the limit, and that nothing was sent. The machine checks again when the run arrives,
before it is queued and before it loads the run's text to train on. A control lab of an
older version, which does not check, sees the machine's refusal quoted on the send screen
("Desk said: …"), with any data it had already sent left on the machine. The machine's figure is its
whole memory, as its card shows it; it does not report a graphics card's own memory, so
the check uses the computer's memory even for a run on an NVIDIA card.

Every run a control lab sent counts while the machine holds it, whatever its state:
waiting, training, paused, finished, failed, interrupted or stopped. Stopping a run does not free its place;
only the machine's person deleting it does, on its Runs screen or in Storage. A received
tokeniser or dataset counts the same way until its person deletes it. A tokeniser the machine
already holds with the same bytes, fitted on the same text, is given back as it is and
takes no place: a tokeniser its person made is never marked and never replaced. One more
run or tokeniser past a count is refused, and the send screen quotes the machine. The
count for one control lab keeps two honest control labs from crowding each other out;
since a key holder can claim to be any control lab, only the count for all of them
together bounds what a key holder can leave on the machine.

A machine that holds the key can still report numbers that are not true. That is why the
control lab labels every remote figure "reported by" the machine, bounds the size of every
answer, refuses answers of the wrong shape and shows a machine's own words only as a
quoted line.

### Fleet access is off until you turn it on

`MODELLAB_FLEET_PEER` is off by default. With it off, the machine addresses under
`/api/fleet/peer/v1/` answer as any unknown address does. Turning it on lets anyone who
holds the key use the operations above, and lets anyone who can reach the lab, key or not,
see that fleet access is on. On its own it adds nothing to where the lab listens: without
network mode the lab still answers only on its own computer, so a control lab elsewhere
reaches it through an SSH tunnel. With network mode, the machine addresses need the
fleet key and not the access token; the rest of the lab is protected as before.

On the machine, a run a control lab sent is listed in Runs as "Sent by" that lab's name,
and a dataset or tokeniser it sent is marked "Received from" that name in Datasets or
Tokenisers and in Storage; the person at the machine can stop or delete them there. No screen says that fleet access is on, which
control labs have asked, or that a request was refused. The terminal says fleet access is
on when the lab starts, and its log has a line for each request with its path and answer
code, never the part after `?` or the body.

To turn fleet access off, stop the lab and start it again without `MODELLAB_FLEET_PEER`.
The files stay: `fleet-key`, `fleet-machine-id`, the records under `fleet/received`, and
the datasets, tokenisers and runs that were sent, with their marks, until you delete them.

### Private data is asked about every time

A dataset marked private, or a tokeniser fitted on one, is sent only after you tick **Send
this private data to <machine> without encryption** for that send. The tick is never
remembered. If a machine later loses data it was sent, the control lab sends ordinary
data again on its own at most twice, and says so on the send ("sent again"); private data
it never sends again without asking: the send stops with "Private data not sent again".

### Removing a machine, and copies of a data folder

Removing a machine on the Machines screen deletes, in this lab, its record and the copy of
its key. Nothing on the machine changes, and the copies of runs sent to it stay on Runs
until you forget each one.

A data folder holds `fleet-machine-id` (the lab's **machine identity**), `fleet-key` and
the `fleet` folder (the machines this lab added, with their keys). A copy of the folder,
such as a cloned Raspberry Pi card or a Docker backup restored into a second container,
carries all three, so the copy is the same machine and the same control lab with every
machine's key. Before the copy's first start, delete them in the copy:

```sh
rm -r <copied data folder>/fleet-machine-id <copied data folder>/fleet-key <copied data folder>/fleet
```

**Delete lab data** removes the `fleet` folder and keeps `fleet-key` and
`fleet-machine-id`, so control labs that use this lab as a machine still can.

If the lab says it "could not safely open its record of machines", another user can
write to the data folder or to its `fleet` folder (a `umask` of 002, usual on Ubuntu, does
this). On the lab's computer, run, with your data folder's path:

```sh
chmod go-w <data folder> && chmod -R go-w <data folder>/fleet
```

That command was checked on 21 December 2026 on a control lab whose data folder and
`fleet/machines` folder had been made group-writable: the list was refused before it and
read after it.

### Updating two labs that work together

Two labs work together only when they speak the same **fleet protocol version**. Version 2
(26 December 2026) added the machine's identity to every request; a lab of version 2
refuses a request of version 1, and one of version 1 refuses version 2, so there is no
mixed state that half works.

Update every lab that takes part, in either order: `git pull`, then restart it (a machine
with `MODELLAB_FLEET_PEER=1` as before). Until both ends of a pair are updated, the
machine's card says **Protocol differs**, names both versions and says which lab to update
(a lab still on version 1 says to update the older lab). Meanwhile the machine acts on no
request from that control lab, and nothing is lost: the key, the machine's pinned identity and the records of sent runs stay
as they are, so nobody removes or adds a machine again. A run already sent keeps training
on the machine; its page here fetches no rows until both labs are updated, then carries on
from where its copy stopped. When both are updated, press **Check** on each machine's card.

## Check it on your own machines

These were not measured for this guide. On each, start the lab as below, add it to a
control lab, send the example run (with device auto, and again with the device set to the
machine's graphics processor if it has one), and record from the comparison: device,
mean and after-warm-up speed, training-step time to reach the loss, peak memory of the lab
and peak GPU memory, the lab version, and the load average from `uptime` before and after
the run.

- **Linux with an NVIDIA graphics card.** In the lab's folder:
  `MODELLAB_NETWORK=1 MODELLAB_ROOTS="$HOME/lab-texts" MODELLAB_FLEET_PEER=1 scripts/start.sh`
  (network mode needs a folder to share; see [Run the lab on another
  computer](../running-on-another-machine.md)), then read the key with the `cat` command
  it prints. Check that the devices on the machine card include `cuda`.
- **A Raspberry Pi.** The same command. Also check the clock: run `date -u` on the Pi and
  on the control lab's computer. A Pi without network time can start minutes off, and the
  machine then refuses every request with the clock difference in seconds.
- **The lab in a container.** [`compose.yaml`](../../compose.yaml) does not set
  `MODELLAB_FLEET_PEER`. Add the line `MODELLAB_FLEET_PEER: "1"` under `environment:` in
  your copy, run `docker compose up -d`, and read the key with `docker compose exec lab cat
  /data/fleet-key`. The container publishes the lab on the Docker host's loopback address
  only, so reach it from another computer through an SSH tunnel to the Docker host. This
  was run on 21 December 2026 with Docker Desktop on the Mac, from a copy of
  `compose.yaml` with that line added and the published port changed: the container's
  log said fleet access was on, `docker compose exec lab cat /data/fleet-key` printed the
  key, and a control lab added the machine, which reported Linux, `cpu` and that it runs
  in a container. No run was measured there.

## See it

[Machines](http://127.0.0.1:8321/machines) lists the machines this lab added, with what
each reported and when. A finished GPT run's page in [Runs](http://127.0.0.1:8321/runs)
has **Run these settings on another machine**; Runs lists each copy under **Sent to other machines**.
The control lab's own records are readable at
[`/api/fleet/machines`](http://127.0.0.1:8321/api/fleet/machines) and [`/api/fleet/runs`](http://127.0.0.1:8321/api/fleet/runs).

## Read the code

- [`server/modellab/fleet/protocol.py`](../../server/modellab/fleet/protocol.py): the text
  each signature covers, the time window and the nonce memory.
- [`server/modellab/fleet/peer_auth.py`](../../server/modellab/fleet/peer_auth.py): how a
  machine checks a request before it reads the body.
- [`server/modellab/fleet/send.py`](../../server/modellab/fleet/send.py): what a send
  shows, what it binds you to and the steps it takes.
- [`server/modellab/fleet/run_limits.py`](../../server/modellab/fleet/run_limits.py): the
  size limits on a run from a control lab and the count of sent runs.
- [`server/modellab/fleet/compare.py`](../../server/modellab/fleet/compare.py): mean
  speed, the median after warm-up and the training-step time to a loss.
- The design, with the threat model this guide summarises, is
  `docs/superpowers/specs/2026-12-20-fleet-of-machines-design.md` in the repository, and
  `docs/superpowers/specs/2026-12-26-fleet-protocol-target-binding-design.md` the change
  of protocol 2.
