# Coding laboratory

Edit a real, one-head character language model and follow the code that runs. The example fits in one Python file. It reads a short string, predicts each next character, measures the error and changes its learned weights once using the gradients. It runs on CPU.

## Open the editor

Open **Coding laboratory** in Model lab to read and edit the example. Execution starts disabled. To run edited Python there, prepare the CPU image once on the lab computer with Docker running, from the Model lab checkout folder:

```sh
scripts/prepare-coding-lab.sh
```

Preparation downloads the locked Linux CPU packages to Docker’s local image store. Subsequent runs use the prepared image offline. From the same folder, start the main app with execution enabled:

```sh
MODELLAB_CODING_RUNNER=1 scripts/start.sh
```

Open the main app at its printed `127.0.0.1` address. Enter the **Coding runner key** printed in the terminal and choose **Unlock runner**. Edit, run, debug and stop in the same tab. **Download Python file** saves your edits. **Open Python file** loads a saved single-file experiment. The editor retains its current source if Docker is unavailable.

### Home-network access

Enable execution separately for one exact app origin and the private IP addresses of the devices you trust to run Python. Replace `192.168.1.50` with the lab computer's own private address (on a Mac, System Settings → Network); this example admits only that computer. Add another device’s actual private IP to the comma-separated peer list to grant it execution access.

```sh
MODELLAB_NETWORK=1 MODELLAB_BIND=0.0.0.0 MODELLAB_HOSTS=192.168.1.50 \
MODELLAB_CODING_RUNNER=1 \
MODELLAB_CODING_RUNNER_LAN_ORIGIN=http://192.168.1.50:8321 \
MODELLAB_CODING_RUNNER_LAN_PEERS=192.168.1.50 scripts/start.sh
```

Keep your usual network-mode shared roots and view-token settings. The independent runner key is required even with view authentication disabled. Plain HTTP exposes the key and source to anyone able to observe or change network traffic. Use the loopback address on a shared or untrusted network. The page holds its key in memory. A new launch prints a new key.

For the standalone editor use `scripts/coding-lab.sh`, open its printed loopback address and enter its printed key. The standalone and main runner share the same ownership journal. Run one launcher at a time.

## Follow a gradient into a changed weight

1. Read `inputs = ids[:-1]` and `targets = ids[1:]`. Each character's target is the following character in the example.
2. Find `logits = predict(inputs)`. Select its line number in the margin, or enter its number under **Breakpoint line** and choose **Toggle breakpoint**.
3. Choose **Debug Python**. The first pause is at the beginning of the file. **Continue** runs to your breakpoint. **Step into** enters your `predict` function. **Step over** executes one Python statement and stops at the next one. The highlighted statement is about to run.
4. Step through the multiplication of queries and keys. When the attention weights exist, their shape and first 16 cells are available under **Local variables**. The mask removes future characters before the softmax distributes the attention across eligible positions. Array previews follow row order, starting at zero.
5. Finish the run. Set a breakpoint on `after = embedding.detach().clone()`. Debug again and continue. The gradient has already been computed and the update applied. Inspect `gradient` and `before`. Step over the clone to inspect `after`, then step again for their difference `change`.
6. Continue and read the largest embedding change. Edit `rate = 0.2` to `rate = 0.0`, set the breakpoint again and rerun. The same seed recreates the starting weights. A zero rate leaves each weight unchanged even though the gradient can be non-zero.

**Run Python** goes directly to completion. Python line stepping follows functions in the experiment file. PyTorch supplies the compiled tensor operations and automatic differentiation. After `loss.backward()` finishes, `embedding.grad` contains its actual derivative.

## Make a larger experiment

Change `width = 4` to `width = 8`. Inspect the embedding and query matrices on a new run. The first still has one row per character, and now contains eight numbers per row. Try changing `text` using the characters in `alphabet`. To introduce another character, include it in the alphabet first. Keep at least two characters in the training text for a next-character target.

## Where it runs

Each run gets a fresh non-root Docker container with one CPU, 1 GiB of memory, a 32 MiB temporary working directory and a three-minute limit that includes pauses. The image is read-only. No host folders, checkpoints, credentials, Docker socket or external network are passed to the experiment. Source and debugger controls travel over the container's standard streams. The helper accepts up to 32 KiB of source and 32 breakpoints. Each variable preview has at most 16 tensor cells. Text previews and individual console writes show up to 512 UTF-8 bytes. Wide integer tensor cells appear as decimal strings so the browser preserves every digit. The session stops at 128 KiB of protocol output.

The independent host supervisor records the exact local engine, random container name and ownership labels before asking Docker to create it. It watches the helper and closes a session at its deadline or when the helper dies. The private journal defaults to `~/.modellab-coding-runner`. An operator can select an existing owner-only directory or a new directory with `MODELLAB_CODING_RUNNER_STATE`. Reuse the same location across restarts.

**Cleanup pending** means the supervisor cannot yet confirm removal. Restore the original local Docker engine and restart the enabled runner so the supervisor can check the recorded container. An uncertain create with no matching object remains pending. Preserve the journal for diagnosis. Starting a runner in a new state directory would bypass that recovery record.

**Stop** asks the supervisor to remove the running container and confirm its absence. **Ctrl-C** in the launcher terminal closes the local helper. If Docker is stopped or its image is missing, the editor reports the error. Start Docker or run the preparation command, then choose Run or Debug again. A syntax error appears alongside the editor so you can correct the source and retry.

## The editor during a real pause

The highlighted line is the next Python statement after computing the weight changes. The breakpoint marker remains on the line above it. This run used the edited zero learning rate.

![A real Python debugging session in the coding laboratory](screenshots/coding-lab-1440-light.png)

[Dark desktop](screenshots/coding-lab-1440-dark.png) · [Narrow light](screenshots/coding-lab-390-light.png) · [Narrow dark](screenshots/coding-lab-390-dark.png)
