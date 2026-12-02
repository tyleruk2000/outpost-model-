# Coding laboratory

Edit a real, one-head character language model and follow the code that runs. The example fits in one Python file. It reads a short string, predicts each next character, measures the error and changes its learned weights once using the gradients. It runs on CPU.

## Open the editor

In Model lab, open **Coding laboratory** to read or edit the example. To run your edits, start the separate local helper on a computer with this checkout, a built web app, the installed server environment and Docker. From the project folder, deliberately prepare the image once:

```sh
scripts/prepare-coding-lab.sh
```

Preparation downloads the locked Linux CPU packages to Docker's local image store. On the tested Apple Silicon machine the package installer reported 162.8 MiB for the compressed PyTorch wheel and 14.6 MiB for NumPy. The final image takes additional disk space. Subsequent runs use the installed image offline.

```sh
scripts/coding-lab.sh
```

Open the exact loopback address printed in the terminal. Enter the separately printed local session key and select **Unlock runner**. Keep that terminal open. A new launcher creates a new address and key. On a home-network device, the shared teaching page offers the editor and source download. Run the launcher on the computer where you will use the debugger.

The helper's editor starts with the same example. To transfer edits, select **Download Python file** in the first editor and **Open Python file** in the second. You can also use your own single-file Python experiment with the installed standard library, CPU PyTorch and NumPy. Keep a downloaded copy of any work you want to retain.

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

**Stop** discards the running container. **Ctrl-C** in the launcher terminal closes the local helper. If Docker is stopped or its image is missing, the editor reports the error. Start Docker or run the preparation command, then choose Run or Debug again. A syntax error appears alongside the editor so you can correct the source and retry.

## The editor during a real pause

The highlighted line is the next Python statement after computing the weight changes. The breakpoint marker remains on the line above it. This run used the edited zero learning rate.

![A real Python debugging session in the coding laboratory](screenshots/coding-lab-1440-light.png)

[Dark desktop](screenshots/coding-lab-1440-dark.png) · [Narrow light](screenshots/coding-lab-390-light.png) · [Narrow dark](screenshots/coding-lab-390-dark.png)
