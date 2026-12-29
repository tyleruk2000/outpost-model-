# Run Model lab in Docker

Docker is optional. Running the lab directly with [`scripts/start.sh`](../scripts/start.sh)
is the recommended way, especially on a Mac. Docker on a Mac cannot use the Apple
GPU. The container trains on the CPU. Running directly lets the lab use the Apple
GPU, and training speed depends on the model and settings.

```mermaid
flowchart TD
  accTitle: Where the lab and its files live in Docker
  A[Browser on the host] --> B[Host port 8321]
  B --> C[Lab server in the container]
  C --> D[Named data volume at /data]
  E[Optional document folder on the host] --> F[Read-only folder at /texts]
  F --> C
```

The host is the computer running Docker. Its browser reaches the server
inside the container through the published port. The named volume keeps the
lab’s data when the container is replaced. A mounted source folder gives
the server a path to the host’s documents.

## Build and start

Use Docker Desktop on a Mac or Docker Engine with the Compose plugin on Linux. On
native Linux, use Engine 28.0.0 or later for local-only publishing. On earlier
versions, hosts on the same local network segment can reach ports published to
localhost. [Docker's port-publishing guide](https://docs.docker.com/engine/network/port-publishing/)

Run the following commands from the repository.

```sh
LAB_COMMIT=$(git rev-parse HEAD) docker compose build
docker compose up -d
docker compose ps
```

`LAB_COMMIT` writes the commit the image was built from into the image, so the lab
reports it with its version (as a checkout and a copy made with `git archive` do). A
fleet comparison uses it to tell whether two labs run the same code. Without it the
image reports the package version alone.

When the service is healthy, open <http://127.0.0.1:8321>. The default configuration
publishes the port on the Docker host's loopback address. The lab checks the Host
and Origin of requests and network mode is off. Use `docker compose logs lab` to
read start-up errors and `docker compose down` to stop the service.

The CPU image measured 1.04 GB (1,040,078,234 bytes) on Apple Silicon with Docker
Desktop 4.19.0, using a Linux arm64 container. The volume and build cache use
additional disk space.

## Keep and back up your data

The `lab-data` named volume holds the lab's data at `/data` inside the container.
Stopping, rebuilding or replacing the container keeps this volume. The
`--volumes` option on `docker compose down` removes the volume and its files.

Run the following block from the repository. It stops the service and saves a
new private archive in your home folder. To use another private folder, set
`MODELLAB_BACKUP_DIR` to its path. The block prints the archive path after
checking the contents, then restarts the service. If writing or checking the
archive fails, it removes the partial file and leaves the service stopped.

```sh
(
  set -eu
  umask 077
  backup=$(mktemp "${MODELLAB_BACKUP_DIR:-$HOME}/modellab-data.XXXXXXXX")
  trap 'rm -f "$backup"' EXIT
  docker compose stop

  if ! docker compose run --rm --no-deps -T --entrypoint tar lab -C /data -czf - . > "$backup" ||
     ! tar -tzf "$backup" >/dev/null; then
    printf 'Backup failed. The lab is still stopped.\n' >&2
    exit 1
  fi

  trap - EXIT
  printf 'Backup saved at %s\n' "$backup"
  docker compose up -d
)
```

Keep the archive private when it includes the network access token. Back up
folders mounted separately using their paths on the host.

## Delete lab data

**Settings, Delete lab data** answers only the computer the lab runs on, because the
deletion includes the Agents lab gateway's records and the gateway answers that computer
only ([Clear the lab and start again](data-reset.md)). The lab tells that computer apart by
the address a connection comes from: its own loopback address. Inside a container, that is
a program in the same container. A browser on the Docker host reaches the lab through the
published port, and the lab probably sees it arrive from the Docker gateway address, as it
sees the network's computers. Then **Preview deletion** is refused with the code
`reset_this_computer_only`, nothing is deleted, and the refusal names the command below.
The rest of Settings works as before.

To delete lab data, run this on the Docker host from the repository (the folder with
`compose.yaml`) while the service is running:

```sh
docker compose exec lab python -m modellab.delete_lab_data
```

`docker compose exec lab` runs a program inside the running `lab` service's container, here
the lab's own Python with the small program `server/modellab/delete_lab_data.py`. It talks
to the lab at 127.0.0.1 inside the container, at the port the lab serves on, so the lab
counts it as this computer, and it needs no access token, in network mode too. It connects
to no other address. It does three things, in this order:

1. It asks the lab for a deletion preview and prints the data folder (`/data`) and every
   entry that will be removed. When the preview lists nothing, it says so and stops without
   asking.
2. It asks you to type `DELETE MODEL LAB DATA`, naming the data folder again. Only that
   phrase, in capitals, deletes; spaces before or after it are ignored. Anything else, Enter
   alone, Ctrl-C or no input at all keeps your data: it prints "Nothing was deleted" and
   stops. Input piped in (`docker compose exec -T`, `yes |`) is read as if typed, so only
   the exact phrase piped in deletes, and nothing else does.
3. It sends the deletion with the preview's token. You do not copy or type the token; the
   program passes it on. A token is good for one deletion within five minutes. A preview
   made elsewhere in the meantime (in a browser, say) replaces it, and the lab then refuses
   with "The deletion preview is no longer current": run the command again.

When the lab refuses, for example while work is still running ("The lab is still doing
work.") or when the data changed after the preview, the program prints the lab's own
message, hint and code. A refusal before the deletion starts deletes nothing; if a deletion
stops part way, the lab's words say so, as they do in Settings. It ends with status 0 when it deleted the data or found
none to delete, 1 when the phrase was not typed, and 2 when the lab refused or did not
answer. Pages of the lab that are open do not reload by themselves: reload them.

The program is part of the lab's code in the image, so an image built before it was added
does not have it; build the image again. It was tested against a lab the test suite starts
on loopback outside a container (`server/tests/test_delete_lab_data.py`). It was not run in
a container, and what address the lab sees a browser on the Docker host arrive from was not
checked on Docker Desktop or Docker Engine; this still needs trying.

Run without Docker, from a copy of the repository (`cd server && uv run python -m
modellab.delete_lab_data`), the program asks the lab on this computer at `PORT` (8321
when unset) in the same way: that is the deletion **Settings** already offers this
computer, and the preview and the question name the data folder it would delete.

### Or remove the data volume

`docker compose down --volumes` stops the service and removes the `lab-data` volume, with
every file in it. That is more than **Delete lab data** removes: it also removes what the
reset keeps in the data folder, such as the network access token (`access-token`), the
fleet key (`fleet-key`) and any file the lab does not recognise. A folder mounted separately, such as
`/texts`, and the image are kept. `docker compose up -d` then starts the lab with a new,
empty volume. Back the volume up first if you may want any of it.

## What does not run in the container

The container is Linux. Four optional features start their worker under macOS's
`sandbox-exec`, which keeps the worker offline, so they cannot run in it:

- **Fine-tune a chat model** and **Fine-tune a local GPT-2 model**: their workers
  are also pinned to the Mac their numbers were measured on (Apple M2 Max, macOS
  15.6.1). The chat lesson's model download is turned off, so 1.5 GB is not
  fetched for nothing.
- **Check the exported encoder in the worker** (the MiniLM ONNX export).
- **Rerun the frozen comparison** on Evaluate encoder. The saved comparison still
  opens.

Each of these screens says "Not available on this computer" and why. The image
leaves out their files (`runtime/chat_tuning*`, `runtime/embeddings` and
`examples/standard_tools`), because shipping them would not make the features run.
Training a GPT and the lessons run on the CPU in the container. Other optional tools (MiniLM, Spark, Ollama) need their own set-up there, as on any computer.

## Mount a folder of text

Uncomment the bind mount example in [`compose.yaml`](../compose.yaml) and set
`source` to an existing folder on the host. The example uses a neighbouring
`outpost/docs` folder. The container reads it at `/texts` and the mount is
read-only. Run `docker compose up -d` to apply the change. In **Datasets**, add
a folder source using the container path `/texts`.

## Connect from another computer

You can use the [SSH tunnel](running-on-another-machine.md#use-an-ssh-tunnel) with
the default published port. To use the lab's network mode on a trusted home
network, mount a readable folder at `/texts` and edit [`compose.yaml`](../compose.yaml).

1. Enable the commented `MODELLAB_NETWORK`, `MODELLAB_HOSTS` and `MODELLAB_ROOTS`
   settings. In `MODELLAB_HOSTS`, put the Docker host's actual network name or
   address, without the port. `MODELLAB_ROOTS: "/texts"` limits shared folder
   access to that mount.
2. Replace the loopback port mapping with `"8321:8321"` and run
   `docker compose up -d`. This publishes the port on all of the Docker host's
   interfaces. Keep it off the public internet.
3. Open the Docker host's network address on port 8321. Copy the token from
   `docker compose logs lab` after the first network-mode start. The lab saves it
   at `/data/access-token` for later starts.

On Docker Desktop, the lab inside the container sees every computer on the
network arriving from the same Docker gateway address. The lab limits wrong
tokens per address, so one computer's wrong tries count against all of them.
After 8 wrong tries in 30 seconds, further wrong tries from that address wait
longer before they are refused. The right token, and a browser that is already
signed in, are always accepted. Only loopback connections inside the container
skip the token.

The Agents lab's **A gateway** tab answers only connections from a loopback
address as the lab sees them. Inside a container that is a program in the same
container. A browser on the Docker host reaches the lab through Docker's port
mapping; if the lab sees it arrive from the Docker gateway address, as it sees
the network's computers, that tab is refused with the code
`gateway_this_computer_only` while the rest of the lab works, and the tab's
refusal says so. **Settings, Delete lab data** deletes the gateway's records, so it is
refused in the same way (code `reset_this_computer_only`); [Delete lab data](#delete-lab-data)
gives the command that deletes it from inside the container. This was not tried
in a container ([an AI gateway](concepts/an-ai-gateway.md#who-can-reach-the-front-door)).

The [network guide](running-on-another-machine.md#what-crosses-the-network)
explains what travels over the connection and where to use a tunnel.

## Use an NVIDIA GPU on Linux

Use a Linux host with an NVIDIA GPU, a driver compatible with CUDA 13.2 and the
NVIDIA Container Toolkit configured for Docker. The override requests one GPU
and builds with the CUDA 13.2 edition of PyTorch. [NVIDIA Container Toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
· [NVIDIA CUDA 13.2 driver requirements](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/)

```sh
LAB_COMMIT=$(git rev-parse HEAD) docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
```

The regular build and start commands switch back to the CPU image. Both builds
use the same data volume for the same Compose project.

The CUDA packages resolve for Linux arm64 and x86-64. The GPU image and training
still need verification on an NVIDIA host.
