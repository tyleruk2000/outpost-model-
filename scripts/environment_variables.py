"""Write docs/environment-variables.md from the code.

The lab is configured by `MODELLAB_*` environment variables read in many modules. This
script finds every name the repository's code reads or names (server, examples,
runtime, scripts, the web app's text, the browser tests, the Dockerfile and Compose
files) and writes one table per group, with where each is read. What each variable
does, its default and who should set it are written by hand below, from the code that
reads it; `server/tests/test_environment_variables.py` fails when the code uses a name
this list does not describe, when the list names one the code no longer uses, or when
the reference is not what this script writes.

    python scripts/environment_variables.py          # rewrite the reference
    python scripts/environment_variables.py --check  # exit 1 if it is out of date
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "environment-variables.md"
NAME = re.compile(r"\bMODELLAB_[A-Z0-9_]*[A-Z0-9]\b")
# Where code lives. Documentation is not scanned: it describes, it does not read.
SCANNED = ("server/modellab", "server/tests", "examples", "runtime", "scripts", "web/src", "e2e")
SCANNED_FILES = ("Dockerfile", "compose.yaml", "compose.gpu.yaml")
SUFFIXES = {".py", ".ts", ".tsx", ".mjs", ".js", ".sh", ".json", ".yaml", ".yml", ".toml", ".sb"}
SKIPPED_PARTS = {"node_modules", ".venv", "__pycache__", "dist", "test-results", "playwright-report"}

OPERATOR = "The person who starts the lab"
DEVELOPER = "A developer running the tests"
ACCEPTANCE = "An operator running a recorded acceptance check"

GROUPS = [
    ("Starting the lab", "Read when the lab starts. Most people set none of these: `scripts/start.sh` and the defaults are enough."),
    ("Network mode", "Off unless set. Read once at start-up in `server/modellab/config.py network_settings`; see [Run the lab on another computer](running-on-another-machine.md)."),
    ("Fleet of machines", "`MODELLAB_FLEET_PEER` is off unless set and is read once at start-up in `server/modellab/config.py network_settings`; `MODELLAB_LAB_NAME` each time this lab gives its name to another lab: at each check of a machine, and for a send when its preview is made, the name the send then keeps (`server/modellab/config.py lab_name`). See [A fleet of machines](concepts/a-fleet-of-machines.md)."),
    ("Optional local tools and models", "Each names a program, folder or file on the lab computer that an optional feature uses. Without it the feature says it is not set up."),
    ("Acceptance and recorded evidence", "Used only for the recorded acceptance checks described in the hand-over files; not for everyday use."),
    ("Tests and browser checks", "Read only by the test suites and the Playwright browser tests, never by the running lab."),
]

# name: (group, what it does, default, who should set it)
VARIABLES: dict[str, tuple[str, str, str, str]] = {
    "MODELLAB_DATA": ("Starting the lab",
        "The folder that holds every dataset, tokeniser, run and saved model. A relative path is read from where `scripts/start.sh` runs.",
        "`data/` in the repository; `/data` in the container image", OPERATOR),
    "MODELLAB_THREADS": ("Starting the lab",
        "How many processor threads PyTorch may use for training and inspection. A value that is not a whole number of 1 or more stops start-up with a plain message.",
        "Half the computer's hardware threads", OPERATOR),
    "MODELLAB_MAX_DATASET_BYTES": ("Starting the lab",
        "The most one dataset (and one download into a dataset) may take, in bytes. Making a dataset, importing and downloading refuse anything larger.",
        "20 GB (20,000,000,000 bytes)", OPERATOR),
    "MODELLAB_CONTAINER": ("Starting the lab",
        "Set to `1` by `compose.yaml`. With network mode off it allows the listener on `0.0.0.0` inside the container, because Docker publishes the port on the host's own address only; the lab still accepts only local Host and Origin headers. `GET /api/system` reports it, so screens can say a macOS-only feature is not available in the container.",
        "Unset (a listener on `0.0.0.0` is refused when network mode is off)", "Set by `compose.yaml`; nobody else should set it"),
    "MODELLAB_REMOTE_RUN_FAKE_CLOUDFLARE": ("Starting the lab",
        "`1` makes Train, Run elsewhere send its Cloudflare requests to an in-process stand-in instead of Cloudflare, for the browser tests. With it set, the lab refuses to start unless its data folder is the browser tests' own disposable one (by name, place and identity).",
        "Unset (requests go to Cloudflare, and only when the person presses Deploy, Run on Workers AI or Delete on Workers AI)", "Set by `e2e/playwright.config.ts`; nobody else should set it"),
    "MODELLAB_BACKUP_DIR": ("Starting the lab",
        "Not read by the lab. The backup commands in [Run the lab in Docker](docker.md) write the data archive into this folder.",
        "Your home folder", OPERATOR),
    "MODELLAB_MAPPED_WEIGHTS": ("Starting the lab",
        "`0` turns off reading a saved GPT's weights straight from its step file: Explore, Chat and the lessons that open a model as they do copy the weights into the lab's memory instead, and the model's description says so. Read at each load of a saved GPT on this Mac's CPU, not only at start-up (`server/modellab/kinds/mapped_weights.py eligibility`); any other value leaves the lab to decide by the rules in that file. A way out if a later macOS changes how a mapped file behaves.",
        "Unset (weights are read from the file where the lab's checks allow it)", OPERATOR),
    "MODELLAB_NETWORK": ("Network mode",
        "`1` lets other computers on the network reach the lab; `0` keeps it on this computer. Any other value stops start-up.",
        "`0`", OPERATOR),
    "MODELLAB_BIND": ("Network mode",
        "The address the lab listens on. With network mode off it must be a loopback address (or `0.0.0.0` in the container).",
        "`127.0.0.1`; `0.0.0.0` when network mode is on", OPERATOR),
    "MODELLAB_HOSTS": ("Network mode",
        "The machine names and addresses, separated by commas, that browsers may use to reach the lab in network mode. Requests naming any other host are refused.",
        "This computer's name and every address of its network interfaces", OPERATOR),
    "MODELLAB_ROOTS": ("Network mode",
        "The folders, separated by the system's path separator (`:` on macOS and Linux), whose documents the lab may read in network mode. Required when network mode is on.",
        "None; network mode refuses to start without one", OPERATOR),
    "MODELLAB_REQUIRE_ACCESS_TOKEN": ("Network mode",
        "`1` makes every browser present the access token the lab prints; `0` lets anyone who can reach the lab use it.",
        "`1`", OPERATOR),
    "MODELLAB_FLEET_PEER": ("Fleet of machines",
        "`1` turns on fleet access: other labs (control labs) holding this lab's fleet key may use it as a machine. The first such start makes `fleet-key` and `fleet-machine-id` (owner-only files) in the data folder and prints where the key is and the command to read it, never the key itself. It adds nothing to where the lab may listen: alone it needs a loopback address (or the container's `0.0.0.0`), otherwise network mode. Any value but `0` or `1` stops start-up.",
        "`0` (off; no fleet file is made)", OPERATOR),
    "MODELLAB_LAB_NAME": ("Fleet of machines",
        "The name this lab gives itself to other labs of a fleet: a machine's name in its answer to a control lab, and a control lab's name with each machine it checks and each dataset and run it sends. It crosses the network readable. Control and direction-override characters are removed and it is cut to 80 characters. Read at each check of a machine and at each send's preview, whose name the send keeps; the computer's host name is never sent.",
        "`Model lab`", OPERATOR),
    "MODELLAB_OLLAMA_URL": ("Optional local tools and models",
        "The address of the Ollama server for Knowledge, Agents, Thinking, the Outpost chat comparison and the reference reply of Speed, size and quality. Knowledge reads it when the lab starts; Agents, the chat comparison and the reference reply read it on each request.",
        "`http://127.0.0.1:11434`", OPERATOR),
    "MODELLAB_OLLAMA_LOCAL_ONLY": ("Optional local tools and models",
        "`1` is the operator's statement that Ollama's cloud features are turned off. Without it the lab lists Ollama's models but refuses to generate with them.",
        "Unset (generation through Ollama refused)", OPERATOR),
    "MODELLAB_MINILM_PYTHON": ("Optional local tools and models",
        "The Python that runs the optional MiniLM embedding process (Knowledge search and MiniLM training).",
        "`examples/embeddings/minilm/.venv/bin/python`", OPERATOR),
    "MODELLAB_HUB_MODELS_PYTHON": ("Optional local tools and models",
        "The Python of the optional environment in `examples/hub_models/`, which runs CLIPSeg under `sandbox-exec` for step 3 of Use a model from the Hub. It must be a full path: a relative one is refused (the model process starts in its own folder). The lab reads it on each status and run; restart the lab after changing it. This names a program the lab will start, so set it only to one you trust.",
        "`examples/hub_models/.venv/bin/python`", OPERATOR),
    "MODELLAB_MINILM_ASSETS": ("Optional local tools and models",
        "The folder holding the pinned MiniLM model files.",
        "`minilm-assets/<pinned name>` inside the data folder", OPERATOR),
    "MODELLAB_MINILM_EXPORT_PYTHON": ("Optional local tools and models",
        "The Python that the MiniLM ONNX export runs. The export is set up only when all four `MODELLAB_MINILM_EXPORT_*` paths are absolute and exist, on macOS with `sandbox-exec`. This names a program the lab will start, so set it only to one you trust.",
        "Unset (export not set up)", OPERATOR),
    "MODELLAB_MINILM_EXPORT_NODE": ("Optional local tools and models",
        "The Node.js program the MiniLM ONNX export runs to check the exported model. Names a program the lab will start.",
        "Unset (export not set up)", OPERATOR),
    "MODELLAB_MINILM_EXPORT_WORKER": ("Optional local tools and models",
        "The folder holding the MiniLM export worker's code.",
        "Unset (export not set up)", OPERATOR),
    "MODELLAB_MINILM_EXPORT_PROJECTION": ("Optional local tools and models",
        "The projection file the MiniLM export uses; the lab checks its SHA-256 digest.",
        "Unset (export not set up)", OPERATOR),
    "MODELLAB_DEVELOPMENT_EVAL_CONFIG": ("Optional local tools and models",
        "An absolute path to a JSON file (at most 8,192 bytes) naming the Pythons, Node, models and data that rerun the fixed development comparison on Evaluate encoder. Read only on macOS with `sandbox-exec`; otherwise the rerun is not offered. Names programs the lab will start.",
        "Unset (the saved comparison is shown, not rerun)", OPERATOR),
    "MODELLAB_SPARK_JAVA_HOME": ("Optional local tools and models",
        "The Java 21 home that the optional Spark and Delta Lake steps use. Passed to the Spark process, which receives only this, `PATH`, `HOME` and `TMPDIR`.",
        "Unset (Spark steps say they are not set up)", OPERATOR),
    "MODELLAB_QWEN3_SOURCE": ("Optional local tools and models",
        "A folder holding the Qwen3-0.6B files for chat tuning. Verify copies each file into the lab after checking its fixed SHA-256 digest; the folder itself is never changed.",
        "Unset (chat tuning shows the model as missing)", OPERATOR),
    "MODELLAB_LLAMA_CPP": ("Optional local tools and models",
        "The llama.cpp checkout the chat export converts with. It must be the commit, licence and converter files recorded in `runtime/chat_export/toolchain.json`, or the export screen says it is different and the convert step refuses (`examples/standard_tools/chat_export/toolchain.py tools_folder`).",
        "`tools/llama.cpp` at the top of the repository", OPERATOR),
    "MODELLAB_OLLAMA_BIN": ("Optional local tools and models",
        "The `ollama` program the chat export's Preview import and Import into Ollama run (`server/modellab/tuning/chat_export.py ollama_binary`).",
        "Unset (the first `ollama` on the server's PATH)", OPERATOR),
    "MODELLAB_QWEN_PREPARATION": ("Optional local tools and models",
        "`1` lets the own-chat-examples page prepare rows with the real Qwen tokeniser, which starts sandboxed tokeniser processes. It takes effect only in a practice lab made by `python -m modellab.fine_tuning.qwen_activation create`, with the lab listening on loopback, macOS `sandbox-exec` and the optional standard-tools environment present; otherwise the page lists the reasons. Read once at start-up (`server/modellab/fine_tuning/qwen_activation.py open_service`). Any value other than `0` or `1` stops start-up.",
        "`0` (preparation off)", OPERATOR),
    "MODELLAB_GPT2_SOURCES_FILE": ("Optional local tools and models",
        "An absolute path to a JSON file naming GPT-2 folders already on this computer, for GPT-2 fine-tuning. The file must belong to you and not be writable by others, and be at most 65,536 bytes.",
        "Unset (no GPT-2 sources listed)", OPERATOR),
    "MODELLAB_GPT2_APPROVAL_FILE": ("Optional local tools and models",
        "The installed, digest-bound review approval that GPT-2 fine-tuning needs before its worker may run outside acceptance mode. Without it the run is refused as unavailable.",
        "Unset (GPT-2 fine-tuning runs refused)", OPERATOR),
    "MODELLAB_OUTPOST_CHECKOUT": ("Optional local tools and models",
        "The Outpost checkout that the Outpost chat comparison reads its prompt code from.",
        "The Outpost checkout the recorder runtime names (a sibling folder)", OPERATOR),
    "MODELLAB_CODING_RUNNER": ("Optional local tools and models",
        "`1` starts the coding laboratory's runner with the lab and prints its key. Any other value except `0` stops start-up.",
        "`0`", OPERATOR),
    "MODELLAB_CODING_RUNNER_LAN_ORIGIN": ("Optional local tools and models",
        "The exact address (`http://<private address>:<port>`) through which other computers use the coding runner. Needs network mode and `MODELLAB_CODING_RUNNER_LAN_PEERS`.",
        "Unset (the runner serves this computer only)", OPERATOR),
    "MODELLAB_CODING_RUNNER_LAN_PEERS": ("Optional local tools and models",
        "The private network addresses, separated by commas, allowed to use the coding runner.",
        "Unset", OPERATOR),
    "MODELLAB_CODING_RUNNER_STATE": ("Optional local tools and models",
        "The folder where the coding runner's supervisor keeps its journal.",
        "`~/.modellab-coding-runner`", OPERATOR),
    "MODELLAB_GPT2_ACCEPTANCE": ("Acceptance and recorded evidence",
        "`1` opens the isolated acceptance mode for GPT-2 fine-tuning: the data folder must be empty at first start (a marker is written beside it), network mode must be off and the lab must listen on a loopback address. Any value other than `0` or `1` stops start-up.",
        "`0`", ACCEPTANCE),
    "MODELLAB_GPT2_ACCEPTANCE_WORKSPACE": ("Acceptance and recorded evidence",
        "The disposable acceptance workspace the GPT-2 browser acceptance test reads.", "Unset", ACCEPTANCE),
    "MODELLAB_GPT2_BROWSER_ACCEPTANCE": ("Acceptance and recorded evidence",
        "`1` runs the GPT-2 browser acceptance test against a reviewed disposable instance.", "Unset (skipped)", ACCEPTANCE),
    "MODELLAB_ACCEPTANCE_TEST_INSTALLATION": ("Acceptance and recorded evidence",
        "The installation the GPT-2 product acceptance test checks from an empty app.", "Unset (skipped)", ACCEPTANCE),
    "MODELLAB_ACCEPTANCE_TEST_EVIDENCE": ("Acceptance and recorded evidence",
        "Where the GPT-2 product acceptance test writes its evidence.", "Unset", ACCEPTANCE),
    "MODELLAB_METRICS_EVIDENCE": ("Acceptance and recorded evidence",
        "`1` makes the training-measurements browser test save its readings as evidence.", "Unset", ACCEPTANCE),
}

TEST_ONLY = {
    "MODELLAB_AUTHORED_GPT2": "A local GPT-2 fixture for the supervised tuning tests (skipped without it).",
    "MODELLAB_CLOUDFLARE_EVIDENCE": "The folder of Cloudflare pages saved on 26 December 2026, which the Workers AI rules record was checked against; its test checks each saved copy's SHA-256 and length and that it holds every quotation (skipped without it).",
    "MODELLAB_DEVELOPMENT_TEST_REPORT": "A frozen development-comparison report for its route test (skipped without it).",
    "MODELLAB_MINILM_TEST_ASSETS": "The complete pinned MiniLM base for the real-weight tests.",
    "MODELLAB_MINILM_TEST_XENOVA": "The two pinned tokeniser files for the MiniLM tokeniser comparison.",
    "MODELLAB_MINILM_TEST_JS_TOKENISER": "The locked JavaScript tokeniser package for the same comparison.",
    "MODELLAB_MINILM_TEST_INPUT": "A verified projected training bundle for the MiniLM tests.",
    "MODELLAB_MINILM_TEST_AUTHORED": "The three-question authored bundle for the MiniLM tests.",
    "MODELLAB_MINILM_TEST_SESSION": "`1` runs the pinned MiniLM app acceptance tests.",
    "MODELLAB_MINILM_TEST_EXPORT": "`1` includes the ONNX export in the MiniLM tests.",
    "MODELLAB_WRITE_ACTOR_FIXTURE": "`1` makes the actor process test rewrite `web/src/features/agents/actorFixture.json` from runs against the scripted stand-in for Ollama (about two minutes: it waits for a real timer).",
    "MODELLAB_WRITE_BUILD_FLOW_FIXTURE": "`1` makes the dataset build flow fixture test rewrite `web/src/features/datasets/buildFlowFixture.json` from real background builds (one read at each stage's start, one refused, one cancelled).",
    "MODELLAB_WRITE_EDGE_FIXTURE": "`1` makes the edge fixture test rewrite `web/src/features/edge/edgeFixture.json` from a real bench of two tiny test runs, measured on this machine, and a scripted stand-in for Ollama.",
    "MODELLAB_WRITE_INTERVENTIONS_FIXTURE": "`1` makes the interventions fixture test rewrite `web/src/features/interventions/interventionsFixture.json` from the Swap one activation routes' own replies on a small GPT trained in the test, and the copying fixture test `copyingFixture.json` (a run on the copying text trained for 20 updates) and, with `-m slow`, `copyingTrainedFixture.json` (a Tiny run trained through Train for 2,000 updates).",
    "MODELLAB_WRITE_INTERVENTIONS_EVIDENCE": "`1`, with `-m slow`, makes the interventions evidence test rewrite `web/src/features/interventions/interventionsEvidence.json`, the lab's own runs that Swap one activation's section 9 and the activation patching guide show: both forms of the copying task, seeds 0 to 2, trained through Train with the lesson's suggestion and averaged and mapped through the lab's routes, and a Small run on the built-in sample, all on this machine's processor (about 20 minutes).",
    "MODELLAB_WRITE_DISTIL_FIXTURE": "`1` makes the distillation fixture test rewrite `web/src/features/distil/distilFixture.json` from the distillation routes' own replies, with the lesson's calls sent to a scripted stand-in for Ollama and its students trained for 20 updates on this machine.",
    "MODELLAB_WRITE_DISTIL_RECORDED": "`1` makes the distillation page-record test rewrite `web/src/features/distil/distilRecorded.json`, the counts the lesson's screen leads with, from the recorded result in `server/tests/fixtures/distil/`; nothing is sent to a model.",
    "MODELLAB_WRITE_NARROW_FIXTURE": "`1` makes the narrow-model fixture test rewrite `web/src/features/narrow/narrowFixture.json` from the narrow lesson's routes' own replies, with a run of Tiny trained for 20 updates a seed on this machine and scored on four items written for the test.",
    "MODELLAB_WRITE_NARROW_RECORDED": "`1` makes the narrow-model record test rewrite `web/src/features/narrow/narrowRecorded.json`, the counts the lesson's screen leads with, from the recorded read in `server/tests/fixtures/narrow/`; nothing is trained or read again.",
    "MODELLAB_WRITE_NARROW_REFERENCE": "`1` makes the narrow-model reference test rewrite `web/src/features/narrow/narrowReference.json`, the counts section 10 of the lesson's screen shows, from the recorded run in `server/tests/fixtures/narrow/reference.json`; no model is called.",
    "MODELLAB_WRITE_EVALUATION_FIXTURE": "`1` makes the evaluation fixture test rewrite `web/src/features/evaluation/evaluationFixture.json` from the evaluation routes' own replies, with the runner's calls sent to a scripted stand-in for Ollama.",
    "MODELLAB_WRITE_GATEWAY_FIXTURE": "`1` makes the gateway fixture test rewrite `web/src/features/agents/gatewayFixture.json` from the gateway's own replies to a scripted stand-in for Ollama.",
    "MODELLAB_WRITE_MCP_FLOW_FIXTURE": "`1` makes the MCP flow fixture test rewrite `web/src/features/agents/mcpFlowFixture.json` from two batches of both methods, and the reads of one while each model call was out, against the scripted stand-in for Ollama.",
    "MODELLAB_WRITE_INFERENCE_FIXTURE": "`1` makes the Inside a reply fixture test rewrite `web/src/features/inference/inferenceFixture.json` from one record of each measured section, run in real child processes on two tiny test runs on this machine.",
    "MODELLAB_WRITE_MCP_FIXTURE": "`1` makes the MCP fixture test rewrite `web/src/features/agents/mcpFixture.json` from runs against the scripted stand-in for Ollama.",
    "MODELLAB_WRITE_PASS_RATE_KNOWN_VALUES": "`1` makes the pass-rate known-values test copy `server/modellab/evaluation/known_values.json` over `web/src/components/passRateKnownValues.json`, byte for byte.",
    "MODELLAB_WRITE_SAFETY_FIXTURE": "`1` makes the safety web fixture test rewrite `web/src/features/agents/safetyFixture.json` from the safety lesson's own routes, run against a scripted stand-in for Ollama.",
    "MODELLAB_WRITE_SAFETY_PILOT": "`1` makes the safety recorded-pilot test rewrite `web/src/features/agents/safetyPilot.json` from the committed third pilot's kept cells, reduced by `modellab.agents.safety.recorded`.",
    "MODELLAB_WRITE_PATTERN_FIXTURE": "`1` makes the agent patterns fixture test rewrite `web/src/features/agents/patternFixture.json` from runs of each pattern against the scripted stand-in for Ollama.",
    "MODELLAB_WRITE_SEARCH_FIXTURE": "`1` makes the knowledge search fixture test rewrite `web/src/features/knowledge/searchFixture.json` from the search route's own receipts (a word search and a scratch encoder trained in the test for one step).",
    "MODELLAB_WRITE_TRAINING_FLOW_FIXTURE": "`1` makes the training flow fixture test rewrite `web/src/features/runs/trainingFlowFixture.json` from tiny GPT runs trained through the routes and read back as the run page reads them.",
    "MODELLAB_WRITE_WEIGHT_UPDATE_SCOPE": "`1` makes the weight update scope test rewrite `web/src/features/microscope/metrics/fixtures/weightUpdateScope.json` from the server's constants for measuring on MPS (the group size, the rounding error bound, and the smallest and largest changes it reads).",
    "MODELLAB_WRITE_WORKFLOW_FIXTURE": "`1` makes the workflows fixture test rewrite `web/src/features/agents/workflowFixture.json` from runs of each workflow against the scripted stand-in for Ollama.",
    "MODELLAB_WRITE_SAMPLE_WALK": "`1` makes the sample-walk test rewrite `web/src/content/sampleWalk.json` from what the lab computes, after a deliberate change to the built-in sample, the tokeniser or the Tiny preset.",
    "MODELLAB_TEST_MEASURE_MEMORY": "`1` runs the test that trains a real GPT for a few steps in a fresh process and compares its measured peak memory with the estimate a sent run is checked against.",
    "MODELLAB_TEST_MACHINE_DISK_FREE_BYTES": "Set by the test of the tests (`test_stated_disk_free.py`) in its own child pytest: every free-space reading in that process reports this many bytes free, as on a nearly full disk.",
    "MODELLAB_TEST_BUSY_DIR": "A folder a test's child process waits on, to hold a tokeniser build busy.",
    "MODELLAB_TEST_CODING_CONTAINER": "`1` runs the coding runner's container tests.",
    "MODELLAB_TEST_QWEN_BUNDLE": "A verified local Qwen3-0.6B bundle for the tests that need one.",
    "MODELLAB_TEST_CLIPSEG_DIR": "The lab's downloaded CLIPSeg folder, for the Hub lesson's real-model tests (skipped without it).",
    "MODELLAB_TEST_CLIPSEG_PICTURE": "The Hub lesson's example picture, for the same real-model tests.",
    "MODELLAB_TEST_MISTRAL_DIR": "A folder of the pinned Mistral 7B Instruct v0.2 files, for the Mistral runner's real-model tests (skipped without it; the files are only read).",
    "MODELLAB_TEST_MISTRAL_TRAIN": "`1` also runs the Mistral runner's real training test (needs MODELLAB_TEST_MISTRAL_DIR; it loads the 14.5 GB model on the GPU).",
    "MODELLAB_TEST_REAL_CONFINED_RERUN": "`1` runs the real embeddings rerun with its file writes confined to the job's folder (needs MODELLAB_DEVELOPMENT_EVAL_CONFIG).",
    "MODELLAB_TEST_QWEN_TRAIN": "`1` runs the own-example Qwen tests on the real model: training, and the whole path from authoring to checked GGUF files (needs MODELLAB_TEST_QWEN_BUNDLE; the second also the built llama.cpp checkout).",
    "MODELLAB_TEST_REAL_OLLAMA": "`1` runs the tests against a real local Ollama.",
    "MODELLAB_TEST_REAL_SPARK": "`1` runs the tests against the provisioned Spark runtime.",
    "MODELLAB_TEST_RECORDER_DOCKER": "`1` runs the recorder tests that use Docker.",
    "MODELLAB_TEST_RECORDER_FIXTURE_BASE": "A local alternative to the recorder fixture's Node base image.",
    "MODELLAB_TEST_RECORDER_HELPER_BASE": "A local alternative to the recorder helper's base image.",
    "MODELLAB_TEST_RECORDER_OUTPOST_IMAGE": "A local alternative to the recorder's Outpost image.",
    "MODELLAB_TEST_RECORDER_OUTPOST_SOURCE": "A local alternative to the recorder's Outpost source checkout.",
    "MODELLAB_E2E_DATA": "The disposable data folder a browser test checks before writing to it. The lab reads it only when `MODELLAB_REMOTE_RUN_FAKE_CLOUDFLARE` is set, to refuse that anywhere else.",
    "MODELLAB_E2E_DATA_IDENTITY": "Set by the browser tests themselves: the identity of that disposable folder. The lab reads it only for the same check.",
    "MODELLAB_E2E_RUNNER_PID": "Set by the browser tests themselves: the process that made that folder.",
    "MODELLAB_E2E_PORT": "The port the browser tests' lab uses; a free port is chosen when unset or empty, and an unreadable port, 8321 or 8399 is refused.",
    "MODELLAB_E2E_RETENTION": "`1` runs the checkpoint retention browser test against its managed lab.",
    "MODELLAB_E2E_EMBEDDING_STAGE": "A verified lab-owned stage for the pinned embedding corpus counts.",
    "MODELLAB_E2E_SPARK": "`1` runs the Spark browser test (needs Spark and Java 21).",
    "MODELLAB_E2E_SPARK_UNCONFIGURED": "`1` runs the browser test of Spark without a Java home.",
    "MODELLAB_E2E_WIDER": "`1` checks every page the browser tests reach at 768 px or narrower a second time in the suite's wider text (`e2e/widen-text.ts`); off when unset.",
    "MODELLAB_QWEN_E2E": "`1` runs the chat tuning browser test (needs verified Qwen assets).",
    "MODELLAB_REAL_EXPORT": "A real chat export step folder (with `variants/` and `gguf/`) for the GGUF reader test.",
    "MODELLAB_RAG_PRACTICE_E2E": "`1` runs the Knowledge practice browser test (needs local MiniLM and Qwen).",
    "MODELLAB_CODING_MAIN_E2E": "`1` makes the coding laboratory browser check use a fresh main app.",
    "MODELLAB_CODING_E2E_LAN_IP": "The address the coding laboratory browser check uses; `127.0.0.1` when unset.",
    "MODELLAB_CODING_SCREENSHOTS": "`1` saves the coding laboratory check's screenshots.",
    "MODELLAB_LEARNING_SCREENSHOTS": "Saves the learning-path browser tests' screenshots when set.",
    "MODELLAB_SCREENSHOTS_DIR": "Saves the Follow browser test's screenshots into this folder.",
    "MODELLAB_SPARK_UI_SCREENSHOTS": "`1` saves the Spark browser test's screenshots.",
    "MODELLAB_TINY_PRIORITY_SCREENSHOTS": "Saves the Tiny laboratory browser test's screenshots when set.",
    "MODELLAB_VIEWER_SCREENSHOTS": "Saves the dataset viewer browser test's screenshots when set.",
}


def _files():
    for folder in SCANNED:
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix in SUFFIXES and not SKIPPED_PARTS & set(path.relative_to(ROOT).parts):
                yield path
    for name in SCANNED_FILES:
        if (ROOT / name).is_file():
            yield ROOT / name


def used_names() -> dict[str, list[str]]:
    """Every MODELLAB_* name the code uses, with the files that use it."""
    found: dict[str, set[str]] = {}
    for path in _files():
        if path == Path(__file__).resolve():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name in set(NAME.findall(text)):
            found.setdefault(name, set()).add(str(path.relative_to(ROOT)))
    return {name: sorted(files) for name, files in sorted(found.items())}


def _where(files: list[str]) -> str:
    shown = [f for f in files if not f.startswith(("server/tests/", "e2e/", "web/src/content/"))] or files
    text = ", ".join(f"`{f}`" for f in shown[:4])
    return text + (f" and {len(shown) - 4} more" if len(shown) > 4 else "")


def render() -> str:
    used = used_names()
    lines = [
        "# Environment variables",
        "",
        "Model lab reads its settings from [environment variables](glossary.md#environment-variable): named settings a program receives from the terminal that starts it, whose names start with `MODELLAB_`. "
        "Set one in the terminal before starting the lab, for example `MODELLAB_THREADS=4 scripts/start.sh`. "
        "Some are read once when the lab starts and others each time a feature uses them (the Ollama address, the MiniLM, Qwen and export paths, the lab's name in a fleet), so restart the lab after changing any, so that every part sees the same value.",
        "",
        "The lab also reads `PORT`: the port it listens on, 8321 unless set (`server/modellab/config.py default_port`).",
        "",
        "This page is written by `scripts/environment_variables.py` from the code: it lists every `MODELLAB_` name "
        "the code uses, with where it is read. A test fails when the code uses a name this page does not list. "
        "Run `python scripts/environment_variables.py` after adding one.",
        "",
    ]
    for group, intro in GROUPS:
        lines += [f"## {group}", "", intro, ""]
        if group == "Tests and browser checks":
            lines += ["| Name | What it does | Read in |", "|---|---|---|"]
            for name, effect in sorted(TEST_ONLY.items()):
                lines.append(f"| `{name}` | {effect} | {_where(used.get(name, []))} |")
        else:
            lines += ["| Name | What it does | Default | Who sets it | Read in |", "|---|---|---|---|---|"]
            for name, (member, effect, default, who) in VARIABLES.items():
                if member == group:
                    lines.append(f"| `{name}` | {effect} | {default} | {who} | {_where(used.get(name, []))} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    text = render()
    if "--check" in sys.argv:
        current = REFERENCE.read_text(encoding="utf-8") if REFERENCE.exists() else ""
        if current != text:
            print("docs/environment-variables.md is out of date: run python scripts/environment_variables.py")
            return 1
        return 0
    REFERENCE.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
