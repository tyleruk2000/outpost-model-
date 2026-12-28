# Environment variables

Model lab reads its settings from [environment variables](glossary.md#environment-variable): named settings a program receives from the terminal that starts it, whose names start with `MODELLAB_`. Set one in the terminal before starting the lab, for example `MODELLAB_THREADS=4 scripts/start.sh`. Some are read once when the lab starts and others each time a feature uses them (the Ollama address, the MiniLM, Qwen and export paths, the lab's name in a fleet), so restart the lab after changing any, so that every part sees the same value.

The lab also reads `PORT`: the port it listens on, 8321 unless set (`server/modellab/config.py default_port`).

This page is written by `scripts/environment_variables.py` from the code: it lists every `MODELLAB_` name the code uses, with where it is read. A test fails when the code uses a name this page does not list. Run `python scripts/environment_variables.py` after adding one.

## Starting the lab

Read when the lab starts. Most people set none of these: `scripts/start.sh` and the defaults are enough.

| Name | What it does | Default | Who sets it | Read in |
|---|---|---|---|---|
| `MODELLAB_DATA` | The folder that holds every dataset, tokeniser, run and saved model. A relative path is read from where `scripts/start.sh` runs. | `data/` in the repository; `/data` in the container image | The person who starts the lab | `Dockerfile`, `examples/standard_tools/gpt2_product/acceptance.py`, `scripts/measure_layer_gradients.py`, `scripts/retention-tryout.sh` and 8 more |
| `MODELLAB_THREADS` | How many processor threads PyTorch may use for training and inspection. A value that is not a whole number of 1 or more stops start-up with a plain message. | Half the computer's hardware threads | The person who starts the lab | `examples/standard_tools/gpt2_product/acceptance.py`, `scripts/calibrate_experiments.py`, `scripts/recorder_acceptance/private_lab.py`, `server/modellab/__main__.py` and 5 more |
| `MODELLAB_MAX_DATASET_BYTES` | The most one dataset (and one download into a dataset) may take, in bytes. Making a dataset, importing and downloading refuse anything larger. | 20 GB (20,000,000,000 bytes) | The person who starts the lab | `server/modellab/datasets/build_process.py`, `server/modellab/datasets/builds.py`, `server/modellab/datasets/export_read.py`, `server/modellab/datasets/sources.py` and 3 more |
| `MODELLAB_CONTAINER` | Set to `1` by `compose.yaml`. With network mode off it allows the listener on `0.0.0.0` inside the container, because Docker publishes the port on the host's own address only; the lab still accepts only local Host and Origin headers. `GET /api/system` reports it, so screens can say a macOS-only feature is not available in the container. | Unset (a listener on `0.0.0.0` is refused when network mode is off) | Set by `compose.yaml`; nobody else should set it | `compose.yaml`, `server/modellab/__main__.py`, `server/modellab/app.py`, `server/modellab/config.py` and 6 more |
| `MODELLAB_REMOTE_RUN_FAKE_CLOUDFLARE` | `1` makes Train, Run elsewhere send its Cloudflare requests to an in-process stand-in instead of Cloudflare, for the browser tests. With it set, the lab refuses to start unless its data folder is the browser tests' own disposable one (by name, place and identity). | Unset (requests go to Cloudflare, and only when the person presses Deploy, Run on Workers AI or Delete on Workers AI) | Set by `e2e/playwright.config.ts`; nobody else should set it | `server/modellab/remote_run/fake_cloudflare.py` |
| `MODELLAB_BACKUP_DIR` | Not read by the lab. The backup commands in [Run the lab in Docker](docker.md) write the data archive into this folder. | Your home folder | The person who starts the lab | `server/tests/test_container_config.py` |

## Network mode

Off unless set. Read once at start-up in `server/modellab/config.py network_settings`; see [Run the lab on another computer](running-on-another-machine.md).

| Name | What it does | Default | Who sets it | Read in |
|---|---|---|---|---|
| `MODELLAB_NETWORK` | `1` lets other computers on the network reach the lab; `0` keeps it on this computer. Any other value stops start-up. | `0` | The person who starts the lab | `compose.yaml`, `examples/standard_tools/gpt2_product/acceptance.py`, `scripts/retention-tryout.sh`, `scripts/start.sh` and 4 more |
| `MODELLAB_BIND` | The address the lab listens on. With network mode off it must be a loopback address (or `0.0.0.0` in the container). | `127.0.0.1`; `0.0.0.0` when network mode is on | The person who starts the lab | `compose.yaml`, `examples/standard_tools/gpt2_product/acceptance.py`, `scripts/retention-tryout.sh`, `scripts/start.sh` and 2 more |
| `MODELLAB_HOSTS` | The machine names and addresses, separated by commas, that browsers may use to reach the lab in network mode. Requests naming any other host are refused. | This computer's name and every address of its network interfaces | The person who starts the lab | `compose.yaml`, `scripts/start.sh`, `server/modellab/config.py`, `server/modellab/fleet/client.py` and 2 more |
| `MODELLAB_ROOTS` | The folders, separated by the system's path separator (`:` on macOS and Linux), whose documents the lab may read in network mode. Required when network mode is on. | None; network mode refuses to start without one | The person who starts the lab | `compose.yaml`, `scripts/start.sh`, `server/modellab/config.py`, `web/src/features/fleet/Machines.test.tsx` and 1 more |
| `MODELLAB_REQUIRE_ACCESS_TOKEN` | `1` makes every browser present the access token the lab prints; `0` lets anyone who can reach the lab use it. | `1` | The person who starts the lab | `server/modellab/config.py` |

## Fleet of machines

`MODELLAB_FLEET_PEER` is off unless set and is read once at start-up in `server/modellab/config.py network_settings`; `MODELLAB_LAB_NAME` each time this lab gives its name to another lab: at each check of a machine, and for a send when its preview is made, the name the send then keeps (`server/modellab/config.py lab_name`). See [A fleet of machines](concepts/a-fleet-of-machines.md).

| Name | What it does | Default | Who sets it | Read in |
|---|---|---|---|---|
| `MODELLAB_FLEET_PEER` | `1` turns on fleet access: other labs (control labs) holding this lab's fleet key may use it as a machine. The first such start makes `fleet-key` and `fleet-machine-id` (owner-only files) in the data folder and prints where the key is and the command to read it, never the key itself. It adds nothing to where the lab may listen: alone it needs a loopback address (or the container's `0.0.0.0`), otherwise network mode. Any value but `0` or `1` stops start-up. | `0` (off; no fleet file is made) | The person who starts the lab | `server/modellab/app.py`, `server/modellab/config.py`, `server/modellab/fleet/identity.py`, `server/modellab/fleet/peer_auth.py` and 5 more |
| `MODELLAB_LAB_NAME` | The name this lab gives itself to other labs of a fleet: a machine's name in its answer to a control lab, and a control lab's name with each machine it checks and each dataset and run it sends. It crosses the network readable. Control and direction-override characters are removed and it is cut to 80 characters. Read at each check of a machine and at each send's preview, whose name the send keeps; the computer's host name is never sent. | `Model lab` | The person who starts the lab | `server/modellab/config.py` |

## Optional local tools and models

Each names a program, folder or file on the lab computer that an optional feature uses. Without it the feature says it is not set up.

| Name | What it does | Default | Who sets it | Read in |
|---|---|---|---|---|
| `MODELLAB_OLLAMA_URL` | The address of the Ollama server for Knowledge, Agents, Thinking, the Outpost chat comparison and the reference reply of Speed, size and quality. Knowledge reads it when the lab starts; Agents, the chat comparison and the reference reply read it on each request. | `http://127.0.0.1:11434` | The person who starts the lab | `server/modellab/agents/actor_host.py`, `server/modellab/knowledge/ollama.py`, `server/modellab/knowledge/ollama_transport.py`, `server/modellab/tuning/chat_export.py` and 2 more |
| `MODELLAB_OLLAMA_LOCAL_ONLY` | `1` is the operator's statement that Ollama's cloud features are turned off. Without it the lab lists Ollama's models but refuses to generate with them. | Unset (generation through Ollama refused) | The person who starts the lab | `server/modellab/agents/actor_host.py`, `server/modellab/agents/ollama_tools.py`, `server/modellab/distil/teacher.py`, `server/modellab/edge/ollama_reference.py` and 5 more |
| `MODELLAB_MINILM_PYTHON` | The Python that runs the optional MiniLM embedding process (Knowledge search and MiniLM training). | `examples/embeddings/minilm/.venv/bin/python` | The person who starts the lab | `server/modellab/embeddings/optional.py`, `server/modellab/knowledge/minilm_process.py` |
| `MODELLAB_HUB_MODELS_PYTHON` | The Python of the optional environment in `examples/hub_models/`, which runs CLIPSeg under `sandbox-exec` for step 3 of Use a model from the Hub. It must be a full path: a relative one is refused (the model process starts in its own folder). The lab reads it on each status and run; restart the lab after changing it. This names a program the lab will start, so set it only to one you trust. | `examples/hub_models/.venv/bin/python` | The person who starts the lab | `server/modellab/hub_lesson/catalogue.py`, `web/src/api/types/hubLesson.ts`, `web/src/features/hubLesson/RunStep.test.tsx`, `web/src/features/hubLesson/RunStep.tsx` |
| `MODELLAB_MINILM_ASSETS` | The folder holding the pinned MiniLM model files. | `minilm-assets/<pinned name>` inside the data folder | The person who starts the lab | `server/modellab/embeddings/optional.py`, `server/modellab/knowledge/minilm_process.py` |
| `MODELLAB_MINILM_EXPORT_PYTHON` | The Python that the MiniLM ONNX export runs. The export is set up only when all four `MODELLAB_MINILM_EXPORT_*` paths are absolute and exist, on macOS with `sandbox-exec`. This names a program the lab will start, so set it only to one you trust. | Unset (export not set up) | The person who starts the lab | `server/modellab/embeddings/export_routes.py` |
| `MODELLAB_MINILM_EXPORT_NODE` | The Node.js program the MiniLM ONNX export runs to check the exported model. Names a program the lab will start. | Unset (export not set up) | The person who starts the lab | `server/modellab/embeddings/export_routes.py` |
| `MODELLAB_MINILM_EXPORT_WORKER` | The folder holding the MiniLM export worker's code. | Unset (export not set up) | The person who starts the lab | `server/modellab/embeddings/export_routes.py` |
| `MODELLAB_MINILM_EXPORT_PROJECTION` | The projection file the MiniLM export uses; the lab checks its SHA-256 digest. | Unset (export not set up) | The person who starts the lab | `server/modellab/embeddings/export_routes.py` |
| `MODELLAB_DEVELOPMENT_EVAL_CONFIG` | An absolute path to a JSON file (at most 8,192 bytes) naming the Pythons, Node, models and data that rerun the fixed development comparison on Evaluate encoder. Read only on macOS with `sandbox-exec`; otherwise the rerun is not offered. Names programs the lab will start. | Unset (the saved comparison is shown, not rerun) | The person who starts the lab | `server/modellab/embeddings/development_routes.py` |
| `MODELLAB_SPARK_JAVA_HOME` | The Java 21 home that the optional Spark and Delta Lake steps use. Passed to the Spark process, which receives only this, `PATH`, `HOME` and `TMPDIR`. | Unset (Spark steps say they are not set up) | The person who starts the lab | `examples/data_tools/delta/lesson.py`, `examples/data_tools/spark/process.py`, `examples/data_tools/spark/tests/test_process.py`, `server/modellab/datasets/spark.py` and 1 more |
| `MODELLAB_QWEN3_SOURCE` | A folder holding the Qwen3-0.6B files for chat tuning. Verify copies each file into the lab after checking its fixed SHA-256 digest; the folder itself is never changed. | Unset (chat tuning shows the model as missing) | The person who starts the lab | `server/modellab/fine_tuning/qwen_activation.py`, `server/modellab/tuning/chat_assets.py`, `web/src/features/learnLookup/QwenArms.tsx` |
| `MODELLAB_LLAMA_CPP` | The llama.cpp checkout the chat export converts with. It must be the commit, licence and converter files recorded in `runtime/chat_export/toolchain.json`, or the export screen says it is different and the convert step refuses (`examples/standard_tools/chat_export/toolchain.py tools_folder`). | `tools/llama.cpp` at the top of the repository | The person who starts the lab | `examples/standard_tools/chat_export/toolchain.py` |
| `MODELLAB_OLLAMA_BIN` | The `ollama` program the chat export's Preview import and Import into Ollama run (`server/modellab/tuning/chat_export.py ollama_binary`). | Unset (the first `ollama` on the server's PATH) | The person who starts the lab | `server/modellab/tuning/chat_export.py` |
| `MODELLAB_QWEN_PREPARATION` | `1` lets the own-chat-examples page prepare rows with the real Qwen tokeniser, which starts sandboxed tokeniser processes. It takes effect only in a practice lab made by `python -m modellab.fine_tuning.qwen_activation create`, with the lab listening on loopback, macOS `sandbox-exec` and the optional standard-tools environment present; otherwise the page lists the reasons. Read once at start-up (`server/modellab/fine_tuning/qwen_activation.py open_service`). Any value other than `0` or `1` stops start-up. | `0` (preparation off) | The person who starts the lab | `server/modellab/fine_tuning/qwen_activation.py` |
| `MODELLAB_GPT2_SOURCES_FILE` | An absolute path to a JSON file naming GPT-2 folders already on this computer, for GPT-2 fine-tuning. The file must belong to you and not be writable by others, and be at most 65,536 bytes. | Unset (no GPT-2 sources listed) | The person who starts the lab | `examples/standard_tools/gpt2_product/acceptance.py`, `server/modellab/fine_tuning/gpt2_assets.py`, `web/src/features/fineTuning/Gpt2FineTuning.test.tsx`, `web/src/features/fineTuning/Gpt2FineTuning.tsx` |
| `MODELLAB_GPT2_APPROVAL_FILE` | The installed, digest-bound review approval that GPT-2 fine-tuning needs before its worker may run outside acceptance mode. Without it the run is refused as unavailable. | Unset (GPT-2 fine-tuning runs refused) | The person who starts the lab | `server/modellab/fine_tuning/gpt2_services.py` |
| `MODELLAB_OUTPOST_CHECKOUT` | The Outpost checkout that the Outpost chat comparison reads its prompt code from. | The Outpost checkout the recorder runtime names (a sibling folder) | The person who starts the lab | `server/modellab/outpost_chat/replay.py` |
| `MODELLAB_CODING_RUNNER` | `1` starts the coding laboratory's runner with the lab and prints its key. Any other value except `0` stops start-up. | `0` | The person who starts the lab | `scripts/record_coding_example.py`, `server/modellab/coding_laboratory/launcher.py`, `web/src/features/coding-laboratory/CodingLaboratory.tsx` |
| `MODELLAB_CODING_RUNNER_LAN_ORIGIN` | The exact address (`http://<private address>:<port>`) through which other computers use the coding runner. Needs network mode and `MODELLAB_CODING_RUNNER_LAN_PEERS`. | Unset (the runner serves this computer only) | The person who starts the lab | `server/modellab/coding_laboratory/launcher.py` |
| `MODELLAB_CODING_RUNNER_LAN_PEERS` | The private network addresses, separated by commas, allowed to use the coding runner. | Unset | The person who starts the lab | `server/modellab/coding_laboratory/launcher.py` |
| `MODELLAB_CODING_RUNNER_STATE` | The folder where the coding runner's supervisor keeps its journal. | `~/.modellab-coding-runner` | The person who starts the lab | `server/modellab/coding_laboratory/launcher.py` |

## Acceptance and recorded evidence

Used only for the recorded acceptance checks described in the hand-over files; not for everyday use.

| Name | What it does | Default | Who sets it | Read in |
|---|---|---|---|---|
| `MODELLAB_GPT2_ACCEPTANCE` | `1` opens the isolated acceptance mode for GPT-2 fine-tuning: the data folder must be empty at first start (a marker is written beside it), network mode must be off and the lab must listen on a loopback address. Any value other than `0` or `1` stops start-up. | `0` | An operator running a recorded acceptance check | `examples/standard_tools/gpt2_product/acceptance.py`, `server/modellab/app.py` |
| `MODELLAB_GPT2_ACCEPTANCE_WORKSPACE` | The disposable acceptance workspace the GPT-2 browser acceptance test reads. | Unset | An operator running a recorded acceptance check | `e2e/gpt2-acceptance.spec.ts` |
| `MODELLAB_GPT2_BROWSER_ACCEPTANCE` | `1` runs the GPT-2 browser acceptance test against a reviewed disposable instance. | Unset (skipped) | An operator running a recorded acceptance check | `e2e/gpt2-acceptance.spec.ts` |
| `MODELLAB_ACCEPTANCE_TEST_INSTALLATION` | The installation the GPT-2 product acceptance test checks from an empty app. | Unset (skipped) | An operator running a recorded acceptance check | `examples/standard_tools/tests/test_gpt2_product_acceptance.py` |
| `MODELLAB_ACCEPTANCE_TEST_EVIDENCE` | Where the GPT-2 product acceptance test writes its evidence. | Unset | An operator running a recorded acceptance check | `examples/standard_tools/tests/test_gpt2_product_acceptance.py` |
| `MODELLAB_METRICS_EVIDENCE` | `1` makes the training-measurements browser test save its readings as evidence. | Unset | An operator running a recorded acceptance check | `e2e/model-training-measurements.spec.ts` |

## Tests and browser checks

Read only by the test suites and the Playwright browser tests, never by the running lab.

| Name | What it does | Read in |
|---|---|---|
| `MODELLAB_AUTHORED_GPT2` | A local GPT-2 fixture for the supervised tuning tests (skipped without it). | `examples/standard_tools/tests/test_gpt2_product_admission.py`, `examples/standard_tools/tests/test_gpt2_tuning_probe.py`, `examples/standard_tools/tests/test_gpt2_tuning_supervised.py` |
| `MODELLAB_CLOUDFLARE_EVIDENCE` | The folder of Cloudflare pages saved on 26 December 2026, which the Workers AI rules record was checked against; its test checks each saved copy's SHA-256 and length and that it holds every quotation (skipped without it). | `server/tests/test_remote_run_rules.py` |
| `MODELLAB_CODING_E2E_LAN_IP` | The address the coding laboratory browser check uses; `127.0.0.1` when unset. | `e2e/coding-laboratory.mjs` |
| `MODELLAB_CODING_MAIN_E2E` | `1` makes the coding laboratory browser check use a fresh main app. | `e2e/coding-laboratory.mjs` |
| `MODELLAB_CODING_SCREENSHOTS` | `1` saves the coding laboratory check's screenshots. | `e2e/coding-laboratory.mjs` |
| `MODELLAB_DEVELOPMENT_TEST_REPORT` | A frozen development-comparison report for its route test (skipped without it). | `e2e/embedding-development.spec.ts`, `server/tests/test_development_embedding_routes.py` |
| `MODELLAB_E2E_DATA` | The disposable data folder a browser test checks before writing to it. The lab reads it only when `MODELLAB_REMOTE_RUN_FAKE_CLOUDFLARE` is set, to refuse that anywhere else. | `server/modellab/remote_run/fake_cloudflare.py` |
| `MODELLAB_E2E_DATA_IDENTITY` | Set by the browser tests themselves: the identity of that disposable folder. The lab reads it only for the same check. | `server/modellab/remote_run/fake_cloudflare.py` |
| `MODELLAB_E2E_EMBEDDING_STAGE` | A verified lab-owned stage for the pinned embedding corpus counts. | `e2e/embedding-corpus.spec.ts`, `e2e/scratch-encoder.spec.ts` |
| `MODELLAB_E2E_PORT` | The port the browser tests' lab uses; a free port is chosen when unset or empty, and an unreadable port, 8321 or 8399 is refused. | `e2e/e2e-port.mjs`, `e2e/e2e-port.spec.ts`, `e2e/playwright.config.ts` |
| `MODELLAB_E2E_RETENTION` | `1` runs the checkpoint retention browser test against its managed lab. | `e2e/checkpoint-retention-preview.spec.ts`, `e2e/serve.mjs` |
| `MODELLAB_E2E_RUNNER_PID` | Set by the browser tests themselves: the process that made that folder. | `e2e/disposable-data.mjs` |
| `MODELLAB_E2E_SPARK` | `1` runs the Spark browser test (needs Spark and Java 21). | `e2e/dataset-spark.spec.ts` |
| `MODELLAB_E2E_SPARK_UNCONFIGURED` | `1` runs the browser test of Spark without a Java home. | `e2e/dataset-spark.spec.ts` |
| `MODELLAB_LEARNING_SCREENSHOTS` | Saves the learning-path browser tests' screenshots when set. | `e2e/dataset-build-report.spec.ts`, `e2e/dataset-token-journey.spec.ts`, `e2e/dataset-zip.spec.ts`, `e2e/embedding-corpus.spec.ts` and 15 more |
| `MODELLAB_MINILM_TEST_ASSETS` | The complete pinned MiniLM base for the real-weight tests. | `examples/embeddings/minilm/tests/test_adapt.py`, `examples/embeddings/minilm/tests/test_adaptation_acceptance.py`, `examples/embeddings/minilm/tests/test_adaptation_saved.py`, `examples/embeddings/minilm/tests/test_reader.py` and 1 more |
| `MODELLAB_MINILM_TEST_AUTHORED` | The three-question authored bundle for the MiniLM tests. | `examples/embeddings/minilm/tests/test_adaptation_acceptance.py` |
| `MODELLAB_MINILM_TEST_EXPORT` | `1` includes the ONNX export in the MiniLM tests. | `e2e/minilm-adaptation.spec.ts`, `server/tests/test_minilm_training_api.py` |
| `MODELLAB_MINILM_TEST_INPUT` | A verified projected training bundle for the MiniLM tests. | `examples/embeddings/minilm/tests/test_adapt.py`, `examples/embeddings/minilm/tests/test_adaptation_saved.py`, `examples/embeddings/minilm/tests/test_session.py` |
| `MODELLAB_MINILM_TEST_JS_TOKENISER` | The locked JavaScript tokeniser package for the same comparison. | `examples/embeddings/minilm/tests/test_reader.py` |
| `MODELLAB_MINILM_TEST_SESSION` | `1` runs the pinned MiniLM app acceptance tests. | `examples/embeddings/minilm/tests/test_session.py` |
| `MODELLAB_MINILM_TEST_XENOVA` | The two pinned tokeniser files for the MiniLM tokeniser comparison. | `examples/embeddings/minilm/tests/test_reader.py` |
| `MODELLAB_QWEN_E2E` | `1` runs the chat tuning browser test (needs verified Qwen assets). | `e2e/chat-tuning.spec.ts` |
| `MODELLAB_RAG_PRACTICE_E2E` | `1` runs the Knowledge practice browser test (needs local MiniLM and Qwen). | `e2e/knowledge-practice.spec.ts` |
| `MODELLAB_REAL_EXPORT` | A real chat export step folder (with `variants/` and `gguf/`) for the GGUF reader test. | `examples/standard_tools/tests/test_chat_export_convert.py` |
| `MODELLAB_SCREENSHOTS_DIR` | Saves the Follow browser test's screenshots into this folder. | `e2e/follow-example.spec.ts`, `e2e/model-chat-handoff.spec.ts`, `e2e/tiny-laboratory.spec.ts` |
| `MODELLAB_SPARK_UI_SCREENSHOTS` | `1` saves the Spark browser test's screenshots. | `e2e/dataset-spark.spec.ts` |
| `MODELLAB_TEST_BUSY_DIR` | A folder a test's child process waits on, to hold a tokeniser build busy. | `server/tests/bpe_children.py`, `server/tests/test_tokenisers_bpe.py` |
| `MODELLAB_TEST_CLIPSEG_DIR` | The lab's downloaded CLIPSeg folder, for the Hub lesson's real-model tests (skipped without it). | `examples/hub_models/tests/test_reproduce.py`, `examples/hub_models/tests/test_segment.py` |
| `MODELLAB_TEST_CLIPSEG_PICTURE` | The Hub lesson's example picture, for the same real-model tests. | `examples/hub_models/tests/test_reproduce.py`, `examples/hub_models/tests/test_segment.py` |
| `MODELLAB_TEST_CODING_CONTAINER` | `1` runs the coding runner's container tests. | `server/tests/test_coding_laboratory.py`, `server/tests/test_coding_runner_launcher.py` |
| `MODELLAB_TEST_MACHINE_DISK_FREE_BYTES` | Set by the test of the tests (`test_stated_disk_free.py`) in its own child pytest: every free-space reading in that process reports this many bytes free, as on a nearly full disk. | `server/tests/conftest.py` |
| `MODELLAB_TEST_MEASURE_MEMORY` | `1` runs the test that trains a real GPT for a few steps in a fresh process and compares its measured peak memory with the estimate a sent run is checked against. | `server/tests/prerequisites.py` |
| `MODELLAB_TEST_MISTRAL_DIR` | A folder of the pinned Mistral 7B Instruct v0.2 files, for the Mistral runner's real-model tests (skipped without it; the files are only read). | `examples/standard_tools/tests/test_mistral_lora.py` |
| `MODELLAB_TEST_MISTRAL_TRAIN` | `1` also runs the Mistral runner's real training test (needs MODELLAB_TEST_MISTRAL_DIR; it loads the 14.5 GB model on the GPU). | `examples/standard_tools/tests/test_mistral_lora.py` |
| `MODELLAB_TEST_QWEN_BUNDLE` | A verified local Qwen3-0.6B bundle for the tests that need one. | `examples/standard_tools/tests/test_chat_notes.py`, `examples/standard_tools/tests/test_chat_tuning.py`, `examples/standard_tools/tests/test_chat_tuning_evaluation.py` |
| `MODELLAB_TEST_QWEN_TRAIN` | `1` runs the own-example Qwen tests on the real model: training, and the whole path from authoring to checked GGUF files (needs MODELLAB_TEST_QWEN_BUNDLE; the second also the built llama.cpp checkout). | `server/tests/prerequisites.py`, `server/tests/test_qwen_examples_end_to_end_real.py` |
| `MODELLAB_TEST_REAL_CONFINED_RERUN` | `1` runs the real embeddings rerun with its file writes confined to the job's folder (needs MODELLAB_DEVELOPMENT_EVAL_CONFIG). | `server/tests/test_development_embedding_routes.py` |
| `MODELLAB_TEST_REAL_OLLAMA` | `1` runs the tests against a real local Ollama. | `server/tests/prerequisites.py`, `server/tests/test_agents.py`, `server/tests/test_agents_browser.py`, `server/tests/test_agents_workflows.py` and 1 more |
| `MODELLAB_TEST_REAL_SPARK` | `1` runs the tests against the provisioned Spark runtime. | `server/tests/test_dataset_spark.py` |
| `MODELLAB_TEST_RECORDER_DOCKER` | `1` runs the recorder tests that use Docker. | `server/tests/test_recorder_runtime.py` |
| `MODELLAB_TEST_RECORDER_FIXTURE_BASE` | A local alternative to the recorder fixture's Node base image. | `server/tests/test_recorder_runtime.py` |
| `MODELLAB_TEST_RECORDER_HELPER_BASE` | A local alternative to the recorder helper's base image. | `server/tests/test_recorder_runtime.py` |
| `MODELLAB_TEST_RECORDER_OUTPOST_IMAGE` | A local alternative to the recorder's Outpost image. | `server/tests/test_recorder_runtime.py` |
| `MODELLAB_TEST_RECORDER_OUTPOST_SOURCE` | A local alternative to the recorder's Outpost source checkout. | `server/tests/test_recorder_runtime.py` |
| `MODELLAB_TINY_PRIORITY_SCREENSHOTS` | Saves the Tiny laboratory browser test's screenshots when set. | `e2e/tiny-laboratory.spec.ts` |
| `MODELLAB_VIEWER_SCREENSHOTS` | Saves the dataset viewer browser test's screenshots when set. | `e2e/dataset-viewer.spec.ts` |
| `MODELLAB_WRITE_ACTOR_FIXTURE` | `1` makes the actor process test rewrite `web/src/features/agents/actorFixture.json` from runs against the scripted stand-in for Ollama (about two minutes: it waits for a real timer). | `web/src/features/agents/actorFixture.json` |
| `MODELLAB_WRITE_EDGE_FIXTURE` | `1` makes the edge fixture test rewrite `web/src/features/edge/edgeFixture.json` from a real bench of two tiny test runs, measured on this machine, and a scripted stand-in for Ollama. | `web/src/features/edge/edgeFixture.json` |
| `MODELLAB_WRITE_EVALUATION_FIXTURE` | `1` makes the evaluation fixture test rewrite `web/src/features/evaluation/evaluationFixture.json` from the evaluation routes' own replies, with the runner's calls sent to a scripted stand-in for Ollama. | `web/src/features/evaluation/evaluationFixture.json` |
| `MODELLAB_WRITE_GATEWAY_FIXTURE` | `1` makes the gateway fixture test rewrite `web/src/features/agents/gatewayFixture.json` from the gateway's own replies to a scripted stand-in for Ollama. | `web/src/features/agents/gatewayFixture.json` |
| `MODELLAB_WRITE_INTERVENTIONS_FIXTURE` | `1` makes the interventions fixture test rewrite `web/src/features/interventions/interventionsFixture.json` from the Swap one activation routes' own replies on a small GPT trained in the test. | `web/src/features/interventions/interventionsFixture.json` |
| `MODELLAB_WRITE_MCP_FIXTURE` | `1` makes the MCP fixture test rewrite `web/src/features/agents/mcpFixture.json` from runs against the scripted stand-in for Ollama. | `web/src/features/agents/mcpFixture.json` |
| `MODELLAB_WRITE_PASS_RATE_KNOWN_VALUES` | `1` makes the pass-rate known-values test copy `server/modellab/evaluation/known_values.json` over `web/src/components/passRateKnownValues.json`, byte for byte. | `server/modellab/evaluation/known_values.json`, `web/src/components/passRateKnownValues.json` |
| `MODELLAB_WRITE_PATTERN_FIXTURE` | `1` makes the agent patterns fixture test rewrite `web/src/features/agents/patternFixture.json` from runs of each pattern against the scripted stand-in for Ollama. | `web/src/features/agents/patternFixture.json` |
| `MODELLAB_WRITE_SAFETY_FIXTURE` | `1` makes the safety web fixture test rewrite `web/src/features/agents/safetyFixture.json` from the safety lesson's own routes, run against a scripted stand-in for Ollama. | `web/src/features/agents/safetyFixture.json` |
| `MODELLAB_WRITE_SAMPLE_WALK` | `1` makes the sample-walk test rewrite `web/src/content/sampleWalk.json` from what the lab computes, after a deliberate change to the built-in sample, the tokeniser or the Tiny preset. | `server/tests/test_sample_walk.py` |
| `MODELLAB_WRITE_WORKFLOW_FIXTURE` | `1` makes the workflows fixture test rewrite `web/src/features/agents/workflowFixture.json` from runs of each workflow against the scripted stand-in for Ollama. | `web/src/features/agents/workflowFixture.json` |
