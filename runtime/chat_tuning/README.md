# Fixed native authored Qwen worker

The `policy.json` file is a checksum-locked derivative of the approved lesson
contract. `source-hashes.json` fixes the trusted child code and this policy.
The model files and optional environment are deliberately absent from this folder.
The worker refuses changed source, runtime versions or asset bytes.

The server starts only the adjacent fixed worker through the measured macOS
Seatbelt boundary. The learner-editable examples, ambient environment and network
are not admitted. Source edits require a new independent review and source lock.

`prepare_authored` is an explicit tokenizer-only callback. It does not download,
install, load model weights, update parameters or generate replies. `NativeWorker`
is a serial owned-job API for the shared training queue. Its internal commands are
not HTTP endpoints and accept no browser paths or arbitrary commands. `evaluate`
reports unavailable until the separate inference rehearsal has been accepted.

A process RSS observation and an MPS allocator observation overlap on unified
memory and must never be added. The external 125 ms sampler, parent available-memory
checks and deadlines are backstops, not instantaneous native allocator quotas.

The app must wire explicit device admission and saved-state publication in Task 3.
A historical numerical rehearsal alone does not make passive setup ready. Each
new worker runs a fresh path-specific guard probe. Run identity binds the stable
frozen guard-policy digest; a current DeviceAdmission binds its actual ephemeral
profile and session, never a previous job's pathname-dependent profile hash.
