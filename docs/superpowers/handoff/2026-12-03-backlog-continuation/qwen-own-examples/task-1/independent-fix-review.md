# Own Qwen Task1 custody correction independent review

Accepted narrow correction, no remaining actionable findings. Verified fix.patch `3cd0aa69dadf0ebf87c6f522541b5006d0dd12b13a34c9cdad358be151734c72`, resulting full six-file patch `7797155b21452c1dfb0880c3e225a661c3c59ca98dc33f40791f44d853691f88`, all six delivered hashes and unchanged shared auxiliary digest. Original package remains unchanged; only qwen_data.py and its tests differ from it.

The reported P2 is resolved: ExamplesService requires exact TrainingWorker, pins instance/root and invokes canonical auxiliary.job with fixed import kind. Each scope requires exact issued/active AuxiliaryLease, same worker/operation/root, non-heavy reservation and no native PendingCustody before registering the retained scope/opening storage. Current registered ownership is enforced by assert_active; stale/unissued/foreign/heavy/structural substitutes fail. Existing strong scope registration, sticky cleanup failure and confirmed teardown behaviour remain. This introduces no scheduler or native heavy capability.

Independent exact supplied three-module suite plus unchanged original fake-worker publication probe: **83 passed in1.18s**. Includes real worker upload/read and concurrent-heavy-progress/reset/shutdown checks plus nine new custody cases. No root/shared-source edits, model/native/app jobs or external calls.

This accepts the custody fix against the previously reviewed Task1 component. App registration, own-Qwen native preparation/training/comparison and actual custom/API/browser acceptance remain outside this package. No claim is made that those later capabilities are ready.
