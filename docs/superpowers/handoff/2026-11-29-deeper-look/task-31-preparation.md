# Task 31 preparation — no container built yet

The local Docker Desktop daemon is available on 30 November. Read-only
`docker version` reports client and engine 23.0.5, Docker Desktop 4.19.0, Linux
arm64 engine. The configured endpoint is the local Unix socket under the owner's
Docker folder. Reading the socket needed expanded filesystem access, then worked;
this is not an absent-daemon case. Do not change Docker Desktop or existing
containers. Use a distinct temporary project name, unused loopback port and
owned test volume for the real smoke test after Task 30. Remove only those test
resources afterwards. Record image size and build/run evidence.

The brief's fallback for unavailable Docker does not apply unless a new blocker
actually prevents the build. Do not claim Mac GPU support inside Docker; this
engine runs Linux and the ordinary native Mac install remains the GPU route.

The current server pyproject already routes Linux PyTorch to the explicit
`pytorch-cpu` index, with its resolved wheels in uv.lock. Preserve the frozen
CPU build. A CUDA build argument must actually select CUDA wheels, not merely
set a value ignored by that source/lock mapping. Verify its mechanism against
the installed uv behaviour and report that no physical NVIDIA GPU was available
on this Mac; a valid override file alone is not a tested GPU training run.
