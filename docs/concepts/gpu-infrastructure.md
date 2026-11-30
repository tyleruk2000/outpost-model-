# GPU infrastructure

## The idea

Training repeats large arrays of multiply-and-add operations. A CPU is good at
running varied work and following branches. A GPU can run many similar operations
in parallel, so large matrix products can keep many of its execution units busy.
A small model or batch may leave most of those units waiting. Starting a GPU
operation and moving its inputs also take time.

**Capacity** is how much memory a machine can hold. **Bandwidth** is how many
bytes can move per second along a path. **Latency** is how long a particular
transfer or operation takes to start or finish. The processor needs the next
arrays on time, as well as enough space to hold them.

```mermaid
flowchart TD
  accTitle: How data reaches the processor
  A[Token files on storage] --> B[Batch arrays in main memory]
  B --> C[CPU work or transfer to accelerator]
  C --> D[Model operations]
  D --> E[Gradients and optimiser state]
  E --> F[Weights and saved checkpoints]
```

The lab reads a batch, places its arrays on the selected device, computes scores
and gradients, updates the weights and saves some steps. An Apple Silicon Mac
uses unified memory shared by the CPU and GPU. A discrete GPU normally has its
own memory, so crossing from main memory to device memory can add work.

## The arithmetic

With batch size `B`, context length `T` and width `C`, a block takes
`x (B, T, C)`. Its attention creates arrays with dimensions including
`(B, H, T, T)` in the lab’s explicit attention. Its MLP temporarily widens the
stream to `(B, T, 4C)`. Each four-byte float uses four bytes of storage. For
example, the element count for one attention score array is `B × H × T × T`.
Doubling `T` quadruples that array’s size with the other dimensions unchanged.

Memory also holds the model parameters, their gradients, intermediate
activations used for backpropagation and the optimiser’s state. AdamW keeps two
running numbers per updated weight. Dtype, implementation, allocator and
which arrays are kept all affect the peak. A checkpoint size alone cannot
predict peak GPU memory.

At a larger scale, data parallelism has multiple cards process different batches
with model replicas and combine gradients. Sharding can spread weights,
gradients or optimiser state across cards and gather the needed parts during a
calculation. Tensor parallelism splits work inside matrix operations. Pipeline
parallelism assigns different groups of layers to different devices and sends
activations between them. Within one machine, the card links matter. Across
machines, network bandwidth and latency can decide how much time is spent
waiting for other workers. These are descriptions of distributed training.
[PyTorch distributed overview](https://docs.pytorch.org/tutorials/beginner/dist_overview.html)

## See it

Open [Train](http://127.0.0.1:8321/train) and check the planned device. Train
a small run with **Measure training phases**, then open the run in
[Runs](http://127.0.0.1:8321/runs). Read the device reported for the run. The
header shows the lab’s preferred processor. The timing bars measure the active
training phases when recording was enabled and synchronise GPU work at phase
boundaries. The [storage and timing guide](../storage-and-timing.md) explains
exactly what those bars count.

Compare two runs with the same dataset, model settings and step count on CPU and
an available GPU. Compare tokens per second and active phase times on your
machine. A larger batch may change the balance of compute and movement, but also
changes the training workload. Keep it fixed for the first comparison.

The Hardware panel samples the lab’s processor share, resident memory and
available system memory, disk space and supported GPU counters. On Apple’s
GPU, PyTorch supplies memory figures. It does not supply temperature and
utilisation to this panel. On NVIDIA the lab uses PyTorch memory and can use
`nvidia-smi` for utilisation and temperature when available. Missing probes
leave missing figures. The lab records single-device runs. It describes
multi-card and multi-machine techniques without running or measuring them.

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `attention`, builds the query, key, value and score arrays.
- [`server/modellab/hardware.py`](../../server/modellab/hardware.py), excerpt `hardware_sample`, reads the host and chosen device counters.
- [`PhaseTiming`](../../server/modellab/training/timing.py) records clocks and synchronises accelerator work.

## Common misunderstandings

- More GPU memory can fit a bigger workload. It does not by itself increase
  compute speed or bandwidth.
- A fast drive and fast GPU memory serve different parts of the path. A
  filesystem speed test cannot measure the rate of GPU matrix operations.
- Utilisation is a sampled reading. It does not by itself identify the
  operation responsible for a wait or show that a run learned more.
- Time spent waiting for data, saving or communicating reduces the wall-time
  benefit of more parallel compute. Measure the relevant workload.
