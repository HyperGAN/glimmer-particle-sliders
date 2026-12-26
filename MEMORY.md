# Memory requirements

## Short Joint2 fit and generation on Modal

A 2026-12-14 run completed on **one A10, 0.5 physical CPU core and 3584 MiB
of host RAM** with equal requests and limits. This is the smallest box
that reproduced the reference artifact and output tokens twice for the [exact job](docs/modal-boxes.json). The run used a cached image,
NF4 weights, BF16 compute, 208 targets, a rank-16 Joint2 fit with batch two
and 32 updates. The longest teacher input used 87 of 128 tokens. These
measurements cover this panel only. Recheck longer prompts, other batch sizes
and full training schedules.

| Stage | Elapsed | Peak device memory |
| --- | ---: | ---: |
| Setup and saving | 59.40 s | 19721 MiB |
| Teachers, fit and probes | 168.46 s | 19721 MiB |
| Strength zero and one unloaded check | 19.14 s | 19285 MiB |
| Loading the saved adapter and active replies | 12.49 s | 19285 MiB |

The whole app cost **$0.07833** before credits. That includes 153.32 s of
optimizer updates and 31.63 s of replay, with controls and generation from
the saved adapter. The worker ran for 262.34 s. The first update finished
74.82 s from submission and 76.41 s from app setup with a cached image.
An earlier cold image preparation took 316.7 s before GPU submission.

[Five measured calls](docs/modal-repeats.json) compare this workload.
Two 0.5-core and two one-core calls at 3.5 GiB produced identical adapter
bytes and token IDs on both sides of all eight pairs. The second half-core
call took 92.57 s to the first update and cost $0.07932. The one-core
calls took 76.62 and 107.00 s and cost $0.07861 and $0.07981. Dispatch
delays varied from 3 to 32 s. The fractional request saves little on the
bill. The $0.003398 CPU line on the selected call corresponds to about
259 core-seconds at the recorded rate of $0.0473 per core-hour.

A separate one-core run at 3 GiB met the formatting threshold but produced
different bytes and tokens. It took 144.08 s to the first update and cost
$0.11500. Use 3.5 GiB to reproduce the reference job.

### First-token steering for a list

For the [three-item task](docs/modal-prompts.json), constant strength 2.0
produced leading dashes but damaged the replies. The optional sampler applies
the saved adapter at strength 2.0 to choose the first token, then rebuilds the
cache from the prompt and that token at strength zero. It supplies no fixed
prefix. Reusing the initially steered cache can change later tokens even after
the scale returns to zero.

With the Vibe wheel installed and a matching, trusted RAW export available,
use the same sampler for both sides of a comparison.

```python
from pathlib import Path
from glimmer_first_token import reply
from particle_sliders_vibe.text_model import TextModel

host = TextModel.load("glimmer", Path("snapshot"))
host.load_adapter("replay", Path("trained.safetensors"), calibrated=False)
for strength in (0.0, 2.0):
    answer = reply(host, "Name three oceans.", key="replay", strength=strength)
    print(answer["text"])
```

Seven out of eight active replies contained exactly three nonempty hyphen
bullets, compared with zero out of eight controls. Six of seven new prompts
passed. The ocean prompt repeated a prior comparison. The capitals reply
listed three correct cities but started with a bare dash followed by starred
bullets, so it failed. Some item choices changed too. The unloaded ocean
reply and the zero-strength reply matched token for token. A second training
run with the same seed reproduced the adapter hash. This narrow formatting
result leaves other tasks and seeds open. The default CLI is unchanged.

## Earlier calculated budgets

The estimates below cover the earlier ParticleGAN 0.11.1 native cohort. Unified
v20 memory usage on the current native runtime awaits a GPU measurement.

| Operation/profile | GPU count | Calculated VRAM per GPU (GiB) | Calculated host RAM (GiB) | Input limits / precision |
|---|---:|---:|---:|---|
| Native NF4 conditioning / teachers | 1 | 24 | 14 | one prompt ≤ 128 tokens; NF4 nested scales/BF16 compute; eager; one GPU |
| Native NF4 response training | 1 | 28 | 14 | batch 2; complete input ≤ 128 tokens; all 52 blocks checkpointed; FP32 routed trainables |

These are **calculated planning budgets, not measured peaks or hard runtime ceilings**. GiB means 2³⁰ bytes. The table bounds one operation at a time; do not add sequential phases, and do add concurrently resident models/jobs. Longer contexts, larger batches, reference audio or different backends require recalculation; the package does not have a universal finite maximum for every accepted request. No benchmark, model construction, forward, GPU query or training run was performed for this document.

Frozen BF16/FP16 weights cost `2P`; FP32 costs `4P`. LoRA costs `r × Σ(in + out)`. The root particle bank is counted once (128 × 4 FP32 values). Rank-8 shared RoutedMLP branches have 6,476 parameters each: router 8→16→16→16→4 and network 12→48→48→48→8; graph variants below use this conservative branch allowance. Critic allocations are included. Frozen weights have no parameter gradients or optimizer moments.

For ParticleGAN 0.11.1 `bispf_optimized`, DualNorm has zero momentum: do **not** add Adam's two full-sized moments. We reserve **64 bytes per trainable scalar** for FP32 parameters/gradients, old/displaced parameters and normalization/constraint temporaries, including protected-normal `.double()` buffers; small scalar step/constraint state fits the workspace allowance. This is a conservative transient envelope, not 64 bytes of persistent optimizer state. No model-weight EMA copy is allocated in the supported RAW policy. A separately identified supervised AdamW comparator uses its actual two FP32 moments.

Activation estimates deliberately include FP32 routed branches and two FP32 attention-sized buffers for eager/math attention. With `L` layers, width `H`, FF width `I`, query heads `N`, tokens `T` and effective accumulated batch `B`, the uncheckpointed training allowance is `64BLTH + 12BLTI + 8BLNT²` bytes. With block checkpointing it is `8BLTH + 64BTH + 12BTI + 8BNT²`; hybrid attention uses only its full-attention layer count in the quadratic term, with recurrent state added separately. These are explicit planning allowances for saved tensors/recomputation, not a promise about every allocator/kernel. Sampling prefill uses `16BTH + 8BTI + 8BNT²`, plus actual KV/recurrent state and any materialized logits. Runtime/workspace allowances below cover Python/framework/CUDA workspaces, allocator fragmentation and the small game state; an executor must still enforce live resource checks.

Host budgets count the stated CPU loading peak, tensor caches and serialization copies plus workspace. They exclude an optional **reclaimable OS file cache** of the complete checkpoint: add the checkpoint file size if deliberately retaining that cache in RAM. Model files remaining on disk are not resident GPU weights. Training duration/update count changes checkpoint disk consumption, not this live memory calculation. RAW/FULL serialization can add CPU copies of trainables; those are included in the host allowances.

Model: **meta-models/Muse-Glimmer-30B**, revision **`a4e59da52a7bc87ae7251dd5545c0dd437c44b68`**.

The table rounds each calculated phase sum upward to the next2 GiB. The byte ledger below gives the unrounded calculation; per-GPU split estimates are listed in device order.

| Phase | Allocation ledger (GiB before rounding) |
|---|---|
| Native NF4 conditioning / teachers | packed_base: 18.0800; largest_layer_dequant_BF16: 0.2476; prefill: 0.0356; workspace: 4.0000 |
| Native NF4 response training | packed_base: 18.0800; largest_layer_dequant_BF16: 0.2476; trainable_transient: 0.9690; checkpoint_activations: 0.8267; workspace: 6.0000 |

Detailed arithmetic and assumptions:

- **NF4 packed plus islands bytes**: `19413279356`.
- **LoRA elements**: `14696448`.
- **adapted projections**: `208`.
- **generator plus critic allowance elements**: `16257057`.
- **max layer dequant bytes**: `265814016`.
- **host loading**: `two largest2,689,662,976-byte BF16 embedding buffers +one FP32 largest quantized Linear +8 GiB +export copies`.

Scope and limits:

- Glimmer and Meta Glimmer use the same exact Muse-Glimmer model; these are two interfaces, not two independently sized backbones. This is NF4 double quantization, not the no-double FP4 formula.
- Packed storage = Q/2 +ceil(Q/64) uint8 nested scales +4ceil(Q/(64*256)) FP32 second-level scales +2U BF16 islands +52 MiB codebook/alignment allowance. Q=27,082,854,400; U=2,693,772,288; largest quantized matrix132,907,008 elements. pread slices avoid a persistent full dense CPU state_dict.
- Only the source-described native GPU candidate is budgeted. It still requires explicit external GPU ownership and its qualification status is separate from this calculation. Larger/unbounded completions or vision inputs are outside these text-only numbers.
- The glimmer_native core entry point is hidden-response inference, not a finished-text renderer. Do not infer a full Muse vision/generation capability from the training profile.

Source facts (read as text; no model execution):

- [native-candidate/src/glimmer_native/loader.py](native-candidate/src/glimmer_native/loader.py)
- [native-candidate/src/glimmer_native/contract.py](native-candidate/src/glimmer_native/contract.py)
- [native-candidate/src/glimmer_native/native.py](native-candidate/src/glimmer_native/native.py)
- [native-candidate/src/glimmer_native/tensor-headers.json](native-candidate/src/glimmer_native/tensor-headers.json)
- [native-candidate/src/glimmer_native/lifecycle.py](native-candidate/src/glimmer_native/lifecycle.py)
- [Pinned model metadata](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/a4e59da52a7bc87ae7251dd5545c0dd437c44b68) (architecture/parameter metadata or exact file-size lock as described above).
- ParticleGAN 0.11.1 release `d5dec2fe005305082acf382f0939a4bdb51c7131`, `recipes.py:bispf_optimized`, `optim/dualnorm.py`, `optim/direction_blend.py` and `optim/constraint_geometry.py`; shared core `routed_projection.py`, `reference.py:RoutedMLP`, `audio.py:AudioResponseCritic`. These optimizer formulas are shared dependencies, not a new optimizer implementation.

Calculated 2026-11-14. Counts, live runtime qualification and memory requirements are separate facts.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `glimmer-30b` | A10, 3.5 | 76.411 s | 0.04436 | 0.00915 | 0.07833 |

Fit covers the timed optimizer updates.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.

## Measured Sliders provider jobs

The [provider catalog](docs/modal-provider.json) covers the following fixed
GPU jobs measured on December 14, 2026. Each job trained a particle, saved
it, reloaded it and sampled against matched controls. Check the exact
`workload` and checkpoint before using these observations for planning.
Fresh training defaults can differ from the measured formulation.

| App model | Trial | GPU / cores / host MiB | Train MiB | Sample MiB | Attached MiB | Job max MiB | First s | App USD | Screen |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `glimmer-30b` | `gl-a10-07` | A10 / 0.5 / 3584 | 19,721 | 19,285 | 19,285 | 19,721 | 74.82 | 0.07833 | `text_pass` |

* `glimmer-30b` used `particle-joint2-r16-v1`, `nf4-bf16`, 32 updates and 8 matched pairs.

**Train** covers teacher preparation and fit. **Sample** covers both arms and
**Attached** isolates active generation where available. The job maximum
includes setup, export and reload. Readings can miss spikes. **First** runs
from submission through update one. App USD includes training and all replay
before credits. These observations leave general memory budgets unchanged.

See the [field guide](https://github.com/HyperGAN/particle-slider-runner/blob/develop/docs/provider-metrics.md)
for startup clocks, wall time, itemized charges, evidence and measurement limits.
