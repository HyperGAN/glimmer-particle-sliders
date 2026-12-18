# Glimmer particle sliders

## Train a text vibe with the joint2 recipe

Describe the style in one phrase to train a slider for Muse Glimmer 30B. The native CUDA worker uses ParticleGAN 0.17.0 with Unified v17. Fresh fits train the `particle-joint2-r16-v1` formulation, the current leaderboard winner (Particle Sliders Core 0.17.0). It fits rank-16, alpha-8 shared-net attention branches, each with its own down, router and zero-initialized up, routed through one shared 256 × 4 particle bank and one shared width-384 mixing net. On each matched continuation, the joint2 critic reads the [candidate, teacher, neutral] last-token triplet in one width-128 spectrally normalized encoder and scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the teacher itself scores exactly zero. Archived `anima-2b-v2` (cycle28) RAWs still load. Training uses common noise σ = 0.15, response scale 1 and live RAW weights. The default run qualifies at least 16 teaching contexts, trains for 32 updates on a 128-step optimizer schedule, and calibrates strength on finished replies. The trainer keeps distinct teaching tasks separate from ranking and confirmation. Export requires intact replies and positive measured gain on both panels, then token-for-token replay with the selected strength and schedule.

A two-update run on the frozen pretrained model changed the up-projection weights of all 208 attention adapter branches. Reloading RAW reproduced the trained hidden response exactly, and strength zero reproduced the frozen response. [Native fit receipt](docs/anima-v2-native-smoke.json); that run predates the joint2 port and used the cycle28 profile.

From this checkout, install the text runtime in its own environment. Set `CUDA_VISIBLE_DEVICES` to one GPU UUID, `NANOGPT_API_KEY` for the Jev reader during training, and `MODEL_SNAPSHOT` to the local snapshot directory ending in `a4e59da52a7bc87ae7251dd5545c0dd437c44b68`.

```sh
python3.12 -m venv .venv-text
.venv-text/bin/pip install ./vibe
.venv-text/bin/glimmer-vibe --snapshot "$MODEL_SNAPSHOT" --vibe "short, playful rhymes" --out ./rhyming
.venv-text/bin/glimmer-vibe --snapshot "$MODEL_SNAPSHOT" --adapter ./rhyming/slider.safetensors --prompt "Welcome a friend to a library."
```

Omit `--adapter` to generate with the base model. The run directory contains the teacher verdicts, RAW checkpoints, strength comparisons, and held-out replies. Use `--teacher-source PRIOR_RUN` with the same phrase and a new output directory to continue collecting teachers. Use `--frozen-source PRIOR_RUN` to fit a new adapter from completed frozen targets.

Once `fit-complete.json` exists, use `--resume-fit` with the original `--out`
or `--fit-source PRIOR_RUN` with a new `--out` to finish qualification and
publication from the saved RAW. [Shared training implementation](https://github.com/HyperGAN/particle-sliders/tree/d19d573645001a4bdffebe933d79911319965d21/packages/particle-sliders-vibe#train-and-sample-a-text-vibe).

In the earlier rhyme qualification on four held-out prompts, the selected constant strength of 2.0 raised mean rhyme score by 0.053 on a 0–1 scale. Most of the gain came from one prompt.

## Sample with sliders: CLI, HTTP, MCP and OpenAI chat

The `./vibe` package registers Glimmer with the shared sampler core
([particle-sliders `docs/samplers.md`](https://github.com/HyperGAN/particle-sliders/blob/105b6804fede1de032405f68797e7abe87a173d8/docs/samplers.md)),
so agents and scripts render exactly as sliders.ntcai.xyz does: the shared
Vibe text model, greedy decoding, dose = strength × each slider's searched
alpha, and two or more sliders merged first into one lossless Vibe union.

```sh
export GLIMMER_SNAPSHOT="$MODEL_SNAPSHOT" PARTICLE_SLIDERS_TOKEN=sldr_...
.venv-text/bin/particle-slider-sampler sample glimmer-30b --prompt "Welcome a friend to a library." \
    --slider sl_0123...:1 --slider ./rhyming/slider.safetensors:-0.5
.venv-text/bin/particle-slider-sampler merge glimmer-30b sl_aaa...:1 sl_bbb...:0.5 --mode native
.venv-text/bin/particle-slider-sampler mcp                 # stdio MCP server for agents
.venv-text/bin/glimmer-slider-server --port 8920          # core JSON routes + /v1/chat/completions
curl -s localhost:8920/v1/chat/completions -d '{"model": "glimmer-30b",
  "messages": [{"role": "user", "content": "Welcome a friend to a library."}],
  "sliders": ["sl_0123...:1"], "stream": true}'
```

Options: `max_tokens` (up to 8192), `system` (text before the prompt in the
single user turn), `compare` (also return the sliders-off reply) and `format`
(`txt` or `json`). The chat route is single-turn and greedy; `temperature` is
ignored. There is no ComfyUI node: ComfyUI hosts diffusion graphs, not a 30B
streaming chat model.

## Shared response packages and prior studies

**Calculated memory:** Native NF4 text-response training: **28 GiB GPU / 14 GiB host**, batch 2/128 tokens, checkpointed. Same Muse-Glimmer backbone as the other Glimmer interface. [Full memory ledger and limits](MEMORY.md). These are planning estimates, not measured peaks.

The separate CPU fixture and native response study retain their exact shared core **0.16.0**
and **ParticleGAN 0.16.0** environment for reproduction. They are HNDL reproduction packages,
not the current recipe; fresh training is the joint2 text vibe above.
The [previous CPU fixture and native response study](https://github.com/HyperGAN/glimmer-particle-sliders/tree/fbc67492e6973300b458a78aaf9cb4dc62231de3)
used shared core 0.15.2 and ParticleGAN 0.11.1. Load their checkpoints with
those original packages.

The root `glimmer_modern` package provides the width-12 FP32 CPU response
fixture. The separate [native NF4 package](native-candidate/README.md) keeps the
full pinned 30B model's 6656-wide response and explicit continuous domain.
The completed finished-output comparison reuses four saved RAW32 checkpoints
under the original common128 schedule. **G0.0001 and G0.001 tie best**, each
with mean intended-effect ON−OFF gain **+1.0** across the two matched cases;
G0.012 and G0.036 each score0. There is **no unique rate or default change**.
See [the decision, exact common options and scope](LEARNING-RATES.md).
The older G0.001/RAW128 teacher-response SSE screen is retained as historical
diagnostic evidence, not a current text-effect selector.

```sh
python -m pip install 'git+https://github.com/HyperGAN/glimmer-particle-sliders.git@main'
```

Use a fresh environment. The installed product pins the exact shared-core Git
commit; its source guard checks the complete installed core inventory and
actual immutable VCS origin. Its new CPU protocol is
`glimmer-modern-final-hidden-hg-hndl-engine-v6-cpu`. Native installation uses the
separate subdirectory and its own response/inference backend.

The shared lifecycle owns updates, losses, penalties, optimizers, full-state
continuation and inference export. HyperGAN's verified builder executes HNDL
routed projections and the critic. The real 128 × 4 bank, rank8/alpha8 branches,
frozen base, seed policy and raw hidden-response geometry are unchanged.

Disable model-weight EMA explicitly (`ema_decay=None`) and use raw current
weights for training, selection, confirmation, export and inference. Do not add
EMA or checkpoint averaging. Historical EMA compatibility evidence stays scoped
to its original source and does not guide current runs.

The default root package admits only its synthetic CPU fixture; it does not
load pretrained Glimmer. The native package requires its exact model assets,
BF16/NF4 numerical policy, source locks and explicit device/resource admission.
The native package uses `release-0.16.0` with the explicit `continuous` domain
for its full 6,656-wide response.

[Learning-rate controls](LEARNING-RATES.md) expose the exact saved tied options;
omitted controls retain inherited defaults. Use one score: the equal-case mean
intended-effect intensity ON minus matched OFF in finished text. Teacher SSE,
preservation, beauty and confidence are diagnostics, never selectors or
tiebreaks. Reuse completed searches, saved RAW checkpoints and existing scores;
no repeated search, rerating or extra confirmation is required. Plain-text and
Meta/chat interfaces share one base but retain separate conditioning and results.

The [historical source locks](https://github.com/HyperGAN/glimmer-particle-sliders/blob/fc2fcfc98d13db0a7f313a613459f2793c89a7a9/compatibility/pre-pg095/README.md),
[original extraction](docs/extraction-provenance.json),
[core migration](docs/core-migration.json) and
[LR migration](docs/lr-migration.json) retain their original bytes.
[Prior migration evidence](https://github.com/HyperGAN/glimmer-particle-sliders/blob/fc2fcfc98d13db0a7f313a613459f2793c89a7a9/docs/pg095-migration.json) describes the earlier source cohort.
The pre-learning-rate cohort retains its [original requirements lock](https://github.com/HyperGAN/glimmer-particle-sliders/blob/fc2fcfc98d13db0a7f313a613459f2793c89a7a9/compatibility/pre-lr-v3/requirements.txt).
The [Meta repository](https://github.com/mikkel/meta-glimmer-particle-slider)
and its 20 published PG82 controls remain a separate reproduction path with
original loaders and recipes. New code does not retrain or relabel those weights.


## Optional shared explicit fresh initialization

See [the separate Glimmer / Meta Glimmer scoped API](SCOPED.md) for one owner-integrated addon with distinct interface/lane identities, authentic completed caches, strict FULL restore and RAW hidden-response inference. Four shared installed synthetic cases do not qualify native NF4 execution or change the measured LR ties.

## Merge trained sliders

Install the shared merge package and this product in the same environment.

```bash
python -m pip install '.[merge]'
particle-slider-merge --model glimmer-modern --slider first.pt 1.25 --slider second.pt -0.75 --out combined.safetensors
```

The result is one exact, independently routed adapter. Its outer strength scales the signed contributions together. Size grows with the source payloads. For the NF4 product, install native-candidate and use glimmer-native. Call `glimmer_modern_merge.merge.open_inference` or `glimmer_native_merge.merge.open_inference` with the first source's native request, options and originating runtime.
