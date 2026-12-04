# h3-attention

**Attention control for MiniMax H3 inference** — reduce hallucination, identity drift, reference loss, and prompt deviation without retraining.

[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20the%20project-ff5f5f?logo=ko-fi&logoColor=white)](https://ko-fi.com/miguelgerardodlrm)

## Overview

`h3-attention` adds an additive bias to the self-attention of MiniMax H3 during inference, so the
generated video attends more (or less) to the references, the prompt, neighbouring frames and the
audio. Each mechanism has its own strength and they can change per denoising phase.

Two install paths exist:

- **ComfyUI (native, the supported path)** — the **H3 Attention Controller** node chain-patches the
  transformer blocks of a ComfyUI `MODEL` (`patches_replace["dit"]`). This is what the example
  workflows use.
- **Diffusers** — `install_controller_on_model(pipe)` (or `controller.install(transformer,
  scheduler=...)`) wraps the attention processors of a Diffusers `MiniMaxH3Transformer3DModel`. A
  forward hook reads the packed layout and the step of every call, and the blocks run the same biased
  attention as in ComfyUI. Not yet run on the released weights (see
  [Limitations](#limitations--risks)).

### Key Features

- **7 control mechanisms** — reference boost, identity lock, prompt adherence, temporal lock,
  subject separation, audio strength, adaptive mode
- **Phase schedules** — different strengths for the early/middle/late part of denoising
- **Chain-patching** — wraps an existing block patch instead of replacing it; when control is
  inactive the previous attention (Sage, BlockSparse, ...) runs untouched
- **Fail-safe** — a model that is not a native MiniMax H3 model passes through unchanged
- **ComfyUI integration** — controller, settings and debug nodes plus two ready-made two-pass workflows
- **Debug metrics** — reference/prompt/temporal affinity per step, printed or saved as JSON

> **⚠️ Performance note:** Using these attention-control nodes can **significantly slow down video generation** — however, the results will be of **higher quality** (stronger identity preservation, fewer hallucinations, better prompt adherence).
>
> **Nota:** El uso de estos nodos de control de atención puede **ralentizar significativamente la generación de videos**; sin embargo, los resultados serán de **mayor calidad** (preservación de identidad más fuerte, menos alucinaciones y mejor adherencia al prompt).

## Installation

**ComfyUI:** clone the repository into `ComfyUI/custom_nodes/` and fully restart ComfyUI. ComfyUI
already provides torch, so nothing else needs installing for the nodes. (`pip install` alone does not
register nodes: ComfyUI only loads packs from `custom_nodes/`.)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/miguelgerardodlrm/h3-attention.git
```

**Python package** (library use, tests):

```bash
git clone https://github.com/miguelgerardodlrm/h3-attention.git
cd h3-attention
pip install -e .              # core (torch)
pip install -e ".[diffusers]" # + Diffusers install path (diffusers, transformers, accelerate)
pip install -e ".[dev]"       # + pytest, ruff, mypy
```

## ComfyUI Nodes

Three nodes appear under **MiniMax H3/Attention**:

1. **H3 Attention Controller** — takes a `MODEL` and returns the controlled `MODEL` (plus the
   controller for the debug node). Place it last in the model chain, right before the guider.
   - `preset` is used only when no Settings node is connected; a connected **Settings node always
     wins**. `custom` needs a Settings node (without one it falls back to `maximum_coherence`).
   - `schedule` other than `none` **replaces the six strengths** (reference, identity, prompt,
     temporal, subject separation, audio) at every step with the values of the current phase. Pick
     `none` to apply the strengths of the preset/Settings as they are.
2. **H3 Attention Settings** — every parameter of the configuration, starting from a preset;
   connect it to the controller's `settings` input.
3. **H3 Attention Debug** — prints, summarizes and saves the metrics. Metrics are recorded only with
   `debug_attention` or `adaptive_mode` enabled (Settings node). Two ways to wire it:
   - its `debug_node` output into the controller's `debug_node` input: one console line per
     recorded step, and with `save_to_file` the JSON file is rewritten after each one;
   - the controller's `controller` output into its `controller` input, plus any output produced
     after sampling (e.g. the pass-1 `LATENT`) into `trigger`: the node runs after generation and its
     `metrics_summary` covers that run.

Every sampling run starts from the configured strengths: the schedule and adaptive mode only change
them within a run.

## ComfyUI Workflows

Two templates in `example_workflows/`:

- **`h3_attention_maximum_coherence.json`** — three reference images, preset `maximum_coherence`
- **`h3_attention_single_character.json`** — one reference image, preset `identity_preservation`,
  lighter strengths (useful to tell identity problems from interaction problems)

Both are generated by `tools/generate_workflows.py`; edit the values there and regenerate rather
than editing the JSON by hand (see [Editing the templates](#editing-the-templates)).

### Workflow Structure

The canvas is split into numbered groups, left to right:

| Group                                | Nodes                                                                                       |
| ------------------------------------ | ------------------------------------------------------------------------------------------- |
| 1 · Models                           | Load Diffusion Model, CLIP loader, video VAE, audio VAE                                     |
| 2 · LoRA + speed patches             | Power Lora Loader (turbo LoRA) → Spectrum → Sage attention → preview override               |
| 3 · H3 Attention                     | H3 Attention Settings → H3 Attention Controller                                             |
| 4 · Inputs (yellow)                  | reference images `<Picture N>`, resolution, duration → frames, MiniMax H3 Reference To Video |
| 5 · Steps & seed                     | BasicScheduler (total steps), SplitSigmas (steps of pass 1), seed                           |
| 6 · Pass 1 · H3-controlled           | BasicGuider + `res_multistep` on the controlled model, high sigmas                          |
| 7 · Latent upscale ×1.5              | separate audio/video latent → 3D latent upscaler (video) → concat                           |
| 8 · Pass 2 · refine on plain model   | BasicGuider + `euler` on the LoRA model, low sigmas                                         |
| 9 · Output                           | decode video and audio → CreateVideo → SaveVideo                                            |

Defaults: 0.5 MP 16:9 → 960×544 in pass 1 and 1440×816 after the ×1.5 upscale; 5 s at 24 fps →
124 frames (the length is rounded up to the next 17·k + 5); 8 steps (beta) split 6 + 2; seed 42.

Pass 2 runs on the plain LoRA model on purpose: on the H3 model it would restart the phase schedule
on an almost finished video and ghost the references. Group 4 is the one to edit (images, prompt,
size, duration); in the prompt, `<Picture 1>`, `<Picture 2>`, ... are the reference images in input
order.

### Required Custom Nodes

| Pack                                                                                         | Nodes used                                   |
| -------------------------------------------------------------------------------------------- | -------------------------------------------- |
| [rgthree-comfy](https://github.com/rgthree/rgthree-comfy)                                    | Power Lora Loader                            |
| [ComfyUI-Spectrum-MiniMax-H3](https://github.com/xmarre/ComfyUI-Spectrum-MiniMax-H3)         | SpectrumApplyMiniMaxH3                       |
| [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes)                                  | Patch Sage Attention KJ, Model Preview Override |
| [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) | MinimaxH3LatentUpscaler3D          |

Everything else is ComfyUI core (MiniMax H3 support, `ResolutionSelector`, `ComfyMathExpression`,
`SplitSigmas`, LTXV audio/video latent nodes).

### Required Models

| File                                                          | Source                                                                                                    | Destination                     |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------- |
| `Minimax-h3_Singularity_ref2va_v2_Pruned_w4a8.safetensors`    | [Abiray/Minimax-h3-Singularity-V2-Pruned](https://huggingface.co/Abiray/Minimax-h3-Singularity-V2-Pruned) | `models/diffusion_models/`      |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`                | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`text_encoders/`)                    | `models/text_encoders/`         |
| `minimax_h3_video_vae_fp16.safetensors`                       | Comfy-Org/MiniMax-H3 (`vae/`)                                                                             | `models/vae/`                   |
| `minimax_h3_audio_vae_fp32.safetensors`                       | Comfy-Org/MiniMax-H3 (`vae/`)                                                                             | `models/vae/`                   |
| `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors`  | Comfy-Org/MiniMax-H3 (turbo LoRA by lightx2v / ModelTC)                                                   | `models/loras/`                 |
| `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`      | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)     | `models/latent_upscale_models/` |

The diffusion model is the Singularity V2 community fine-tune (pruned, W4A8), loaded with the core
**Load Diffusion Model** node. Any MiniMax H3 ref2va diffusion model works: e.g. the official
`minimax_h3_ref2va_pruned_int8_convrot.safetensors` from Comfy-Org/MiniMax-H3 (guide:
[ComfyUI MiniMax H3 tutorial](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)); change
the file name in group 1 or `UNET_NAME` in the generator.

### Editing the Templates

`tools/generate_workflows.py` is the single source of the two JSON files: model names, resolution,
duration, steps, upscale factor, prompts and H3 settings are constants at its top.

```bash
python tools/generate_workflows.py          # rewrite example_workflows/*.json
python tools/generate_workflows.py --check  # exit 1 if the JSON is out of date (also a test)
```

### Workflow Templates (ComfyUI)

Both workflows appear in ComfyUI's **Workflow → Browse Workflow Templates** (Plantillas) browser, under the `h3-attention` category, because ComfyUI indexes the canonical `example_workflows/` folder of every custom node pack.

For a template to **open** (not just appear), two conditions must hold:

1. The pack loads without errors at ComfyUI startup (watch the console for `h3-attention` import errors).
2. **Fully restart ComfyUI after `git pull`** — the template file routes are registered only once, at startup.

Verify the endpoint:

```bash
# 1. Index must list the pack:
curl -s http://127.0.0.1:8188/api/workflow_templates
# -> {"h3-attention":["h3_attention_maximum_coherence","h3_attention_single_character"], ...}

# 2. Template file must be served (expect 200, not 404):
curl -s -o /dev/null -w "%{http_code}\n" \
  http://127.0.0.1:8188/api/workflow_templates/h3-attention/h3_attention_single_character.json
```

If step 2 returns `404`, the pack did not load — fix the startup error first (the index lists files on disk even when the pack fails to load, so templates can "appear" while clicking silently does nothing). If both return OK but a click still does nothing, check the browser DevTools (F12) → Network/Console for the failing request.

## Control Mechanisms

| Parameter            | Range   | Default | Description                                                          |
| -------------------- | ------- | ------- | -------------------------------------------------------------------- |
| `reference_strength` | 0.0–1.0 | 0.0     | Boost attention from reference tokens to target generation           |
| `identity_lock`      | 0.0–1.0 | 0.0     | Preserve identity consistency between reference and generated frames |
| `prompt_adherence`   | 0.0–1.0 | 0.0     | Strengthen attention from text tokens to generated content           |
| `temporal_lock`      | 0.0–1.0 | 0.0     | Enforce temporal consistency across generated frames                 |
| `subject_separation` | 0.0–1.0 | 0.0     | Reduce cross-attention between different subject references          |
| `audio_strength`     | 0.0–1.0 | 0.0     | Boost audio-video cross-modal attention                              |
| `adaptive_mode`      | bool    | False   | Automatically adjust parameters based on attention metrics           |

Each mechanism can be independently enabled/disabled by setting its strength to 0.0.
`reference_boost_mode` (Settings node) picks how the reference boost applies: `additive` adds the
strength to the attention logits of reference tokens, `multiplicative` multiplies their attention
probability by (1 + strength) before renormalization.

## Architecture

### Native ComfyUI Path

`install_comfyui(model, controller)` clones the `ModelPatcher` and sets
`transformer_options["patches_replace"]["dit"][("double_block", i)]` for every block of the native
MiniMax H3 model (`comfy/ldm/minimax`). Per block call:

1. On block 0 the current step is recovered from `sigmas` / `sample_sigmas` and the phase schedule
   (and adaptive mode) updates the strengths.
2. If some strength is non-zero (or adaptive mode is on) and the packed sequence is at most
   `MAX_CONTROLLED_SEQ` (65536) tokens, the block gets a controlled attention: dense SDPA over query
   chunks (1024 rows, halved on error down to 128, then the native attention as a last resort) whose
   logits receive the bias of `NativeBiasPlanner`. The planner reads the segments of the
   model's packed layout (text, reference images/audio, audio, video) and the position ids.
3. Otherwise the block runs whatever attention the previous patch (or the model) provides.

An existing patch for the same block is wrapped, not replaced, and re-installing unwraps the old
wrapper first (no nesting). `ON_PREPARE_STATE` re-installs the patches before sampling and
`ON_PRE_RUN` resets the controller to the configured strengths before each run. A model without
`.blocks` is returned unchanged.

### Acceleration

| Method                              | With control active                                                         |
| ----------------------------------- | --------------------------------------------------------------------------- |
| **LoRA**                            | ✅ weights are patched before attention                                     |
| **Spectrum** (step forecasting)     | ✅ forecast steps skip the model; computed steps are controlled             |
| **Sage / Flash attention**          | ⚠️ controlled blocks use chunked SDPA with the bias; Sage runs when inactive |
| **BlockSparseAttention**            | ❌ overridden while active, and wrapped by the controller it trips Spectrum's preflight (`flow_wrapper_unreviewed`), which then computes every step; the workflows leave it out |

### Diffusers Path

`controller.install(transformer, scheduler=pipe.scheduler)` wraps every block's `attn.processor` in
an `H3ControlledAttnProcessor` and adds a forward pre-hook to the transformer. Per forward:

1. The hook rebuilds the segments from `token_tags`, `position_ids` and `text_indices`
   (`h3_attention/layout.py`): text, one block per image/video reference (or fl2va keyframe),
   reference audio, target audio and target video.
2. The step is the position of the target rows' timestep in `scheduler.timesteps`, and every
   pipeline call (`set_timesteps`) starts a run from the configured strengths. Without a scheduler
   the forwards are counted; pass `num_inference_steps=` so a phase schedule knows the run length.
3. With control active, each block runs the chunked SDPA with the `NativeBiasPlanner` bias, as in
   ComfyUI. Otherwise (control inactive, an attention mask, a sequence longer than `max_seq`, an
   unrecognized layout, or a sharded sequence under context parallelism) the wrapped processor runs
   unchanged, so `set_attention_backend()` keeps working for those calls.

`uninstall()` (or leaving `with controller.patch(...)`) restores the processors and removes the
hook; installing again does not nest wrappers. `install_controller_on_model(pipe, ...)` picks
`pipe.transformer_ref` (Ref2VA) when it is loaded, otherwise `pipe.transformer`, together with
`pipe.scheduler`.

## Presets

### Config Presets (`PRESETS`)

```python
PRESETS = {
    "disabled": AttentionControlConfig(),
    "reference_only": ...,           # Boost reference attention
    "identity_preservation": ...,    # Focus on identity consistency
    "prompt_adherence": ...,         # Strengthen prompt following
    "temporal_consistency": ...,     # Smooth temporal transitions
    "multi_subject": ...,            # Multiple character separation
    "audio_sync": ...,               # Audio-video synchronization
    "adaptive_balanced": ...,        # Adaptive with moderate settings
    "maximum_coherence": ...,        # All mechanisms active
    "debug": ...,                    # Debug-friendly settings
}
```

### Schedule Presets (`SCHEDULE_PRESETS`)

```python
SCHEDULE_PRESETS = {
    "disabled": AttentionSchedule(phases={}),
    "reference_heavy_early": ...,    # Early: ref+prompt, Late: temporal
    "identity_focused": ...,         # Identity throughout
    "temporal_coherence": ...,       # Progressive temporal locking
    "prompt_adherence": ...,         # Prompt-heavy early
    "balanced": ...,                 # Balanced three-phase
}
```

A schedule's phase values replace the six strengths of the configuration (missing keys count as
0); `disabled` (or `none` in the node) keeps the configured strengths for the whole run.

### Python API

```python
from h3_attention import PRESETS, SCHEDULE_PRESETS, H3AttentionController, install_comfyui

config = PRESETS["identity_preservation"].copy()
config.reference_strength = 0.3  # override single values

controller = H3AttentionController(config=config, schedule=SCHEDULE_PRESETS["balanced"])
patched_model, installed = install_comfyui(model, controller)  # model: ComfyUI ModelPatcher
```

Diffusers:

```python
import torch
from diffusers import ModularPipeline
from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
from h3_attention import SCHEDULE_PRESETS, install_controller_on_model

pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-H3", workflow="ref2va")
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")

controller = install_controller_on_model(
    pipe, preset="identity_preservation", schedule=SCHEDULE_PRESETS["balanced"]
)
videos = pipe(
    prompt="The person from the reference walks through a garden",
    references=[MiniMaxH3ImageReference.from_file("ref.png")],
    num_inference_steps=30,
    output="videos",
)
controller.uninstall()
```

## Metrics & Debugging

With `debug_attention` or `adaptive_mode` enabled, both paths sample metrics once per step
(block 0, 32 video query rows). The Debug node prints them as

```
[H3-Attention] step=  3 layer= 0 ref_aff=… prompt_aff=… temp_aff=… bias=…
```

- `reference_affinity` — mean attention from video to reference tokens
- `prompt_affinity` — mean attention from video to text tokens
- `temporal_affinity` — mean attention between nearby frames
- `applied_bias_mean/max` — magnitude of the injected bias

```python
controller.get_metrics_summary()   # steps_recorded, avg_*_affinity, avg_applied_bias, ...
debug_node.get_metrics_history()   # per-step dicts of the current/last run
debug_node.save_metrics("my_metrics.json")
```

## Testing

```bash
pytest                    # everything that runs without a GPU (workflows, native path, nodes, ...)
pytest --run-slow         # + end-to-end Diffusers tests: CUDA and the weights (H3_MODEL_PATH)
python tools/generate_workflows.py --check
```

Tests that need diffusers are skipped when it is not installed.

## Benchmarking

`examples/benchmark.py` runs a Ref2VA pipeline without control and with each preset (phase schedule
`balanced` by default), and reports the generation time and the attention metrics of every
configuration. Visual quality is not scored.

```bash
python examples/benchmark.py \
    --model-path MiniMaxAI/MiniMax-H3 \
    --prompt "Three characters dance duranguense together" \
    --reference-dir ./refs \
    --configs baseline reference_only identity_preservation maximum_coherence \
    --runs 3 \
    --output results.json
```

## Limitations & Risks

| Limitation                                    | Notes                                                                    |
| --------------------------------------------- | ------------------------------------------------------------------------ |
| **Speed**                                     | Controlled blocks run chunked SDPA with a bias instead of Sage/sparse kernels |
| **Long sequences are not controlled**         | Above `MAX_CONTROLLED_SEQ` the block falls back to the normal attention (logged once) |
| **Diffusers path not yet run on real weights** | Checked on a small random model against explicit biased attention; `pytest --run-slow` runs it end to end |
| **Reference blocks are inferred (Diffusers)**  | A video reference followed by a reference of the same frame size counts as one block |
| **Schedules replace the configured strengths** | Use schedule `none` to keep the Settings values                         |
| **Subject separation is heuristic**           | Penalizes attention between reference blocks; no segmentation            |
| **Adaptive mode is heuristic**                | Not a learned controller; may oscillate                                  |

## Degradation Risks

- **Over-boosting references** → Hallucinated reference artifacts, reduced creativity
- **Excessive identity lock** → Frozen poses, lack of natural movement
- **Strong temporal lock** → Over-smoothed motion, loss of dynamics
- **Aggressive subject separation** → Spatial separation artifacts

Start with conservative values (0.1–0.3) and increase gradually.

## Project Structure

```
h3-attention/
├── __init__.py              # ComfyUI entry point (node maps)
├── h3_attention/
│   ├── __init__.py          # Public API
│   ├── config.py            # AttentionControlConfig, PRESETS
│   ├── controller.py        # H3AttentionController
│   ├── native.py            # ComfyUI block patches, NativeBiasPlanner
│   ├── comfyui.py           # install helpers
│   ├── layout.py            # segments of a Diffusers packed sequence
│   ├── scheduler.py         # AttentionSchedule, PhaseConfig, SCHEDULE_PRESETS
│   ├── metrics.py           # AttentionMetrics and metric functions
│   └── processor.py         # Diffusers attention processor
├── comfyui_nodes/           # Controller, Settings and Debug nodes
├── example_workflows/       # generated ComfyUI templates
├── tools/
│   └── generate_workflows.py
├── tests/
├── examples/
│   └── benchmark.py
└── pyproject.toml
```

## Requirements

- Python ≥ 3.10, PyTorch ≥ 2.4 with CUDA
- ComfyUI with native MiniMax H3 support (for the nodes and workflows)
- Optional: Diffusers ≥ 0.41 (MiniMax H3 modules) for the Diffusers path

## License

Apache-2.0 — Compatible with MiniMax H3 and Diffusers licenses.

## Citation

If you use this in research, please cite:

```bibtex
@software{h3_attention,
  title = {h3-attention: Attention Control for MiniMax H3},
  author = {miguelgerardodlrm},
  year = {2026},
  url = {https://github.com/miguelgerardodlrm/h3-attention}
}
```

## Acknowledgments

- MiniMax AI for releasing H3
- Hugging Face Diffusers team for Modular Pipeline integration
- ComfyUI community for native H3 nodes
- HyperFlow-Sol for Sol-attn implementation
- SageAttention authors for efficient attention kernels

## Support

If you enjoy using `h3-attention`, you can support its development with a coffee ☕ — it keeps the experiments, workflows, and fixes coming. It's completely optional; just using the project already means a lot. ¡Gracias de antemano!

<a href="https://ko-fi.com/miguelgerardodlrm"><img src="https://cdn.ko-fi.com/cdn/kofibtn.svg" height="46" alt="Buy Me a Coffee at Ko-fi"></a>
