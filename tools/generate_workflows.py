#!/usr/bin/env python3
"""Generate the h3-attention example workflows: the single source of truth.

Do not edit ``example_workflows/*.json`` by hand or re-save them from ComfyUI.
Change this file, then run::

    python tools/generate_workflows.py           # rewrite both templates
    python tools/generate_workflows.py --check   # exit 1 if the JSON is stale

``tests/test_workflows.py`` fails when the committed JSON drifts from this output.

Both templates share one graph. ``TEMPLATES`` holds only what differs between
them: reference images, prompt, H3 Settings values and the output prefix.

Graph, as laid out on the canvas (numbered groups, read left to right)::

    1 Models ─► 2 LoRA + speed ─► 3 H3 Attention ──────────► 6 Pass 1 (H3 model, high sigmas)
                  │ (plain LoRA model)                               │ x0
    4 Inputs ─► conditioning + latent ─► 6 / 8                       ▼
    5 Steps & seed: BasicScheduler ─► SplitSigmas      7 Upscale ×1.5 (video latent only)
                                                                     ▼
                  └────────────────────────────────────► 8 Pass 2 (plain model, low sigmas)
                                                                     ▼
                                                                9 Output

Pass 2 deliberately skips the H3 controller (and Spectrum): the controller
derives its phase from the sigmas it receives, so on the low half of
SplitSigmas it would restart at the "early" phase and bleed the references
into the refinement as ghosting.

Serialization: LiteGraph workflow format 0.4. Links are 6-element lists
``[id, src_id, src_slot, tgt_id, tgt_slot, type]``; outputs carry ``links``
(``null`` when unused) and inputs carry ``link``.

Node and widget schemas follow ComfyUI core plus these packs:
kijai/ComfyUI-KJNodes (PathchSageAttentionKJ, ModelPreviewOverrideKJ),
xmarre/ComfyUI-Spectrum-MiniMax-H3 (SpectrumApplyMiniMaxH3),
rgthree/rgthree-comfy (Power Lora Loader),
LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (MinimaxH3LatentUpscaler3D)
and this repository (H3AttentionSettings, H3AttentionController).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "example_workflows"

# ---- model files (names as ComfyUI lists them) -----------------------------
UNET_NAME = "Minimax-h3_Singularity_ref2va_v2_Pruned_w4a8.safetensors"
CLIP_NAME = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
TURBO_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"

# ---- generation settings shared by both templates ---------------------------
FPS = 24
DURATION_S = 5
# Seconds -> frames, rounded up to the next 17k + 5 count (5, 22, ..., 124).
FRAMES_EXPR = f"max(5, round(a * {FPS})) + (5 - (max(5, round(a * {FPS})) % 17)) % 17"
RESOLUTION = ["16:9 (Widescreen)", 0.5, 32]  # aspect, megapixels, multiple -> 960x544
WIDTH, HEIGHT, FRAMES = 960, 544, 124  # what RESOLUTION / FRAMES_EXPR produce
TOTAL_STEPS = 8  # BasicScheduler: beta schedule over both passes
PASS1_STEPS = 6  # SplitSigmas: steps [0, 6) run on the H3 model, the rest in pass 2
UPSCALE = 1.5
SEED = 42

SPECTRUM_W = [True, 0.5, 1, 0.1, 2, 0.75, 1, 1, 8, True, "system_ram"]
SAGE_W = ["auto", False]
PREVIEW_W = [1024, 80, True, 1, 12, "none"]
UPSCALER_W = [UPSCALER, "scale by multiplier", UPSCALE, 32, True, True, "cuda", "fp16"]
CONTROLLER_W = ["custom", "balanced"]  # preset, schedule

# Widget order of H3AttentionSettings (checked against the node by the tests).
SETTINGS_ORDER = (
    "preset",
    "reference_strength",
    "reference_boost_mode",
    "identity_lock",
    "identity_temporal_decay",
    "identity_spatial_scope",
    "prompt_adherence",
    "temporal_lock",
    "temporal_window",
    "temporal_mode",
    "subject_separation",
    "min_subject_distance",
    "audio_strength",
    "audio_video_sync",
    "adaptive_mode",
    "adaptive_threshold",
    "adaptive_learning_rate",
    "debug_attention",
    "debug_log_interval",
)
SETTINGS_BASE = {
    "reference_boost_mode": "additive",
    "identity_temporal_decay": 0.97,
    "identity_spatial_scope": "global",
    "temporal_mode": "smooth",
    "audio_video_sync": True,
    "adaptive_mode": False,
    "adaptive_threshold": 0.4,
    "adaptive_learning_rate": 0.08,
    "debug_attention": False,
    "debug_log_interval": 10,
}

MIKHAEL = (
    "<Picture 1> is Mikhael, tall male with silver hair, black tactical vest, "
    "dark cargo pants, combat boots.\n"
)
TEMPLATES = {
    "maximum_coherence": {
        "out_name": "h3_attention_maximum_coherence.json",
        "save_prefix": "video/h3_attention_test",
        "ref_images": ["refs/mikhael_ref.png", "refs/kingpin_ref.png", "refs/vesper_ref.png"],
        "settings": {
            **SETTINGS_BASE,
            "preset": "maximum_coherence",
            "reference_strength": 0.4,
            "identity_lock": 0.5,
            "prompt_adherence": 0.3,
            "temporal_lock": 0.35,
            "temporal_window": 7,
            "subject_separation": 0.3,
            "min_subject_distance": 0.4,
            "audio_strength": 0.2,
        },
        "prompt": (
            "subject_definitions:\n"
            + MIKHAEL
            + "<Picture 2> is Kingpin, massive bald male in white suit, gold accessories, cane.\n"
            "<Picture 3> is Vesper, athletic female with red hair in ponytail, leather jacket, "
            "jeans.\n"
            "\n"
            "summary:\n"
            "Three characters dance duranguense together in a cantina. Mikhael leads with "
            "precise footwork, Kingpin moves with surprising grace despite size, Vesper spins "
            "between them. All maintain exact clothing and identity from references. Camera "
            "circles the trio at eye level. Energetic norteno music with accordion and bajo sexto."
        ),
    },
    "single_character": {
        "out_name": "h3_attention_single_character.json",
        "save_prefix": "video/h3_attention_single_char",
        "ref_images": ["refs/mikhael_ref.png"],
        "settings": {
            **SETTINGS_BASE,
            "preset": "identity_preservation",
            "reference_strength": 0.25,
            "identity_lock": 0.5,
            "prompt_adherence": 0.2,
            "temporal_lock": 0.25,
            "temporal_window": 5,
            "subject_separation": 0.1,
            "min_subject_distance": 0.3,
            "audio_strength": 0.15,
        },
        "prompt": (
            "subject_definitions:\n" + MIKHAEL + "\n"
            "summary:\n"
            "Mikhael performs a solo duranguense dance in a cantina. Precise footwork, "
            "confident posture, silver hair catching the light. Camera circles at eye level. "
            "Energetic norteno music with accordion and bajo sexto."
        ),
    },
}

NOTE = """\
### h3-attention template

**Edit:** the yellow group (reference images, prompt, size, duration) and the seed.
`<Picture 1>`, `<Picture 2>`, ... in the prompt are the reference images in input order.

**Flow:** pass 1 runs on the H3-controlled model (high sigmas), the video latent is
upscaled ×1.5, pass 2 refines on the plain LoRA model (low sigmas).
Keep pass 2 off the H3 model: it would restart the phase schedule and ghost the references.

**Steps:** `BasicScheduler` = total steps, `SplitSigmas` = steps of pass 1.

**Strengths:** with schedule `balanced` the six strength sliders of the Settings node are
replaced per phase; choose schedule `none` to apply them as set.
"""

# ---- canvas layout -----------------------------------------------------------
TITLE_H = 30  # LiteGraph node title bar, drawn above node["pos"]
GROUP_HEADER = 44  # group title band
GROUP_PAD = 20
NODE_GAP = 40  # horizontal gap between nodes of one group
ROW_GAP = 50  # vertical gap between stacked nodes (covers the next title bar)
GROUP_GAP = 2 * GROUP_PAD + 40  # horizontal gap between nodes of adjacent groups

BLUE, PALE_BLUE, PURPLE, YELLOW = "#88A", "#3f789e", "#a1309b", "#b58b2a"
CYAN, GREEN, BROWN, GREY = "#8AA", "#8A8", "#b06634", "#444"
INPUT_COLOR = {"color": "#322", "bgcolor": "#533"}  # user-facing inputs


def compatible(out_type: str, in_type: str) -> bool:
    """ComfyUI socket compatibility: equal, wildcard, or one of a type list."""
    if out_type == in_type or "*" in (out_type, in_type):
        return True
    return out_type in {t.strip() for t in in_type.split(",")}


def sock(name, type_, shape=None, **extra):
    s = {"name": name, "type": type_}
    if shape is not None:
        s["shape"] = shape
    s.update(extra)
    return s


def widget_sock(name, type_):
    """An input that drives a widget (``widget`` marker, value from the link)."""
    return {"name": name, "type": type_, "widget": {"name": name}}


class Column:
    """Stacks nodes top-down at a fixed x."""

    def __init__(self, x: int, y: int) -> None:
        self.x, self.y = x, y

    def place(self, size) -> tuple[int, int]:
        pos = (self.x, self.y)
        self.y += size[1] + ROW_GAP
        return pos


class Graph:
    """One workflow: nodes, 6-element links and groups."""

    def __init__(self) -> None:
        self.nodes: list[dict] = []
        self.links: list[list] = []
        self.groups: list[dict] = []
        self._by_id: dict[int, dict] = {}

    # -- construction ----------------------------------------------------------

    def node(self, type_, at, size, inputs=(), outputs=(), widgets=(), title=None, **extra):
        pos = at.place(size) if isinstance(at, Column) else at
        nid = len(self.nodes) + 1
        node = {
            "id": nid,
            "type": type_,
            "pos": list(pos),
            "size": list(size),
            "flags": {},
            "order": 0,
            "mode": 0,
            "inputs": [dict(i, link=None) for i in inputs],
            "outputs": [dict(o, links=None) for o in outputs],
            "properties": extra.pop("properties", {"Node name for S&R": type_}),
            "widgets_values": list(widgets),
        }
        if title:
            node["title"] = title
        node.update(extra)
        self.nodes.append(node)
        self._by_id[nid] = node
        return nid

    def link(self, src, src_slot, tgt, tgt_slot, type_):
        lid = len(self.links) + 1
        self.links.append([lid, src, src_slot, tgt, tgt_slot, type_])
        return lid

    def group(self, title, members, color):
        x0 = min(self._by_id[m]["pos"][0] for m in members) - GROUP_PAD
        y0 = min(self._by_id[m]["pos"][1] for m in members) - TITLE_H - GROUP_HEADER
        x1 = max(self.right(m) for m in members) + GROUP_PAD
        y1 = max(self.bottom(m) for m in members) + GROUP_PAD
        self.groups.append(
            {
                "id": len(self.groups) + 1,
                "title": title,
                "bounding": [x0, y0, x1 - x0, y1 - y0],
                "color": color,
                "font_size": 24,
                "flags": {},
            }
        )

    def right(self, *ids) -> int:
        return max(self._by_id[i]["pos"][0] + self._by_id[i]["size"][0] for i in ids)

    def bottom(self, *ids) -> int:
        return max(self._by_id[i]["pos"][1] + self._by_id[i]["size"][1] for i in ids)

    # -- serialization ---------------------------------------------------------

    def _resolve(self) -> None:
        for lid, src, ss, tgt, ts, type_ in self.links:
            out = self._by_id[src]["outputs"][ss]
            inp = self._by_id[tgt]["inputs"][ts]
            assert compatible(out["type"], type_) and compatible(type_, inp["type"]), (
                f"link {lid}: type mismatch {out['type']} / {type_} / {inp['type']}"
            )
            assert inp["link"] is None, f"link {lid}: input already connected"
            out["links"] = (out["links"] or []) + [lid]
            inp["link"] = lid

    def _orders(self) -> None:
        # Kahn topological sort, stable by node id.
        indeg = {n["id"]: 0 for n in self.nodes}
        adj: dict[int, list[int]] = {n["id"]: [] for n in self.nodes}
        for _, src, _, tgt, _, _ in self.links:
            adj[src].append(tgt)
            indeg[tgt] += 1
        ready = sorted(i for i, d in indeg.items() if d == 0)
        order = 0
        while ready:
            nid = ready.pop(0)
            self._by_id[nid]["order"] = order
            order += 1
            for nxt in adj[nid]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort()
        assert order == len(self.nodes), "graph has a cycle"

    def _check_layout(self) -> None:
        def rect(n):  # node body plus its title bar
            (x, y), (w, h) = n["pos"], n["size"]
            return x, y - TITLE_H, x + w, y + h

        def overlap(a, b):
            return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

        rects = [(n["id"], rect(n)) for n in self.nodes]
        for i, (ida, ra) in enumerate(rects):
            for idb, rb in rects[i + 1 :]:
                assert not overlap(ra, rb), f"nodes {ida} and {idb} overlap"
        boxes = [
            (g["title"], (g["bounding"][0], g["bounding"][1],
                          g["bounding"][0] + g["bounding"][2],
                          g["bounding"][1] + g["bounding"][3]))
            for g in self.groups
        ]  # fmt: skip
        for i, (ta, ba) in enumerate(boxes):
            for tb, bb in boxes[i + 1 :]:
                assert not overlap(ba, bb), f"groups {ta!r} and {tb!r} overlap"

    def render(self, slug: str) -> dict:
        self._resolve()
        self._orders()
        self._check_layout()
        return {
            "id": slug,
            "revision": 0,
            "last_node_id": len(self.nodes),
            "last_link_id": len(self.links),
            "nodes": self.nodes,
            "links": self.links,
            "groups": self.groups,
            "config": {},
            "extra": {"ds": {"scale": 0.4, "offset": [60, 120]}},
            "version": 0.4,
        }


def build(kind: str) -> dict:
    t = TEMPLATES[kind]
    g = Graph()

    # ---- band 1: model chain ---------------------------------------------------
    col = Column(0, 0)
    unet = g.node(
        "UNETLoader",
        col,
        (340, 90),
        outputs=[sock("MODEL", "MODEL")],
        widgets=[UNET_NAME, "default"],
    )
    clip = g.node(
        "CLIPLoader",
        col,
        (340, 110),
        outputs=[sock("CLIP", "CLIP")],
        widgets=[CLIP_NAME, "minimax", "default"],
    )
    vae_v = g.node(
        "VAELoader",
        col,
        (340, 60),
        outputs=[sock("VAE", "VAE")],
        widgets=[VIDEO_VAE],
        title="Video VAE",
    )
    vae_a = g.node(
        "VAELoader",
        col,
        (340, 60),
        outputs=[sock("VAE", "VAE")],
        widgets=[AUDIO_VAE],
        title="Audio VAE",
    )
    models = [unet, clip, vae_v, vae_a]

    x = g.right(*models) + GROUP_GAP
    lora = g.node(
        "Power Lora Loader (rgthree)",
        (x, 0),
        (480, 150),
        inputs=[sock("model", "MODEL", dir=3), sock("clip", "CLIP", dir=3)],
        outputs=[sock("MODEL", "MODEL", 3, dir=4), sock("CLIP", "CLIP", 3, dir=4)],
        widgets=[
            {},
            {"type": "PowerLoraLoaderHeaderWidget"},
            {"on": True, "lora": TURBO_LORA, "strength": 1, "strengthTwo": None},
            {},
            "",
        ],
        properties={"Show Strengths": "Single Strength", "Match": ""},
    )
    spectrum = g.node(
        "SpectrumApplyMiniMaxH3",
        (g.right(lora) + NODE_GAP, 0),
        (340, 310),
        inputs=[sock("model", "MODEL")],
        outputs=[sock("MODEL", "MODEL")],
        widgets=SPECTRUM_W,
    )
    sage = g.node(
        "PathchSageAttentionKJ",
        (g.right(spectrum) + NODE_GAP, 0),
        (340, 90),
        inputs=[sock("model", "MODEL")],
        outputs=[sock("MODEL", "MODEL")],
        widgets=SAGE_W,
    )
    preview = g.node(
        "ModelPreviewOverrideKJ",
        (g.right(sage) + NODE_GAP, 0),
        (340, 230),
        inputs=[sock("model", "MODEL"), sock("vae", "VAE", 7), sock("audio_vae", "VAE", 7)],
        outputs=[sock("MODEL", "MODEL")],
        widgets=PREVIEW_W,
    )
    patches = [lora, spectrum, sage, preview]

    x = g.right(*patches) + GROUP_GAP
    settings = g.node(
        "H3AttentionSettings",
        (x, 0),
        (360, 500),
        outputs=[sock("settings", "H3_ATTENTION_SETTINGS")],
        widgets=[t["settings"][k] for k in SETTINGS_ORDER],
    )
    controller = g.node(
        "H3AttentionController",
        (g.right(settings) + NODE_GAP, 0),
        (340, 130),
        inputs=[
            sock("model", "MODEL"),
            sock("settings", "H3_ATTENTION_SETTINGS"),
            sock("debug_node", "H3_ATTENTION_DEBUG"),
        ],
        outputs=[sock("model", "MODEL"), sock("controller", "H3_ATTENTION_CONTROLLER")],
        widgets=CONTROLLER_W,
    )
    h3 = [settings, controller]

    band1 = models + patches + h3
    y2 = g.bottom(*band1) + 2 * GROUP_PAD + 40 + GROUP_HEADER + TITLE_H

    # ---- band 2: generation ----------------------------------------------------
    col = Column(0, y2)
    refs = [
        g.node(
            "LoadImage",
            col,
            (340, 300),
            outputs=[sock("IMAGE", "IMAGE"), sock("MASK", "MASK")],
            widgets=[fname, "image"],
            title=f"<Picture {i + 1}>",
        )
        for i, fname in enumerate(t["ref_images"])
    ]
    col = Column(g.right(*refs) + NODE_GAP, y2)
    resolution = g.node(
        "ResolutionSelector",
        col,
        (320, 130),
        outputs=[sock("width", "INT"), sock("height", "INT")],
        widgets=RESOLUTION,
        title="Resolution Selector (Size)",
        showAdvanced=False,
        **INPUT_COLOR,
    )
    duration = g.node(
        "PrimitiveFloat",
        col,
        (320, 60),
        outputs=[sock("FLOAT", "FLOAT")],
        widgets=[DURATION_S],
        title="Float (Duration seconds)",
        **INPUT_COLOR,
    )
    frames = g.node(
        "ComfyMathExpression",
        col,
        (320, 140),
        inputs=[
            sock("values.a", "FLOAT,INT,BOOLEAN", label="a"),
            sock("values.b", "FLOAT,INT,BOOLEAN", 7, label="b"),
        ],
        outputs=[sock("FLOAT", "FLOAT"), sock("INT", "INT"), sock("BOOL", "BOOLEAN")],
        widgets=[FRAMES_EXPR],
        title=f"Seconds → frames ({FPS} fps)",
    )
    col = Column(g.right(resolution, duration, frames) + NODE_GAP, y2)
    ref_inputs = [sock("clip", "CLIP"), sock("vae", "VAE", 7), sock("audio_vae", "VAE", 7)]
    ref_inputs += [
        sock(f"ref_images.ref_image_{i}", "IMAGE", 7, label=f"ref_image_{i}")
        for i in range(len(refs))
    ]
    ref_inputs += [widget_sock("width", "INT"), widget_sock("height", "INT")]
    ref_inputs += [widget_sock("length", "INT")]
    ref2v = g.node(
        "MiniMaxH3ReferenceToVideo",
        col,
        (420, 440),
        inputs=ref_inputs,
        outputs=[sock("CONDITIONING", "CONDITIONING"), sock("LATENT", "LATENT")],
        widgets=[t["prompt"], WIDTH, HEIGHT, FRAMES, "match"],
    )
    note = g.node(
        "MarkdownNote", col, (420, 330), widgets=[NOTE], properties={}, color="#432", bgcolor="#653"
    )
    inputs = [*refs, resolution, duration, frames, ref2v, note]

    col = Column(g.right(*inputs) + GROUP_GAP, y2)
    sched = g.node(
        "BasicScheduler",
        col,
        (320, 110),
        inputs=[sock("model", "MODEL")],
        outputs=[sock("SIGMAS", "SIGMAS")],
        widgets=["beta", TOTAL_STEPS, 1.0],
        title="Total steps",
    )
    split = g.node(
        "SplitSigmas",
        col,
        (320, 82),
        inputs=[sock("sigmas", "SIGMAS")],
        outputs=[sock("high_sigmas", "SIGMAS"), sock("low_sigmas", "SIGMAS")],
        widgets=[PASS1_STEPS],
        title="Pass 1 steps (split)",
    )
    noise = g.node(
        "RandomNoise",
        col,
        (320, 90),
        outputs=[sock("NOISE", "NOISE")],
        widgets=[SEED, "fixed"],
        title="Seed",
    )
    steps = [sched, split, noise]

    def sampler_pass(x, label, sampler_name):
        col = Column(x, y2)
        guider = g.node(
            "BasicGuider",
            col,
            (320, 60),
            inputs=[sock("model", "MODEL"), sock("conditioning", "CONDITIONING")],
            outputs=[sock("GUIDER", "GUIDER")],
            title=f"{label} guider",
        )
        select = g.node(
            "KSamplerSelect",
            col,
            (320, 60),
            outputs=[sock("SAMPLER", "SAMPLER")],
            widgets=[sampler_name],
            title=f"{label} sampler",
        )
        sca = g.node(
            "SamplerCustomAdvanced",
            (g.right(guider, select) + NODE_GAP, y2),
            (340, 280),
            inputs=[
                sock("noise", "NOISE"),
                sock("guider", "GUIDER"),
                sock("sampler", "SAMPLER"),
                sock("sigmas", "SIGMAS"),
                sock("latent_image", "LATENT"),
            ],
            outputs=[sock("output", "LATENT"), sock("denoised_output", "LATENT")],
            title=label,
        )
        return guider, select, sca

    guider1, select1, sca1 = sampler_pass(g.right(*steps) + GROUP_GAP, "Pass 1", "res_multistep")

    col = Column(g.right(guider1, select1, sca1) + GROUP_GAP, y2)
    separate = g.node(
        "LTXVSeparateAVLatent",
        col,
        (320, 60),
        inputs=[sock("av_latent", "LATENT")],
        outputs=[sock("video_latent", "LATENT"), sock("audio_latent", "LATENT")],
    )
    upscaler = g.node(
        "MinimaxH3LatentUpscaler3D",
        col,
        (400, 240),
        inputs=[sock("latent", "*")],
        outputs=[sock("latent", "*")],
        widgets=UPSCALER_W,
    )
    concat = g.node(
        "LTXVConcatAVLatent",
        col,
        (320, 60),
        inputs=[sock("video_latent", "LATENT"), sock("audio_latent", "LATENT")],
        outputs=[sock("latent", "LATENT")],
    )
    upscale = [separate, upscaler, concat]

    guider2, select2, sca2 = sampler_pass(g.right(*upscale) + GROUP_GAP, "Pass 2", "euler")

    col = Column(g.right(guider2, select2, sca2) + GROUP_GAP, y2)
    decode = g.node(
        "VAEDecode",
        col,
        (320, 60),
        inputs=[sock("samples", "LATENT"), sock("vae", "VAE")],
        outputs=[sock("IMAGE", "IMAGE")],
    )
    decode_a = g.node(
        "VAEDecodeAudio",
        col,
        (320, 60),
        inputs=[sock("samples", "LATENT"), sock("vae", "VAE")],
        outputs=[sock("AUDIO", "AUDIO")],
    )
    create = g.node(
        "CreateVideo",
        col,
        (320, 160),
        inputs=[sock("images", "IMAGE"), sock("audio", "AUDIO", 7)],
        outputs=[sock("VIDEO", "VIDEO")],
        widgets=[FPS, "auto", "sRGB", "none"],
    )
    save = g.node(
        "SaveVideo",
        (g.right(decode, decode_a, create) + NODE_GAP, y2),
        (360, 400),
        inputs=[sock("video", "VIDEO")],
        outputs=[sock("video", "VIDEO")],
        widgets=[t["save_prefix"], "auto", "auto", "auto"],
    )
    output = [decode, decode_a, create, save]

    # ---- groups ---------------------------------------------------------------
    g.group("1 · Models", models, PALE_BLUE)
    g.group("2 · LoRA + speed patches", patches, BLUE)
    g.group("3 · H3 Attention", h3, PURPLE)
    g.group("4 · Inputs", inputs, YELLOW)
    g.group("5 · Steps & seed", steps, CYAN)
    g.group("6 · Pass 1 · H3-controlled", [guider1, select1, sca1], GREEN)
    g.group(f"7 · Latent upscale ×{UPSCALE}", upscale, BROWN)
    g.group("8 · Pass 2 · refine on plain model", [guider2, select2, sca2], GREEN)
    g.group("9 · Output", output, GREY)

    # ---- links ----------------------------------------------------------------
    # model chain: UNET -> LoRA -> Spectrum -> Sage -> preview -> H3
    g.link(unet, 0, lora, 0, "MODEL")
    g.link(lora, 0, spectrum, 0, "MODEL")
    g.link(spectrum, 0, sage, 0, "MODEL")
    g.link(sage, 0, preview, 0, "MODEL")
    g.link(vae_v, 0, preview, 1, "VAE")
    g.link(preview, 0, controller, 0, "MODEL")
    g.link(settings, 0, controller, 1, "H3_ATTENTION_SETTINGS")

    # conditioning + empty AV latent
    g.link(clip, 0, ref2v, 0, "CLIP")
    g.link(vae_v, 0, ref2v, 1, "VAE")
    g.link(vae_a, 0, ref2v, 2, "VAE")
    for i, ref in enumerate(refs):
        g.link(ref, 0, ref2v, 3 + i, "IMAGE")
    first_widget = 3 + len(refs)
    g.link(resolution, 0, ref2v, first_widget, "INT")
    g.link(resolution, 1, ref2v, first_widget + 1, "INT")
    g.link(duration, 0, frames, 0, "FLOAT")
    g.link(frames, 1, ref2v, first_widget + 2, "INT")

    # sigmas: one schedule, split between the passes
    g.link(controller, 0, sched, 0, "MODEL")
    g.link(sched, 0, split, 0, "SIGMAS")

    # pass 1: H3-controlled model, high sigmas, fresh AV latent
    g.link(controller, 0, guider1, 0, "MODEL")
    g.link(ref2v, 0, guider1, 1, "CONDITIONING")
    g.link(noise, 0, sca1, 0, "NOISE")
    g.link(guider1, 0, sca1, 1, "GUIDER")
    g.link(select1, 0, sca1, 2, "SAMPLER")
    g.link(split, 0, sca1, 3, "SIGMAS")
    g.link(ref2v, 1, sca1, 4, "LATENT")

    # upscale the video half of pass 1's x0 prediction, keep the audio half
    g.link(sca1, 1, separate, 0, "LATENT")
    g.link(separate, 0, upscaler, 0, "LATENT")
    g.link(upscaler, 0, concat, 0, "LATENT")
    g.link(separate, 1, concat, 1, "LATENT")

    # pass 2: plain LoRA model, low sigmas
    g.link(lora, 0, guider2, 0, "MODEL")
    g.link(ref2v, 0, guider2, 1, "CONDITIONING")
    g.link(noise, 0, sca2, 0, "NOISE")
    g.link(guider2, 0, sca2, 1, "GUIDER")
    g.link(select2, 0, sca2, 2, "SAMPLER")
    g.link(split, 1, sca2, 3, "SIGMAS")
    g.link(concat, 0, sca2, 4, "LATENT")

    # decode + save
    g.link(sca2, 1, decode, 0, "LATENT")
    g.link(vae_v, 0, decode, 1, "VAE")
    g.link(sca2, 1, decode_a, 0, "LATENT")
    g.link(vae_a, 0, decode_a, 1, "VAE")
    g.link(decode, 0, create, 0, "IMAGE")
    g.link(decode_a, 0, create, 1, "AUDIO")
    g.link(create, 0, save, 0, "VIDEO")

    return g.render(f"h3-attention-{kind.replace('_', '-')}")


def render(kind: str) -> str:
    """The exact file content of one template."""
    return json.dumps(build(kind), indent=2, ensure_ascii=False) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="only verify that the committed JSON is up to date"
    )
    args = parser.parse_args(argv)

    stale = []
    for kind, spec in TEMPLATES.items():
        path = OUT_DIR / spec["out_name"]
        text = render(kind)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(path.relative_to(ROOT))
            continue
        OUT_DIR.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        wf = json.loads(text)
        print(f"wrote {path.relative_to(ROOT)}: {len(wf['nodes'])} nodes, {len(wf['links'])} links")
    if stale:
        print("stale (run python tools/generate_workflows.py):", *stale, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
