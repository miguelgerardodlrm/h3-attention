"""
End-to-end tests of the Diffusers path on the real MiniMax H3 Ref2VA pipeline.

Skipped unless pytest gets --run-slow. They also need CUDA, diffusers with
MiniMax H3 support and the Diffusers weights: $H3_MODEL_PATH, a local folder or
a Hub id (default MiniMaxAI/MiniMax-H3).
"""

import os

import pytest
import torch

from h3_attention import (
    PRESETS,
    SCHEDULE_PRESETS,
    AttentionControlConfig,
    H3ControlledAttnProcessor,
    install_controller_on_model,
    remove_controller_from_model,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

MODEL_PATH = os.environ.get("H3_MODEL_PATH", "MiniMaxAI/MiniMax-H3")
STEPS = 6  # num_inference_steps: STEPS - 1 transformer forwards
FRAMES = 22  # 17 * n + 5


@pytest.fixture(scope="module")
def pipe():
    pytest.importorskip("diffusers.modular_pipelines.minimax_h3")
    from diffusers import ModularPipeline

    pipe = ModularPipeline.from_pretrained(MODEL_PATH, workflow="ref2va")
    pipe.load_components(dtype=torch.bfloat16)
    return pipe.to("cuda")


@pytest.fixture(scope="module")
def references():
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

    image = torch.rand(3, 512, 512, generator=torch.Generator().manual_seed(0))
    return [MiniMaxH3ImageReference(image=image)]


def generate(pipe, references, seed=0):
    return pipe(
        prompt="The person from the reference walks through a garden",
        references=references,
        num_frames=FRAMES,
        num_inference_steps=STEPS,
        generator=torch.Generator().manual_seed(seed),
        output_type="pt",
        output="videos",
    )


def controlled_processors(pipe):
    return [
        block.attn.processor
        for block in pipe.transformer_ref.transformer_blocks
        if isinstance(block.attn.processor, H3ControlledAttnProcessor)
    ]


def test_install_and_remove(pipe):
    blocks = pipe.transformer_ref.transformer_blocks
    originals = [block.attn.processor for block in blocks]

    controller = install_controller_on_model(pipe, preset="maximum_coherence")
    assert len(controlled_processors(pipe)) == len(blocks)

    remove_controller_from_model(pipe, controller)
    assert [block.attn.processor for block in blocks] == originals
    assert not pipe.transformer_ref._forward_pre_hooks


def test_inactive_control_keeps_the_output(pipe, references):
    baseline = generate(pipe, references)
    controller = install_controller_on_model(pipe, config=AttentionControlConfig())
    try:
        assert torch.allclose(generate(pipe, references), baseline, atol=1e-3)
    finally:
        controller.uninstall()


def test_control_changes_the_output_and_follows_the_steps(pipe, references):
    baseline = generate(pipe, references)
    config = PRESETS["maximum_coherence"].copy()
    config.debug_attention = True
    controller = install_controller_on_model(
        pipe, config=config, schedule=SCHEDULE_PRESETS["balanced"]
    )
    try:
        controlled = generate(pipe, references)
        first_run = controller.state.run
        assert (controller.state.step, controller.state.total_steps) == (STEPS - 2, STEPS - 1)
        assert len(controller.state.metrics_history) == STEPS - 1

        generate(pipe, references, seed=1)  # the next call starts a new run
        assert controller.state.run == first_run + 1
        assert len(controller.state.metrics_history) == STEPS - 1
        assert not any(p._warned for p in controlled_processors(pipe))  # no fallback
    finally:
        controller.uninstall()

    assert not torch.allclose(controlled, baseline, atol=1e-3)
