"""
Tests for the Diffusers install path, on a tiny MiniMaxH3Transformer3DModel.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip(
    "diffusers.models.transformers.transformer_minimax_h3",
    reason="the Diffusers path needs diffusers with MiniMax H3 support",
)

from diffusers.models.transformers.transformer_minimax_h3 import (  # noqa: E402
    MiniMaxH3Transformer3DModel,
    _apply_rotary_emb,
)

from h3_attention import (  # noqa: E402
    SCHEDULE_PRESETS,
    AttentionControlConfig,
    H3AttentionController,
    H3ControlledAttnProcessor,
    install_controller_on_model,
    remove_controller_from_model,
)
from h3_attention.controller import ControllerState  # noqa: E402
from h3_attention.layout import layout_from_packed  # noqa: E402
from h3_attention.native import NativeBiasPlanner  # noqa: E402

CONTROL = {
    "reference_strength": 0.6,
    "identity_lock": 0.4,
    "prompt_adherence": 0.3,
    "temporal_lock": 0.3,
    "subject_separation": 0.2,
    "audio_strength": 0.3,
}


def tiny_model() -> MiniMaxH3Transformer3DModel:
    torch.manual_seed(0)
    return MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=32,
        hidden_size=32,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=64,
        in_channels=4,
        audio_in_channels=4,
        text_dim=16,
        freq_dim=32,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=4,
    ).eval()


def packed_inputs(t: float = 0.3) -> dict:
    """text(6) | image(4, t=6) | image(4, t=7) | audio 3x2 (t=8..10) | video 2x4 (t=8, 9.67)"""
    text, refs, audio, video = range(0, 6), range(6, 14), range(14, 20), range(20, 28)
    seq = 28
    tags = torch.full((seq,), 1, dtype=torch.long)
    tags[2] = 0  # a vision token inside the prompt stays text
    tags[6:14] = 0
    tags[14:20] = 2
    tags[20:28] = 0
    pos = torch.zeros(seq, 3, dtype=torch.float64)
    pos[:6, 0] = torch.arange(6, dtype=torch.float64)
    pos[6:10, 0], pos[10:14, 0] = 6.0, 7.0
    pos[14:20, 0] = torch.tensor([8.0, 9.0, 10.0] * 2, dtype=torch.float64)
    pos[20:24, 0], pos[24:28, 0] = 8.0, 8.0 + 5.0 / 3.0
    grid = torch.tensor([[0.0, 0.0], [0.0, 16.0], [16.0, 0.0], [16.0, 16.0]], dtype=torch.float64)
    for start in (6, 10, 20, 24):
        pos[start : start + 4, 1:] = grid
    timestep_indices = torch.zeros(seq, dtype=torch.long)
    timestep_indices[refs] = 1  # conditioning rows stay just short of clean
    g = torch.Generator().manual_seed(1)
    return {
        "hidden_states": torch.randn(1, 16, 16, generator=g),
        "audio_hidden_states": torch.randn(1, 6, 4, generator=g),
        "encoder_hidden_states": torch.randn(1, 6, 16, generator=g),
        "timestep": torch.tensor([t, 0.999]),
        "timestep_indices": timestep_indices,
        "token_tags": tags,
        "position_ids": pos,
        "video_indices": torch.tensor([*refs, *video]),
        "audio_indices": torch.tensor(list(audio)),
        "text_indices": torch.tensor(list(text)),
        "return_dict": False,
    }


@torch.no_grad()
def run(model, **overrides):
    video, audio = model(**{**packed_inputs(), **overrides})
    return torch.cat([video.flatten(), audio.flatten()])


class ExplicitBiasProcessor:
    """Reference: softmax(Q K^T / sqrt(d) + bias) V over the whole sequence."""

    def __init__(self, bias: torch.Tensor):
        self.bias = bias

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        del attention_mask  # the model passes none
        q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (-1, attn.head_dim)))
        k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (-1, attn.head_dim)))
        v = attn.to_v(hidden_states).unflatten(-1, (-1, attn.head_dim))
        q, k = _apply_rotary_emb(q, *rotary_emb), _apply_rotary_emb(k, *rotary_emb)
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        weights = (q @ k.transpose(-1, -2) / attn.head_dim**0.5 + self.bias).softmax(-1)
        out = (weights @ v).transpose(1, 2).flatten(2, 3)
        return attn.to_out[1](attn.to_out[0](out))


def test_controlled_forward_equals_explicit_biased_attention():
    config = AttentionControlConfig(**CONTROL)
    inputs = packed_inputs()
    layout = layout_from_packed(
        inputs["token_tags"], inputs["position_ids"], inputs["text_indices"]
    )
    assert [k for _, _, k in layout.segments] == [
        "text",
        "ref_img",
        "ref_img",
        "audio",
        "video",
    ]
    bias = NativeBiasPlanner(layout, config, ControllerState()).rows(
        0, layout.seq_len, torch.device("cpu"), torch.float32
    )
    assert float(bias.abs().max()) > 0

    expected_model = tiny_model()
    for block in expected_model.transformer_blocks:
        block.attn.set_processor(ExplicitBiasProcessor(bias))
    expected = run(expected_model)

    model = tiny_model()
    baseline = run(model)
    H3AttentionController(config=config).install(model)
    controlled = run(model)

    assert not torch.allclose(controlled, baseline, atol=1e-4)
    assert torch.allclose(controlled, expected, atol=1e-5)


def test_inactive_control_and_uninstall_leave_the_model_unchanged():
    model = tiny_model()
    originals = [block.attn.processor for block in model.transformer_blocks]
    baseline = run(model)

    off = H3AttentionController(config=AttentionControlConfig()).install(model)
    assert torch.equal(run(model), baseline)  # every strength 0: original processor
    off.uninstall()

    controller = H3AttentionController(config=AttentionControlConfig(**CONTROL))
    with controller.patch(model):
        assert isinstance(model.transformer_blocks[0].attn.processor, H3ControlledAttnProcessor)
        assert not torch.equal(run(model), baseline)
    assert [block.attn.processor for block in model.transformer_blocks] == originals
    assert not model._forward_pre_hooks
    assert torch.equal(run(model), baseline)


def test_long_sequences_are_not_controlled():
    model = tiny_model()
    baseline = run(model)
    H3AttentionController(config=AttentionControlConfig(**CONTROL)).install(model, max_seq=16)
    assert torch.equal(run(model), baseline)


def test_reinstall_does_not_nest_processors():
    model = tiny_model()
    original = model.transformer_blocks[0].attn.processor
    H3AttentionController(config=AttentionControlConfig(**CONTROL)).install(model)
    H3AttentionController(config=AttentionControlConfig(**CONTROL)).install(model)
    assert model.transformer_blocks[0].attn.processor.base_processor is original


def test_attention_backend_reaches_the_wrapped_processor():
    model = tiny_model()
    H3AttentionController(config=AttentionControlConfig(**CONTROL)).install(model)
    processor = model.transformer_blocks[0].attn.processor
    model.set_attention_backend("native")
    assert processor.base_processor._attention_backend == processor._attention_backend
    assert processor._attention_backend is not None


def test_steps_follow_the_scheduler_and_a_new_run_resets():
    model = tiny_model()
    scheduler = SimpleNamespace(timesteps=torch.tensor([0.1, 0.4, 0.7, 0.9]))
    controller = H3AttentionController(
        config=AttentionControlConfig(reference_strength=0.9, debug_attention=True),
        schedule=SCHEDULE_PRESETS["balanced"],
    )
    controller.install(model, scheduler=scheduler)

    for step, t in enumerate([0.1, 0.4, 0.7, 0.9]):
        run(model, timestep=torch.tensor([t, 0.999]))
        assert (controller.state.step, controller.state.total_steps) == (step, 4)
    assert controller.config.reference_strength == pytest.approx(0.15)  # late phase
    assert len(controller.state.metrics_history) == 4  # block 0, once per step
    run_before = controller.state.run

    run(model, timestep=torch.tensor([0.1, 0.999]))  # next generation
    assert controller.state.run == run_before + 1
    assert controller.state.step == 0
    assert len(controller.state.metrics_history) == 1
    assert controller.config.reference_strength == pytest.approx(0.3)  # early phase again


def test_each_pipeline_call_starts_a_run():
    model = tiny_model()
    scheduler = SimpleNamespace(timesteps=torch.tensor([0.2]))  # one evaluation per call
    controller = H3AttentionController(config=AttentionControlConfig(**CONTROL))
    controller.install(model, scheduler=scheduler)
    run(model, timestep=torch.tensor([0.2, 0.999]))
    run(model, timestep=torch.tensor([0.2, 0.999]))  # another forward of the same step
    first = controller.state.run

    scheduler.timesteps = torch.tensor([0.2])  # set_timesteps() of the next pipeline call
    run(model, timestep=torch.tensor([0.2, 0.999]))
    assert controller.state.run == first + 1


def test_without_a_scheduler_forwards_are_counted():
    model = tiny_model()
    controller = H3AttentionController(config=AttentionControlConfig(**CONTROL))
    controller.install(model, num_inference_steps=3)
    for step, t in enumerate([0.1, 0.5, 0.8]):
        run(model, timestep=torch.tensor([t, 0.999]))
        assert (controller.state.step, controller.state.total_steps) == (step, 3)
    run(model, timestep=torch.tensor([0.1, 0.999]))  # same first timestep: a new run
    assert controller.state.step == 0


def test_install_on_a_pipeline_uses_its_scheduler():
    model = tiny_model()
    originals = [block.attn.processor for block in model.transformer_blocks]
    scheduler = SimpleNamespace(timesteps=torch.tensor([0.2, 0.6]))
    pipe = SimpleNamespace(transformer_ref=model, transformer=None, scheduler=scheduler)
    controller = install_controller_on_model(pipe, preset="maximum_coherence")
    assert isinstance(model.transformer_blocks[1].attn.processor, H3ControlledAttnProcessor)
    run(model, timestep=torch.tensor([0.6, 0.999]))
    assert (controller.state.step, controller.state.total_steps) == (1, 2)

    remove_controller_from_model(pipe, controller)
    assert [block.attn.processor for block in model.transformer_blocks] == originals
    assert not model._forward_pre_hooks
