"""
Tests for the Diffusers layout derivation (h3_attention/layout.py).

The diffusers-backed tests feed the derivation with the layouts the Diffusers
MiniMax H3 pipeline itself builds.
"""

from types import SimpleNamespace

import pytest
import torch

from h3_attention.layout import layout_from_packed

PATCH, CHANNELS, AUDIO_TAG, VIDEO_TAG = (1, 2, 2), 2, 2, 0


def text_tags(n: int = 12) -> torch.Tensor:
    tags = torch.ones(n, dtype=torch.long)
    tags[3:6] = VIDEO_TAG  # vision tokens of the prompt stay text
    return tags


def kinds(layout):
    return [(b - a, k) for a, b, k in layout.segments]


# ---------------------------------------------------------------------------
# Without diffusers: hand-built sequence
# ---------------------------------------------------------------------------


def hand_built():
    """text(4) | image(4, t=4) | image(4, t=5) | audio 2x3 (t=6..8) | video 2x4 (t=6, 7.67)"""
    t = [0, 1, 2, 3] + [4] * 4 + [5] * 4 + [6, 7, 8] * 2 + [6] * 4 + [6 + 5 / 3] * 4
    tags = [1, 1, 1, 1] + [VIDEO_TAG] * 8 + [AUDIO_TAG] * 6 + [VIDEO_TAG] * 8
    pos = torch.zeros(len(t), 3, dtype=torch.float64)
    pos[:, 0] = torch.tensor(t, dtype=torch.float64)
    return torch.tensor(tags), pos, torch.arange(4)


def test_hand_built_segments():
    layout = layout_from_packed(*hand_built())
    assert layout.segments == (
        (0, 4, "text"),
        (4, 8, "ref_img"),
        (8, 12, "ref_img"),
        (12, 18, "audio"),
        (18, 26, "video"),
    )
    assert layout.seq_len == 26
    assert layout.signature == (4, 2, 4, 3, 2)


def test_float32_positions_give_the_same_segments():
    tags, pos, text = hand_built()
    assert (
        layout_from_packed(tags, pos.float(), text).segments
        == layout_from_packed(tags, pos, text).segments
    )


def test_not_a_packed_sequence():
    tags, pos, text = hand_built()
    assert layout_from_packed(tags, pos, torch.tensor([1, 2, 3])) is None  # text not first
    assert layout_from_packed(tags, pos[:-1], text) is None  # shape mismatch
    bad = tags.clone()
    bad[10] = 7
    assert layout_from_packed(bad, pos, text) is None  # unknown modality tag


# ---------------------------------------------------------------------------
# With diffusers: the pipeline's own layout builders
# ---------------------------------------------------------------------------


@pytest.fixture
def before_denoise():
    try:
        from diffusers.modular_pipelines.minimax_h3 import before_denoise
    except ImportError as exc:  # no diffusers, or diffusers without transformers
        pytest.skip(f"needs the Diffusers MiniMax H3 pipeline: {exc}")
    return before_denoise


def derive(position_ids, token_tags, video_indices, audio_indices, text_indices, *_):
    layout = layout_from_packed(token_tags, position_ids, text_indices)
    # every row is accounted for exactly once
    covered = torch.zeros(layout.seq_len, dtype=torch.long)
    for a, b, _ in layout.segments:
        covered[a:b] += 1
    assert bool((covered == 1).all())
    assert video_indices.numel() + audio_indices.numel() + text_indices.numel() == layout.seq_len
    return layout


def test_ref2va_layout(before_denoise):
    refs = [
        SimpleNamespace(kind="image", has_audio=False),
        SimpleNamespace(kind="image", has_audio=False),
        SimpleNamespace(kind="audio", has_audio=True),
        SimpleNamespace(kind="video", has_audio=True),
        SimpleNamespace(kind="image", has_audio=False),
    ]
    condition = [
        torch.zeros(1, 24, 1, 8, 8),  # image: 16 rows
        torch.zeros(1, 24, 1, 8, 12),  # image: 24 rows
        torch.zeros(1, 24, 3, 8, 8),  # video: 3 frames x 16 rows
        torch.zeros(1, 24, 1, 12, 8),  # image after the video, other size: 24 rows
    ]
    audio_condition = [torch.zeros(12, 32), torch.zeros(8, 32)]  # audio ref, soundtrack
    built = before_denoise.MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        text_tags(),
        refs,
        condition,
        audio_condition,
        4,
        8,
        8,
        10,
        PATCH,
        CHANNELS,
        AUDIO_TAG,
        VIDEO_TAG,
    )
    layout = derive(*built)
    assert kinds(layout) == [
        (12, "text"),
        (16, "ref_img"),
        (24, "ref_img"),
        (20, "ref_audio"),  # audio reference + the video reference's soundtrack
        (48, "ref_img"),
        (24, "ref_img"),
        (20, "audio"),  # 10 latents x 2 channels
        (64, "video"),  # 4 latent frames x 16 rows
    ]
    assert layout.signature == (12, 4, 16, 10, 4)


@pytest.mark.parametrize(
    ("anchors", "expected"),
    [
        ((), [(12, "text"), (20, "audio"), (64, "video")]),
        (("first", "last"), [(12, "text"), (32, "ref_img"), (20, "audio"), (64, "video")]),
    ],
)
def test_t2va_and_fl2va_layouts(before_denoise, anchors, expected):
    built = before_denoise.MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        text_tags(), 4, 8, 8, 10, PATCH, CHANNELS, AUDIO_TAG, VIDEO_TAG, keyframe_anchors=anchors
    )
    assert kinds(derive(*built)) == expected
