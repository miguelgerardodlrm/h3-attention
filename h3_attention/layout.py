"""
Segment table of a Diffusers MiniMax H3 forward.

The native ComfyUI model hands its ``PackedLayout`` to the block patches. The
Diffusers transformer only receives the per-row description of the packed
sequence (``token_tags``, ``position_ids``, ``text_indices``), so
``layout_from_packed`` rebuilds the same segment table from it, in the form
``NativeBiasPlanner`` reads:

    [text | reference blocks / keyframes | target audio | target video]

Rules, all from the Diffusers layout builders (``before_denoise.py``):

* text rows are ``text_indices`` and come first; some of them carry the video
  tag (vision tokens of the prompt) and stay text, as in ComfyUI;
* the target video is the trailing run of video rows;
* the target audio is the run of audio rows right before it that starts at the
  target clock origin (reference audio sits earlier on the rotary clock);
* the rows in between are references (or fl2va keyframes): every audio run is
  reference audio and every video run is split into one ``ref_img`` per
  reference, an image advancing the rotary clock by exactly 1 while video
  latent frames advance it by 5/3 or 20/3. A video reference directly followed
  by a reference of the same frame size cannot be told apart and becomes a
  single reference.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

#: Modality tags of the packed sequence (``components.video_tag`` / ``audio_tag``).
VIDEO_TAG = 0
AUDIO_TAG = 2

_EPS = 1e-3  # rotary times are float32 on devices without float64


@dataclass(frozen=True)
class PackedSequenceLayout:
    """What the bias planner reads: segments, rotary positions and a signature."""

    segments: Tuple[Tuple[int, int, str], ...]
    """``(start, stop, kind)`` covering the sequence; kinds: text, ref_img,
    ref_audio, audio, video."""
    position_ids: torch.Tensor
    """``[seq_len, 3]`` rotary ``(t, h, w)`` coordinates, on the CPU."""
    seq_len: int
    signature: Tuple[int, ...]
    """``(text_len, latent_frames, rows_per_frame, audio_frames, references)``."""


def _runs(values: torch.Tensor, start: int, stop: int) -> List[Tuple[int, int]]:
    """``[a, b)`` runs of equal consecutive values in ``values[start:stop]``."""
    if stop <= start:
        return []
    v = values[start:stop]
    cuts = (torch.nonzero(v[1:] != v[:-1]).reshape(-1) + 1).tolist()
    bounds = [0, *cuts, stop - start]
    return [(start + a, start + b) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def _image_blocks(t: torch.Tensor, start: int, stop: int) -> List[Tuple[int, int, str]]:
    """Split a run of reference video rows into one block per reference.

    A new reference starts where the rotary clock advances by exactly 1 (an
    image) or where the frame size changes.
    """
    frames = _runs(t, start, stop)
    blocks, block_start = [], start
    for (prev, prev_end), (cur, cur_end) in zip(frames[:-1], frames[1:], strict=True):
        image_step = abs(float(t[cur] - t[prev]) - 1.0) < _EPS
        if image_step or cur_end - cur != prev_end - prev:
            blocks.append((block_start, cur, "ref_img"))
            block_start = cur
    blocks.append((block_start, stop, "ref_img"))
    return blocks


def layout_from_packed(
    token_tags: torch.Tensor,
    position_ids: torch.Tensor,
    text_indices: torch.Tensor,
    video_tag: int = VIDEO_TAG,
    audio_tag: int = AUDIO_TAG,
) -> Optional[PackedSequenceLayout]:
    """Segment table of one packed sequence, or ``None`` if it is not one."""
    tags = token_tags.detach().reshape(-1).to("cpu", torch.long)
    pos = position_ids.detach().to("cpu", torch.float64)
    seq_len = tags.numel()
    if seq_len == 0 or tuple(pos.shape) != (seq_len, 3):
        return None

    text = text_indices.detach().reshape(-1).to("cpu", torch.long)
    n_text = text.numel()
    if not torch.equal(text, torch.arange(n_text)):
        return None
    media = tags[n_text:]
    is_video = media == video_tag
    if not bool((is_video | (media == audio_tag)).all()):
        return None
    t = pos[:, 0]

    # Target video: the trailing run of video rows.
    other = torch.nonzero(~is_video).reshape(-1)
    video_start = n_text + (int(other[-1]) + 1 if other.numel() else 0)
    if video_start >= seq_len:
        return None
    origin = float(t[video_start])

    # Target audio: the audio rows before it that start at the same clock origin.
    audio_start = video_start
    while (
        audio_start > n_text
        and int(tags[audio_start - 1]) == audio_tag
        and float(t[audio_start - 1]) >= origin - _EPS
    ):
        audio_start -= 1

    segments: List[Tuple[int, int, str]] = [(0, n_text, "text")] if n_text else []
    references = 0
    for a, b in _runs(tags, n_text, audio_start):
        if int(tags[a]) == audio_tag:
            segments.append((a, b, "ref_audio"))
        else:
            blocks = _image_blocks(t, a, b)
            references += len(blocks)
            segments.extend(blocks)
    if audio_start < video_start:
        segments.append((audio_start, video_start, "audio"))
    segments.append((video_start, seq_len, "video"))

    latent_frames = len(_runs(t, video_start, seq_len))
    audio_frames = int(torch.unique(t[audio_start:video_start]).numel())
    signature = (
        n_text,
        latent_frames,
        (seq_len - video_start) // max(1, latent_frames),
        audio_frames,
        references,
    )
    return PackedSequenceLayout(tuple(segments), pos, seq_len, signature)
