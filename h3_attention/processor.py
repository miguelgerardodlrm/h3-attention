"""
Attention processor of the Diffusers install path.

``H3AttentionController.install`` gives the attention of every
``MiniMaxH3TransformerBlock`` an ``H3ControlledAttnProcessor`` that wraps the
processor it had. While control is active the block runs the same chunked
attention with the planner's additive bias as the ComfyUI path
(``h3_attention.native``). Otherwise (control off, no layout captured, an
attention mask, a sequence longer than ``max_seq`` or sharded by context
parallelism) the wrapped processor runs unchanged, so attention backends
(``set_attention_backend``) and custom processors keep working.
"""

import logging
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3AttnProcessor,
    _apply_rotary_emb,
)

from .native import MAX_CONTROLLED_SEQ, _maybe_record_metrics, biased_attention, get_planner

logger = logging.getLogger(__name__)


class H3ControlledAttnProcessor:
    """MiniMax H3 attention with the controller's bias, around the original processor."""

    def __init__(
        self,
        controller,
        layer_idx: int = 0,
        base_processor: Optional[Any] = None,
        max_seq: int = MAX_CONTROLLED_SEQ,
    ):
        self.controller = controller
        self.layer_idx = layer_idx
        self.base_processor = (
            base_processor if base_processor is not None else MiniMaxH3AttnProcessor()
        )
        self.max_seq = max_seq
        self._warned = False

    # set_attention_backend() / enable_parallelism() configure the processor:
    # forward both settings to the wrapped one, which runs the plain attention.
    @property
    def _attention_backend(self):
        return getattr(self.base_processor, "_attention_backend", None)

    @_attention_backend.setter
    def _attention_backend(self, value):
        self.base_processor._attention_backend = value

    @property
    def _parallel_config(self):
        return getattr(self.base_processor, "_parallel_config", None)

    @_parallel_config.setter
    def _parallel_config(self, value):
        self.base_processor._parallel_config = value

    def __call__(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        layout = self.controller.current_layout
        if (
            not self.controller.config.is_active
            or layout is None
            or attention_mask is not None
            or hidden_states.shape[1] != layout.seq_len
            or layout.seq_len > self.max_seq
        ):
            return self.base_processor(attn, hidden_states, rotary_emb, attention_mask)
        try:
            return self._controlled(attn, hidden_states, rotary_emb, layout)
        except Exception:
            if not self._warned:
                self._warned = True
                logger.warning(
                    "h3-attention: controlled attention failed in block %d; using the original "
                    "processor",
                    self.layer_idx,
                    exc_info=True,
                )
            return self.base_processor(attn, hidden_states, rotary_emb, attention_mask)

    def _controlled(self, attn, hidden_states, rotary_emb, layout) -> torch.Tensor:
        # Projections as in MiniMaxH3AttnProcessor: [batch, seq, heads, head_dim].
        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
        query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
        key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
        value = value.unflatten(-1, (-1, attn.head_dim))
        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        planner = get_planner(self.controller, layout)
        _maybe_record_metrics(
            self.controller, attn, planner, query[0], key[0], {"block_index": self.layer_idx}
        )
        out = biased_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), planner
        )
        hidden_states = out.transpose(1, 2).flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)
