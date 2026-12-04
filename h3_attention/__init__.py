"""
h3-attention: Attention control for MiniMax H3 inference.

Provides H3AttentionController to modify attention patterns during generation
without retraining, targeting:
- Hallucination reduction
- Identity drift prevention
- Reference adherence improvement
- Prompt adherence enhancement
- Temporal consistency
"""

from .config import PRESETS
from .controller import AttentionControlConfig, H3AttentionController

try:
    # Requires diffusers; ComfyUI runtimes may not have it — never hard-fail.
    from .processor import H3ControlledAttnProcessor
except ImportError:  # pragma: no cover - environment dependent
    H3ControlledAttnProcessor = None

from .comfyui import (
    MAX_CONTROLLED_SEQ,
    install_comfyui,
    install_controller_on_model,
    remove_controller_from_model,
)
from .layout import PackedSequenceLayout, layout_from_packed
from .metrics import (
    AttentionMetrics,
    aggregate_metrics,
    compute_attention_metrics,
    compute_prompt_affinity,
    compute_reference_affinity,
    compute_subject_separation,
    compute_temporal_affinity,
)
from .native import NativeBiasPlanner, make_controlled_attention
from .scheduler import SCHEDULE_PRESETS, AttentionSchedule, PhaseConfig, SchedulePhase

__version__ = "0.1.0"

__all__ = [
    "H3AttentionController",
    "AttentionControlConfig",
    "H3ControlledAttnProcessor",
    "PackedSequenceLayout",
    "layout_from_packed",
    "AttentionSchedule",
    "SchedulePhase",
    "PhaseConfig",
    "AttentionMetrics",
    "compute_attention_metrics",
    "compute_reference_affinity",
    "compute_prompt_affinity",
    "compute_temporal_affinity",
    "compute_subject_separation",
    "aggregate_metrics",
    "install_controller_on_model",
    "remove_controller_from_model",
    "install_comfyui",
    "MAX_CONTROLLED_SEQ",
    "NativeBiasPlanner",
    "make_controlled_attention",
    "PRESETS",
    "SCHEDULE_PRESETS",
]
