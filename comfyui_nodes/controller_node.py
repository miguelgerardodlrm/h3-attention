"""
H3 Attention Controller node for ComfyUI.

Installs the native (block-patch) attention intervention on a MiniMax H3
MODEL. Works between any model chain (loaders -> acceleration -> controller ->
guiders/samplers). Fail-safe: if the model is not a native H3 diffusion model,
or installation raises, the model is passed through unchanged.
"""

import logging
from typing import Any, Dict, Optional, Tuple

try:
    from ..h3_attention import (
        H3AttentionController,
        AttentionControlConfig,
        PRESETS,
        SCHEDULE_PRESETS,
        install_comfyui,
    )
except ImportError:  # installed as a top-level package (pip)
    from h3_attention import (
        H3AttentionController,
        AttentionControlConfig,
        PRESETS,
        SCHEDULE_PRESETS,
        install_comfyui,
    )

logger = logging.getLogger(__name__)

STRENGTHS = (
    "reference_strength",
    "identity_lock",
    "prompt_adherence",
    "temporal_lock",
    "subject_separation",
    "audio_strength",
)


class H3AttentionControllerNode:
    """
    ComfyUI Node: Install/configure H3 Attention Controller on a model.

    Connect between model loader/acceleration chain and the sampler.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "preset": (
                    list(PRESETS.keys()) + ["custom"],
                    {
                        "default": "maximum_coherence",
                        "tooltip": "Configuration when no Settings node is connected "
                        "(a connected Settings node always wins).",
                    },
                ),
                "schedule": (
                    list(SCHEDULE_PRESETS.keys()) + ["none"],
                    {
                        "default": "balanced",
                        "tooltip": "Per-phase strengths. A schedule replaces the six strengths "
                        "of the preset/Settings at every step; 'none' keeps them as set.",
                    },
                ),
            },
            "optional": {
                "settings": ("H3_ATTENTION_SETTINGS",),
                "debug_node": ("H3_ATTENTION_DEBUG",),
            },
        }

    RETURN_TYPES = ("MODEL", "H3_ATTENTION_CONTROLLER")
    RETURN_NAMES = ("model", "controller")
    FUNCTION = "install_controller"
    CATEGORY = "MiniMax H3/Attention"

    def install_controller(
        self,
        model: Any,
        preset: str,
        schedule: str,
        settings: Optional[Dict] = None,
        debug_node: Optional[Any] = None,
    ) -> Tuple[Any, H3AttentionController]:
        """Install attention controller on model (native ComfyUI path)."""

        if settings is not None:
            config = AttentionControlConfig.from_dict(settings)
        else:
            if preset not in PRESETS:
                logger.warning(
                    "h3-attention: preset %r needs a connected Settings node; "
                    "using maximum_coherence",
                    preset,
                )
            config = PRESETS.get(preset, PRESETS["maximum_coherence"]).copy()

        schedule_obj = None if schedule == "none" else SCHEDULE_PRESETS.get(schedule)
        if schedule_obj is not None and schedule_obj.phases:
            logger.info(
                "h3-attention: schedule %r sets %s per denoising phase; the configured "
                "values (%s) are not used. Choose schedule 'none' to keep them.",
                schedule,
                ", ".join(STRENGTHS),
                ", ".join(f"{getattr(config, k):g}" for k in STRENGTHS),
            )

        controller = H3AttentionController(config=config, schedule=schedule_obj)

        patched = model
        installed = False
        try:
            patched, installed = install_comfyui(model, controller)
        except Exception:
            logger.exception(
                "h3-attention: native install failed; passing the model through unchanged"
            )
            patched = model

        if not installed:
            logger.warning(
                "h3-attention: controller ready but inactive (model passed through unchanged)"
            )

        # Connect debug node if provided
        if debug_node is not None and hasattr(debug_node, "register_controller"):
            debug_node.register_controller(controller)

        return (patched, controller)
