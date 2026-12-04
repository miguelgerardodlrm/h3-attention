"""
Install helpers: ``install_comfyui`` for a ComfyUI ``ModelPatcher`` and
``install_controller_on_model`` for a Diffusers MiniMax H3 pipeline.
"""

from typing import Any, Optional

from .controller import AttentionControlConfig, H3AttentionController
from .native import MAX_CONTROLLED_SEQ, install_comfyui
from .scheduler import AttentionSchedule

__all__ = [
    "install_controller_on_model",
    "remove_controller_from_model",
    "install_comfyui",
    "MAX_CONTROLLED_SEQ",
]


def _find_transformer(model: Any) -> Any:
    """The MiniMax H3 transformer of a pipeline (Ref2VA's ``transformer_ref`` first)."""
    for name in ("transformer_ref", "transformer"):
        candidate = getattr(model, name, None)
        if hasattr(candidate, "transformer_blocks"):
            return candidate
    inner = getattr(getattr(model, "model", None), "transformer", None)
    if hasattr(inner, "transformer_blocks"):
        return inner
    return model


def install_controller_on_model(
    model: Any,
    config: Optional[AttentionControlConfig] = None,
    preset: Optional[str] = None,
    schedule: Optional[AttentionSchedule] = None,
    **install_kwargs: Any,
) -> H3AttentionController:
    """Create a controller and install it on a Diffusers pipeline or transformer.

    With a pipeline, its ``scheduler`` is passed to ``install`` so the phase
    schedule follows the pipeline's steps. Extra keyword arguments go to
    ``H3AttentionController.install``.
    """
    transformer = _find_transformer(model)
    if transformer is not model and "scheduler" not in install_kwargs:
        install_kwargs["scheduler"] = getattr(model, "scheduler", None)

    controller = H3AttentionController(config=config, preset=preset, schedule=schedule)
    controller.install(transformer, **install_kwargs)
    return controller


def remove_controller_from_model(model: Any, controller: H3AttentionController) -> None:
    """Remove the controller installed by ``install_controller_on_model``."""
    del model  # the controller knows where it is installed
    controller.uninstall()
