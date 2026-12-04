"""
H3AttentionController: configuration and run state of the attention control.

One controller drives either integration:

* ComfyUI: ``install_comfyui(model, controller)`` (``h3_attention.native``);
* Diffusers: ``controller.install(transformer, scheduler=...)`` wraps the
  attention processors of a ``MiniMaxH3Transformer3DModel`` and reads the
  packed layout of every forward from its inputs (``h3_attention.layout``).

Both build the same additive bias (``NativeBiasPlanner``).
"""

import inspect
import logging
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from .config import PRESETS, AttentionControlConfig
from .layout import PackedSequenceLayout, layout_from_packed
from .metrics import AttentionMetrics
from .scheduler import AttentionSchedule

logger = logging.getLogger(__name__)


def _require_processor():
    """The diffusers-backed processor class (imported on first install)."""
    try:
        from .processor import H3ControlledAttnProcessor
    except ImportError as exc:  # diffusers missing (or without MiniMax H3)
        raise RuntimeError(
            "The Diffusers install path requires the 'diffusers' package with MiniMax H3 "
            "support (pip install 'h3-attention[diffusers]'). Inside ComfyUI use "
            "install_comfyui() instead."
        ) from exc
    return H3ControlledAttnProcessor


@dataclass
class ControllerState:
    """Runtime state of the controller during one sampling run."""

    step: int = 0
    total_steps: int = 0
    current_timestep: float = 0.0
    metrics_history: List[AttentionMetrics] = field(default_factory=list)
    run: int = 0
    """Sampling runs started since the controller was created (see ``reset_run``)."""
    metrics_step: Optional[int] = None
    """Last step the metrics were sampled for (once per step)."""


class H3AttentionController:
    """
    Controls attention patterns in MiniMax H3 during inference.

    Example (Diffusers):
        >>> controller = H3AttentionController(preset="maximum_coherence")
        >>> controller.install(pipe.transformer_ref, scheduler=pipe.scheduler)
        >>> # ... run generation ...
        >>> controller.uninstall()
    """

    def __init__(
        self,
        config: Optional[AttentionControlConfig] = None,
        preset: Optional[str] = None,
        schedule: Optional[AttentionSchedule] = None,
    ):
        """
        Args:
            config: AttentionControlConfig instance (takes priority over preset)
            preset: Name of preset from PRESETS dict
            schedule: Optional AttentionSchedule for timestep-dependent control
        """
        if config is not None and preset is not None:
            raise ValueError("Provide either config or preset, not both")

        if preset is not None:
            if preset not in PRESETS:
                raise ValueError(f"Unknown preset: {preset}. Available: {list(PRESETS.keys())}")
            config = PRESETS[preset].copy()
        elif config is None:
            config = AttentionControlConfig()

        self.config = config
        self.schedule = schedule
        self.state = ControllerState()

        # Diffusers install state
        self._installed_transformer: Optional[nn.Module] = None
        self._original_processors: Dict[int, Any] = {}
        self._hook = None
        self._forward_params: Optional[List[str]] = None
        self._scheduler = None
        self._num_inference_steps = 0
        self._layout: Optional[PackedSequenceLayout] = None
        self._run_forwards = 0
        self._run_start_t: Optional[float] = None
        self._run_timesteps = None

        if self.config.debug_attention:
            self._setup_debug_logging()

    @property
    def config(self) -> AttentionControlConfig:
        """The configuration of the current step.

        The phase schedule and adaptive mode rewrite its strengths during a run
        and ``reset_run()`` restores the configuration last assigned here, so
        change settings by assigning a new config, not by editing this one.
        """
        return self._config

    @config.setter
    def config(self, config: AttentionControlConfig) -> None:
        self._config = config
        self._base_config = config.copy()

    def _setup_debug_logging(self):
        """Configure debug logging."""
        logging.getLogger("h3_attention").setLevel(logging.DEBUG)
        if self.config.debug_output_dir:
            import os

            os.makedirs(self.config.debug_output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Diffusers install
    # ------------------------------------------------------------------

    def install(
        self,
        transformer: nn.Module,
        scheduler: Any = None,
        num_inference_steps: int = 0,
        max_seq: Optional[int] = None,
    ) -> "H3AttentionController":
        """Install the control on a Diffusers ``MiniMaxH3Transformer3DModel``.

        Args:
            transformer: the model whose ``transformer_blocks`` get controlled
                attention (``pipe.transformer_ref`` for Ref2VA).
            scheduler: the pipeline's video scheduler (``pipe.scheduler``). Its
                ``timesteps`` give the step and the step count of every forward.
                Without it the controller counts forwards, and a phase schedule
                needs ``num_inference_steps``.
            num_inference_steps: step count used when no scheduler is given.
            max_seq: longest packed sequence that is controlled
                (default ``MAX_CONTROLLED_SEQ``).
        """
        if not hasattr(transformer, "transformer_blocks"):
            raise ValueError(
                "Expected MiniMaxH3Transformer3DModel with 'transformer_blocks' attribute. "
                f"Got {type(transformer).__name__}"
            )
        processor_cls = _require_processor()

        if self._installed_transformer is not None:
            warnings.warn(
                "Controller already installed on a transformer; reinstalling.", stacklevel=2
            )
            self.uninstall()

        extra = {} if max_seq is None else {"max_seq": max_seq}
        self._original_processors = {}
        for i, block in enumerate(transformer.transformer_blocks):
            attn = getattr(block, "attn", None)
            if attn is None:
                logger.warning("h3-attention: block %d has no 'attn'; skipped", i)
                continue
            original = attn.processor
            if isinstance(original, processor_cls):  # installed by another controller
                original = original.base_processor
            self._original_processors[i] = original
            attn.set_processor(processor_cls(self, layer_idx=i, base_processor=original, **extra))

        self._installed_transformer = transformer
        self._forward_params = list(inspect.signature(transformer.forward).parameters)
        self._hook = transformer.register_forward_pre_hook(self._pre_forward, with_kwargs=True)
        self._scheduler = scheduler
        self._num_inference_steps = int(num_inference_steps or 0)
        self.reset_run()

        logger.info(
            "h3-attention: installed on %d blocks (mechanisms=%s)",
            len(self._original_processors),
            self.config.active_mechanisms,
        )
        return self

    def uninstall(self) -> "H3AttentionController":
        """Restore the original attention processors and remove the forward hook."""
        if self._installed_transformer is None:
            logger.warning("Controller not installed, nothing to uninstall")
            return self

        for i, block in enumerate(self._installed_transformer.transformer_blocks):
            if i in self._original_processors:
                block.attn.set_processor(self._original_processors[i])
        if self._hook is not None:
            self._hook.remove()

        logger.info("h3-attention: uninstalled from %d blocks", len(self._original_processors))
        self._installed_transformer = None
        self._original_processors = {}
        self._hook = None
        self._forward_params = None
        self._scheduler = None
        self._run_timesteps = None
        self._layout = None
        return self

    @contextmanager
    def patch(self, transformer: nn.Module, **install_kwargs):
        """Install for the duration of a ``with`` block.

        Example:
            >>> with controller.patch(pipe.transformer_ref, scheduler=pipe.scheduler):
            ...     output = pipe(...)
        """
        self.install(transformer, **install_kwargs)
        try:
            yield self
        finally:
            self.uninstall()

    @property
    def current_layout(self) -> Optional[PackedSequenceLayout]:
        """Layout of the Diffusers forward in progress (``None``: not controllable)."""
        return self._layout

    def _pre_forward(self, _module, args, kwargs):
        """Forward pre-hook: read the packed layout and the step of this forward."""
        try:
            inputs = dict(zip(self._forward_params or (), args, strict=False))
            inputs.update(kwargs)
            self._layout = layout_from_packed(
                inputs["token_tags"], inputs["position_ids"], inputs["text_indices"]
            )
            if self._layout is None:
                logger.debug("h3-attention: unrecognized packed sequence; control inactive")
            # The target video rows close the sequence: their timestep is the step's.
            index = int(inputs["timestep_indices"].reshape(-1)[-1])
            self._begin_forward(float(inputs["timestep"].reshape(-1)[index]))
        except Exception:
            self._layout = None
            logger.warning(
                "h3-attention: could not read the forward inputs; control inactive for this call",
                exc_info=True,
            )

    def _begin_forward(self, t: float) -> None:
        """Advance the step for a forward at target timestep ``t``."""
        timesteps = getattr(self._scheduler, "timesteps", None)
        if torch.is_tensor(timesteps) and timesteps.numel() > 0:
            schedule = timesteps.detach().reshape(-1).float().cpu()
            step = int(torch.argmin((schedule - t).abs()))
            total = schedule.numel()
            # Every pipeline call starts with set_timesteps(), which builds a new tensor.
            new_run = timesteps is not self._run_timesteps or step < self.state.step
            self._run_timesteps = timesteps
        else:
            # Without the schedule: a forward at the first timestep again starts a run.
            new_run = self._run_start_t is not None and abs(t - self._run_start_t) < 1e-6
            step = 0 if new_run else self._run_forwards
            total = self._num_inference_steps
        if new_run and self._run_forwards > 0:
            self.reset_run()
        if self._run_forwards == 0:
            self._run_start_t = t
        self._run_forwards += 1
        self.update_step(step, total, t)

    # ------------------------------------------------------------------
    # Run state
    # ------------------------------------------------------------------

    def reset_run(self) -> None:
        """Start a sampling run from the configured strengths.

        Called before every sampling run (ComfyUI: ``ON_PRE_RUN``; Diffusers: the
        first forward of a run). Without it a run would begin with the previous
        run's last-step strengths, adaptive increments would compound across
        runs and the metrics history would keep growing.
        """
        self._config = self._base_config.copy()
        self.state = ControllerState(run=self.state.run + 1)
        self._run_forwards = 0
        self._run_start_t = None

    def update_step(self, step: int, total_steps: int, timestep: float):
        """Update controller state for current denoising step."""
        self.state.step = step
        self.state.total_steps = total_steps
        self.state.current_timestep = timestep

        # Apply schedule if configured
        if self.schedule is not None:
            schedule_config = self.schedule.get_config_at_step(step, total_steps)
            # Merge schedule config with base config
            for key, value in schedule_config.items():
                if hasattr(self.config, key):
                    setattr(self.config, key, value)

        # Adaptive mode adjustments
        if (
            self.config.adaptive_mode
            and len(self.state.metrics_history) >= self.config.adaptive_metrics_window
        ):
            self._adaptive_adjust()

    def _adaptive_adjust(self):
        """Adjust parameters based on recent metrics."""
        recent = self.state.metrics_history[-self.config.adaptive_metrics_window :]
        avg_ref_affinity = sum(m.reference_affinity for m in recent) / len(recent)
        avg_prompt_affinity = sum(m.prompt_affinity for m in recent) / len(recent)

        lr = self.config.adaptive_learning_rate
        threshold = self.config.adaptive_threshold

        # Adjust reference strength
        if avg_ref_affinity < threshold:
            new_strength = min(1.0, self.config.reference_strength + lr)
            self.config.reference_strength = new_strength
            logger.debug(f"Adaptive: increased reference_strength to {new_strength:.3f}")
        elif avg_ref_affinity > threshold + 0.1:
            new_strength = max(0.0, self.config.reference_strength - lr * 0.5)
            self.config.reference_strength = new_strength
            logger.debug(f"Adaptive: decreased reference_strength to {new_strength:.3f}")

        # Adjust prompt adherence
        if avg_prompt_affinity < threshold:
            new_adherence = min(1.0, self.config.prompt_adherence + lr)
            self.config.prompt_adherence = new_adherence
            logger.debug(f"Adaptive: increased prompt_adherence to {new_adherence:.3f}")

    def record_metrics(self, metrics: AttentionMetrics):
        """Record metrics from a processor call."""
        self.state.metrics_history.append(metrics)

        if self.config.debug_attention and self.state.step % self.config.debug_log_interval == 0:
            logger.debug(
                f"[H3-Attention] step={self.state.step} "
                f"ref_aff={metrics.reference_affinity:.3f} "
                f"prompt_aff={metrics.prompt_affinity:.3f} "
                f"temp_aff={metrics.temporal_affinity:.3f} "
                f"bias={metrics.applied_bias_mean:.3f}"
            )

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of collected metrics."""
        if not self.state.metrics_history:
            return {}

        m = self.state.metrics_history
        return {
            "steps_recorded": len(m),
            "avg_reference_affinity": sum(x.reference_affinity for x in m) / len(m),
            "avg_prompt_affinity": sum(x.prompt_affinity for x in m) / len(m),
            "avg_temporal_affinity": sum(x.temporal_affinity for x in m) / len(m),
            "avg_applied_bias": sum(x.applied_bias_mean for x in m) / len(m),
            "max_reference_affinity": max(x.reference_affinity for x in m),
            "min_reference_affinity": min(x.reference_affinity for x in m),
        }
