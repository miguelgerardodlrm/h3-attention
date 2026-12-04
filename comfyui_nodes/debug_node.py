"""
H3 Attention Debug Node for ComfyUI.

Prints, summarizes and saves the attention metrics of an H3 Attention
Controller. The controller records metrics only while ``debug_attention`` or
``adaptive_mode`` is enabled (H3 Attention Settings).

Two ways to wire it:

* ``debug_node`` output -> Controller ``debug_node`` input: prints one line per
  recorded metric while sampling and, with ``save_to_file``, rewrites the JSON
  file after each one. Its ``metrics_summary`` is computed before sampling.
* Controller ``controller`` output -> ``controller`` input, plus any output
  produced after sampling (e.g. the sampler's LATENT) -> ``trigger``: the node
  then runs once generation has finished, so the summary covers that run.
"""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

try:
    from ..h3_attention import H3AttentionController, AttentionMetrics
except ImportError:  # installed as a top-level package (pip)
    from h3_attention import H3AttentionController, AttentionMetrics

logger = logging.getLogger(__name__)


class H3AttentionDebugNode:
    """
    ComfyUI Node: Debug and visualize attention metrics.

    Connect to controller node to capture metrics during generation.
    Outputs metrics summary and can save to file.
    """

    def __init__(self):
        self._controller: Optional[H3AttentionController] = None
        self._log_to_console = True
        self._save_to_file = False
        self._output_path = "h3_attention_metrics.json"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {},
            "optional": {
                "controller": ("H3_ATTENTION_CONTROLLER",),
                "log_to_console": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Print metrics to console"},
                ),
                "save_to_file": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Save metrics to JSON file"},
                ),
                "output_path": (
                    "STRING",
                    {"default": "h3_attention_metrics.json", "tooltip": "Output file path"},
                ),
                "trigger": (
                    "*",
                    {
                        "tooltip": "Optional: connect any output produced after sampling so "
                        "this node runs when generation has finished."
                    },
                ),
            },
        }

    RETURN_TYPES = ("H3_ATTENTION_DEBUG", "STRING")
    RETURN_NAMES = ("debug_node", "metrics_summary")
    FUNCTION = "setup_debug"
    CATEGORY = "MiniMax H3/Attention"
    OUTPUT_NODE = True

    def setup_debug(
        self,
        controller: Optional[H3AttentionController] = None,
        log_to_console: bool = True,
        save_to_file: bool = False,
        output_path: str = "h3_attention_metrics.json",
        trigger: Any = None,
    ) -> Tuple[Any, str]:
        """Register the controller and report what it has recorded so far."""
        del trigger  # only orders this node after whatever produced it

        self._log_to_console = log_to_console
        self._save_to_file = save_to_file
        self._output_path = output_path

        if controller is not None:
            self.register_controller(controller)

        summary = self.get_summary()
        if self._save_to_file and self.get_metrics_history():
            self.save_metrics()
        if self._log_to_console and self._controller is not None:
            print(f"[H3-Attention] summary: {summary}")

        return (self, summary)

    def register_controller(self, controller: H3AttentionController):
        """Print (and optionally save) every metric the controller records."""
        self._controller = controller
        if getattr(controller, "_h3_debug_node", None) is self:
            return  # already hooked: hooking twice would print every line twice
        controller._h3_debug_node = self
        original_record = controller.record_metrics

        def hooked_record(metrics: AttentionMetrics):
            original_record(metrics)
            if self._log_to_console:
                print(
                    f"[H3-Attention] step={metrics.step:3d} "
                    f"layer={metrics.layer_idx:2d} "
                    f"ref_aff={metrics.reference_affinity:.3f} "
                    f"prompt_aff={metrics.prompt_affinity:.3f} "
                    f"temp_aff={metrics.temporal_affinity:.3f} "
                    f"bias={metrics.applied_bias_mean:.3f}"
                )
            if self._save_to_file:
                try:
                    self.save_metrics()
                except OSError:
                    logger.warning("h3-attention: could not write %s", self._output_path)

        controller.record_metrics = hooked_record

    def get_summary(self) -> str:
        """Get metrics summary as JSON string."""
        if self._controller is None:
            return json.dumps({"error": "No controller registered"}, indent=2)

        summary = self._controller.get_metrics_summary()
        if not summary:
            summary = {
                "steps_recorded": 0,
                "note": "metrics are recorded only with debug_attention or adaptive_mode enabled",
            }
        return json.dumps(summary, indent=2)

    def get_metrics_history(self) -> List[Dict]:
        """Metrics of the controller's current (or last) sampling run."""
        if self._controller is None:
            return []
        return [m.to_dict() for m in self._controller.state.metrics_history]

    def save_metrics(self, path: Optional[str] = None):
        """Save metrics to file."""
        path = path or self._output_path
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.get_metrics_history(), f, indent=2)

    def clear(self):
        """Clear the controller's recorded metrics."""
        if self._controller is not None:
            self._controller.state.metrics_history.clear()
