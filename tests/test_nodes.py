"""
Tests for the ComfyUI nodes (comfyui_nodes/), run without ComfyUI installed.
"""

import json
import logging

from test_native import FakeDiffusion, FakeModelPatcher

from comfyui_nodes.controller_node import H3AttentionControllerNode
from comfyui_nodes.debug_node import H3AttentionDebugNode
from h3_attention import PRESETS, AttentionControlConfig, AttentionMetrics, H3AttentionController


def metric(step: int = 0) -> AttentionMetrics:
    return AttentionMetrics(
        reference_affinity=0.5,
        prompt_affinity=0.25,
        temporal_affinity=0.75,
        applied_bias_mean=0.2,
        step=step,
    )


def run_controller_node(preset="maximum_coherence", schedule="none", settings=None, debug=None):
    model = FakeModelPatcher(FakeDiffusion())
    return H3AttentionControllerNode().install_controller(
        model, preset, schedule, settings=settings, debug_node=debug
    )


# ---------------------------------------------------------------------------
# Controller node
# ---------------------------------------------------------------------------


def test_connected_settings_win_over_preset():
    settings = AttentionControlConfig(reference_strength=0.11).to_dict()
    _, controller = run_controller_node(preset="identity_preservation", settings=settings)
    assert controller.config.reference_strength == 0.11


def test_custom_preset_without_settings_falls_back(caplog):
    with caplog.at_level(logging.WARNING):
        _, controller = run_controller_node(preset="custom")
    assert "needs a connected Settings node" in caplog.text
    assert controller.config.to_dict() == PRESETS["maximum_coherence"].to_dict()


def test_schedule_none_keeps_configured_strengths():
    _, controller = run_controller_node(schedule="none")
    assert controller.schedule is None


def test_schedule_override_is_logged(caplog):
    with caplog.at_level(logging.INFO):
        _, controller = run_controller_node(schedule="balanced")
    assert controller.schedule is not None
    assert "are not used" in caplog.text


def test_model_without_blocks_passes_through():
    model = FakeModelPatcher(FakeDiffusion(with_blocks=False))
    patched, controller = H3AttentionControllerNode().install_controller(
        model, "maximum_coherence", "none"
    )
    assert "patches_replace" not in patched.model_options.get("transformer_options", {})
    assert isinstance(controller, H3AttentionController)


# ---------------------------------------------------------------------------
# Debug node
# ---------------------------------------------------------------------------


def test_debug_node_hooks_the_controller_once(capsys):
    node = H3AttentionDebugNode()
    debug, _ = node.setup_debug()
    _, controller = run_controller_node(debug=debug)
    node.register_controller(controller)  # e.g. the graph re-executes

    controller.record_metrics(metric())

    lines = [ln for ln in capsys.readouterr().out.splitlines() if "step=" in ln]
    assert len(lines) == 1
    assert len(controller.state.metrics_history) == 1


def test_debug_node_saves_each_recorded_metric(tmp_path):
    path = tmp_path / "metrics.json"
    node = H3AttentionDebugNode()
    debug, _ = node.setup_debug(log_to_console=False, save_to_file=True, output_path=str(path))
    _, controller = run_controller_node(debug=debug)

    controller.record_metrics(metric(0))
    controller.record_metrics(metric(1))

    saved = json.loads(path.read_text())
    assert [m["step"] for m in saved] == [0, 1]


def test_debug_node_summary_after_sampling(tmp_path):
    _, controller = run_controller_node()
    node = H3AttentionDebugNode()

    _, summary = node.setup_debug(controller=controller, log_to_console=False)
    assert json.loads(summary)["steps_recorded"] == 0
    assert "debug_attention" in json.loads(summary)["note"]

    controller.record_metrics(metric())
    path = tmp_path / "after.json"
    _, summary = node.setup_debug(
        controller=controller,
        log_to_console=False,
        save_to_file=True,
        output_path=str(path),
        trigger=object(),  # any output produced after sampling
    )
    assert json.loads(summary)["steps_recorded"] == 1
    assert len(json.loads(path.read_text())) == 1


def test_debug_node_without_controller():
    _, summary = H3AttentionDebugNode().setup_debug(log_to_console=False)
    assert "No controller" in summary
