#!/usr/bin/env python3
"""
Benchmark of the Diffusers path: generation time and attention metrics of a
MiniMax H3 Ref2VA pipeline without control and with control presets.

    python examples/benchmark.py --model-path MiniMaxAI/MiniMax-H3 \\
        --reference-dir refs/ --configs baseline maximum_coherence --runs 2

Needs CUDA, ``pip install "h3-attention[diffusers]"`` and the Diffusers weights.
The attention metrics are sampled from block 0 once per step; the baseline has
none because its attention is not wrapped. Visual quality is not scored.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from h3_attention import PRESETS, SCHEDULE_PRESETS, aggregate_metrics, install_controller_on_model

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def load_pipeline(model_path: str, dtype: torch.dtype = torch.bfloat16):
    """The Ref2VA modular pipeline (loads only the ``transformer_ref`` partition)."""
    from diffusers import ModularPipeline

    pipe = ModularPipeline.from_pretrained(model_path, workflow="ref2va")
    pipe.load_components(dtype=dtype)
    return pipe.to("cuda")


def load_references(reference_dir: str) -> List[Any]:
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

    paths = sorted(p for p in Path(reference_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit(f"No reference images in {reference_dir}")
    return [MiniMaxH3ImageReference.from_file(p) for p in paths]


def run_config(pipe, name: str, references: List[Any], args) -> Dict[str, Any]:
    """Generate ``args.runs`` times with one configuration and collect its numbers."""
    controller = None
    if name != "baseline":
        config = PRESETS[name].copy()
        config.debug_attention = True  # sample the attention metrics
        schedule = SCHEDULE_PRESETS[args.schedule] if args.schedule != "none" else None
        controller = install_controller_on_model(pipe, config=config, schedule=schedule)

    times, metrics = [], []
    try:
        for run in range(args.runs):
            seed = args.seed + run
            start = time.perf_counter()
            pipe(
                prompt=args.prompt,
                references=references,
                num_frames=args.num_frames,
                num_inference_steps=args.num_steps,
                generator=torch.Generator().manual_seed(seed),
                output_type="pt",
                output="videos",
            )
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            if controller is not None:
                metrics.extend(controller.state.metrics_history)
            print(f"  {name} seed={seed}: {times[-1]:.1f}s")
    finally:
        if controller is not None:
            controller.uninstall()

    return {
        "config": name,
        "avg_time_seconds": sum(times) / len(times),
        "times": times,
        "metrics": aggregate_metrics(metrics),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-path", required=True, help="Diffusers MiniMax H3 folder or Hub id")
    parser.add_argument("--reference-dir", required=True, help="Folder of reference images")
    parser.add_argument("--prompt", default="The person from the reference dances in a room")
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=["baseline", *PRESETS],
        default=["baseline", "reference_only", "identity_preservation", "maximum_coherence"],
    )
    parser.add_argument("--schedule", choices=["none", *SCHEDULE_PRESETS], default="balanced")
    parser.add_argument("--num-frames", type=int, default=124, help="17 * n + 5")
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", default="benchmark_results.json")
    args = parser.parse_args()

    pipe = load_pipeline(args.model_path)
    references = load_references(args.reference_dir)
    results = [run_config(pipe, name, references, args) for name in args.configs]

    Path(args.output).write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"\nResults saved to {args.output}\n")

    print(f"{'Config':<25} {'Time (s)':>10} {'Ref aff.':>10} {'Prompt aff.':>12} {'Temp aff.':>10}")
    for r in results:
        m = r["metrics"]
        cells = [
            f"{m[k]:.3f}" if k in m else "-"
            for k in ("mean_reference_affinity", "mean_prompt_affinity", "mean_temporal_affinity")
        ]
        print(
            f"{r['config']:<25} {r['avg_time_seconds']:>10.1f} "
            f"{cells[0]:>10} {cells[1]:>12} {cells[2]:>10}"
        )


if __name__ == "__main__":
    main()
