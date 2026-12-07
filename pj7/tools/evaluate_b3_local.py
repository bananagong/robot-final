"""Reproducible local development evaluation of the released B3 policy.

Run in the repository's Ubuntu venv. Each new run requires a new output folder.
This is a development check, not the repository's locked final evaluation.
"""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import traceback
import zipfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def describe(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def aggregate(rows):
    successes = [r for r in rows if r["success"]]
    return {"completed_episodes": len(rows), "successes": len(successes),
            "success_rate": len(successes) / len(rows) if rows else None,
            "qualified_successes": sum(r["qualified_success"] for r in rows),
            "termination_counts": dict(Counter(r["termination"] for r in rows)),
            "observed_outcome_counts": dict(Counter(r["outcome"] for r in rows)),
            "success_completion_steps": describe([r["completion_steps"] for r in successes]),
            "success_simulated_seconds": describe([r["completion_seconds"] for r in successes])}


def save_summary(output, rows, planned, colors, elapsed, errors=0):
    summary = {"evaluation_type": "local_development", "planned_episodes": planned,
               "complete": len(rows) == planned and not errors,
               "execution_errors": errors, "not_completed": planned - len(rows),
               "elapsed_wall_seconds": elapsed, "overall": aggregate(rows),
               "by_color": {color: aggregate([r for r in rows if r["color"] == color])
                            for color in colors},
               "statistical_unit": "layout; three color episodes per layout are grouped",
               "interpretation": "Partial results use completed episodes only. Do not report them as the planned full run."}
    save_json(output / "summary.json", summary)
    if rows:
        with (output / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    overall = summary["overall"]
    rate = f'{overall["success_rate"]:.2%}' if rows else "N/A"
    mean = overall["success_completion_steps"]["mean"]
    lines = [f'Run complete: {summary["complete"]}',
             f'Completed / planned: {len(rows)} / {planned}',
             f'Success: {overall["successes"]}/{len(rows)} ({rate})',
             f'Mean completion steps (successful episodes only): {mean}',
             f'Terminations: {overall["termination_counts"]}',
             f'Execution errors: {errors}',
             'This is a local development evaluation; historical training overlap is not verified.',
             'See protocol.json for the fixed task criterion and sampling rules.']
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/home/banus/colorlift-b3"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--layouts", type=int, default=30)
    parser.add_argument("--suite-seed", type=int, default=6119)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.layouts <= 1000 or not 0 <= args.suite_seed <= 30000 or args.gpu < 0:
        parser.error("Require 1..1000 layouts, suite seed 0..30000 and a nonnegative physical GPU.")
    root = args.repo.expanduser().resolve()
    checkpoint_path = (args.checkpoint or root / "models/main_frozen_reference_seed44/policy.pt").resolve()
    if not (root / "colorlift").is_dir() or not checkpoint_path.is_file():
        parser.error("Repository or checkpoint missing; use the installed B3 repository and downloaded policy.")
    checkpoint_hash = digest(checkpoint_path)
    manifest = json.loads((root / "publication/release_manifest.json").read_text(encoding="utf-8"))
    if checkpoint_hash not in {item["sha256"] for item in manifest["models"]}:
        parser.error("Checkpoint hash is absent from the original release manifest.")
    output = (args.output or root / "outputs" / ("local_baseline_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if output.exists():
        parser.error("Output folder already exists. Choose a new folder to preserve the previous run.")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_EGL_DEVICE_ID=str(args.gpu),
                      MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    from colorlift.broad_act import runtime
    from colorlift.broad_act.model import load_policy
    from colorlift.broad_v2.layouts import Proposals
    from colorlift.broad_v2.spec import WORKSPACE, VALID, REGIONS
    from colorlift.conditional import configuration

    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    torch.set_num_threads(1)
    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    colors = ("red", "yellow", "blue")
    cfg = replace(configuration()[0], horizon=220)
    proposals = Proposals(args.suite_seed, "uniform", suite="local_development")
    layouts, seen, rejected = [], set(), Counter()
    while len(layouts) < args.layouts:
        if proposals.index >= 65536:
            parser.error("Could not generate enough distinct layouts within the fixed proposal budget.")
        layout, reason = proposals.next()
        if reason:
            rejected[reason] += 1
        elif layout["geometry_id"] in seen:
            rejected["duplicate_geometry"] += 1
        else:
            seen.add(layout["geometry_id"])
            layouts.append(layout)

    source_paths = sorted({p for folder in ("colorlift", "lift_act") for p in (root / folder).rglob("*.py")})
    for relative in ("experiments/colorlift_v1/config.json", "experiments/colorlift_short_expert_v1/expert_config.json",
                     "publication/release_manifest.json"):
        source_paths.append(root / relative)
    source_hashes = {str(p.relative_to(root)): digest(p) for p in source_paths}
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "numpy", "scipy", "mujoco", "robosuite", "imageio", "Pillow")}
    output.mkdir(parents=True)
    save_json(output / "layouts.json", layouts)
    save_json(output / "protocol.json", {
        "version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "local_development_not_locked_final", "suite_seed": args.suite_seed,
        "layout_count": len(layouts), "colors": colors, "planned_episodes": len(layouts) * len(colors),
        "historical_training_overlap": "not verified; do not claim clean all-history held-out generalization",
        "sampling": {"generator": "broad_v2.layouts.Proposals", "category": "uniform",
                     "suite": "local_development", "workspace_half_extent_m": WORKSPACE,
                     "yaw_range_rad": [-0.35, 0.35], "geometric_validity": VALID,
                     "excluded_spatial_regions": REGIONS, "rejected_proposals": dict(rejected),
                     "attempted_proposals": proposals.index,
                     "selection": "geometry only, no policy-success filtering; no IK/visibility prevalidation"},
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
        "layouts_sha256": digest(output / "layouts.json"), "config": asdict(cfg),
        "criterion": "Existing environment: correct target lift >0.04m relative to settled initial height; stable contact and drift limits for 2 consecutive seconds; no wrong-color grasp.",
        "metric_policy": "Task successes/all completed episodes; completion steps and simulated seconds only for successes; wrong-color, timeout and early failures separate. Execution errors mark run incomplete.",
        "controller": "original EventExecutor efficiency", "query_intervals": [4, 2, 1, 4],
        "video_policy": "save every episode", "random_seed": 2026, "physical_gpu": args.gpu,
        "gpu_name": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "package_versions": versions, "source_sha256": source_hashes,
        "evaluator_sha256": digest(Path(__file__)), "statistical_unit": "geometry_id; three color episodes are paired"})
    with zipfile.ZipFile(output / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for p in source_paths:
            archive.write(p, str(p.relative_to(root)))
        archive.write(Path(__file__), "local_tools/evaluate_b3_local.py")
    planned = len(layouts) * len(colors)
    print(f"Layouts={len(layouts)}, colors=3, planned episodes={planned}", flush=True)
    print(f"Output: {output}", flush=True)
    runtime.RUN = output
    started, rows, env = time.monotonic(), [], None
    save_summary(output, rows, planned, colors, 0)
    current = {"stage": "load_model_and_environment"}
    try:
        model, checkpoint = load_policy(checkpoint_path)
        env = runtime.make_env(args.gpu)
        if asdict(env.config) != asdict(cfg):
            raise RuntimeError("Runtime configuration differs from the saved protocol.")
        for index, layout in enumerate(layouts):
            for color in colors:
                current = {"layout_index": index, "color": color, "geometry_id": layout["geometry_id"]}
                folder = output / "episodes" / f"layout_{index:03d}" / color
                result = runtime.episode(env, layout, color, folder, "B3_frozen_local", model,
                                         checkpoint, controller="original", representative=True)
                success, wrong = bool(result["success"]), bool(result["wrong_color_grasp"])
                steps = int(result["control_steps"])
                termination = "success" if success else "wrong_color" if wrong else "timeout" if steps >= cfg.horizon else "early_failure"
                row = {"layout_index": index, "geometry_id": layout["geometry_id"], "seed": layout["seed"],
                       "color": color, "success": success, "qualified_success": success and bool(result["eligible"]),
                       "termination": termination, "outcome": result["outcome"], "control_steps": steps,
                       "completion_steps": steps if success else None,
                       "completion_seconds": steps / cfg.hz if success else None,
                       "max_lift_m": result.get("max_lift_m"), "max_hold_streak": result.get("max_hold_streak"),
                       "rejection_reasons": json.dumps(result.get("rejection_reasons", [])),
                       "episode_directory": str(folder.relative_to(output))}
                rows.append(row)
                summary = save_summary(output, rows, planned, colors, time.monotonic() - started)
                overall = summary["overall"]
                print(f'[{len(rows):03d}/{planned}] layout={index:03d} color={color:6s} '
                      f'{termination:13s} steps={steps:3d} success={overall["successes"]}/{len(rows)} '
                      f'({overall["success_rate"]:.2%})', flush=True)
    except BaseException as exc:
        save_json(output / "execution_error.json", {"current": current, "exception": repr(exc),
                                                    "traceback": traceback.format_exc()})
        save_summary(output, rows, planned, colors, time.monotonic() - started, errors=1)
        raise
    finally:
        if env is not None:
            env.close()
    print((output / "summary.txt").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
