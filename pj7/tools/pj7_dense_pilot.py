"""Small development pilot: frozen B3 vs a simulator-state expert in close scenes.

Upload to the repository's scripts/ directory and run in its Python venv.
No model is trained here, and no historical experiment directory is modified.
All failed attempts are retained. Expert truth is never supplied to B3.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/mnt/workspace/pj7/colorlift-b3"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--per-group", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2411)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run only the first layout/color with both actors")
    args = parser.parse_args()
    if args.gpu < 0 or not 1 <= args.per_group <= 10 or not 0 <= args.seed <= 30000:
        parser.error("Require gpu>=0, per-group 1..10 and seed 0..30000")
    root = args.repo.resolve()
    checkpoint_path = root / "models/main_frozen_reference_seed44/policy.pt"
    if not checkpoint_path.exists():
        parser.error("Missing models/main_frozen_reference_seed44/policy.pt")
    digest = sha(checkpoint_path)
    release = json.loads((root / "publication/release_manifest.json").read_text())
    if digest not in {m["sha256"] for m in release["models"]}:
        parser.error("Checkpoint SHA256 differs from release manifest")
    output = (args.output or root / "experiments" / ("pj7_dense_pilot_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if output.exists():
        parser.error("Output already exists; use a new directory")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_EGL_DEVICE_ID=str(args.gpu),
                      MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    sys.path.insert(0, str(root))
    import numpy as np
    import torch
    from colorlift.broad_act import runtime
    from colorlift.broad_act.model import load_policy
    from colorlift.broad_v2 import rollout
    from colorlift.broad_v2.layouts import footprint_gap
    colors = ("red", "yellow", "blue")
    if not torch.cuda.is_available():
        parser.error("CUDA is not available")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(args.seed)
    layouts = []
    # These are center distances, not face-to-face gaps. Rotated footprint gaps
    # are measured independently and included in each saved layout.
    groups = {"close": (.054, .062), "medium": (.070, .080), "wide": (.10, .12)}
    attempts = Counter()
    for name, bounds in groups.items():
        for n in range(args.per_group):
            for proposal in range(10000):
                attempts[name] += 1
                center = rng.uniform(-.025, .025, 2)
                angle = rng.uniform(-np.pi, np.pi)
                distance = rng.uniform(*bounds)
                offset = distance / 2 * np.array([np.cos(angle), np.sin(angle)])
                xy = np.array([center-offset, center+offset, rng.uniform(-.13, .13, 2)])
                yaw = rng.uniform(-.20, .20, 3)
                if min(np.linalg.norm(xy[2]-xy[i]) for i in (0, 1)) < .10:
                    continue
                gap = float(footprint_gap(xy, yaw))
                if gap < .003:
                    continue
                gid = hashlib.sha256(xy.tobytes() + yaw.tobytes()).hexdigest()
                seed = args.seed * 10000 + len(layouts)
                layouts.append({"seed": seed, "level": "pj7_dense_dev", "suite": "pj7_dense_dev",
                    "category": name, "xy": xy.tolist(), "yaw": yaw.tolist(),
                    "colors_by_slot": rng.permutation(colors).tolist(), "geometry_id": gid,
                    "scenario_id": gid[:16], "rendering_seed": seed+1,
                    "color_assignment_index": 0, "close_pair_slots": [0, 1],
                    "pair_center_distance_m": float(distance), "minimum_footprint_gap_m": gap})
                break
            else:
                raise RuntimeError("Could not sample a valid close-pair layout")
    output.mkdir(parents=True)
    save(output / "layouts.json", layouts)
    sources = ["colorlift/broad_act/runtime.py", "colorlift/broad_v2/rollout.py",
               "colorlift/event_control.py", "colorlift/env.py"]
    planned = 2 if args.smoke else len(layouts)*6
    save(output / "protocol.json", {"purpose": "development pilot, not final evaluation or training", "smoke_subset":args.smoke,
        "created_at": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "layouts": len(layouts), "planned_episodes": planned,
        "group_center_distance_m": groups, "proposal_attempts": dict(attempts),
        "colors_per_layout": colors, "actors": ["B3_frozen", "state_expert"],
        "expert": "simulator target position labels + original EventExecutor; privileged demo teacher only",
        "B3": "original RGB/proprio/color input, no object truth supplied to controller",
        "success": "original correct target lift>4cm, stable/contact/drift conditions for2s",
        "frame_selection": "only successful contact-qualified expert episodes are demonstration candidates; keep all failures",
        "limitation": "tiny pilot; estimate feasibility, do not claim generalization or improvement",
        "checkpoint_sha256": digest, "layouts_sha256": sha(output/"layouts.json"),
        "pilot_sha256": sha(Path(__file__)), "source_sha256": {name: sha(root/name) for name in sources}})
    runtime.RUN = output
    rollout.RUN = output
    print(f"Pilot: {planned} episodes; smoke subset={args.smoke}", flush=True)
    print(f"Output: {output}", flush=True)
    rows = []
    env = None
    started = time.monotonic()
    current = None
    try:
        model, checkpoint = load_policy(checkpoint_path)
        env = runtime.make_env(args.gpu)
        for index, layout in enumerate(layouts):
            for color in colors:
                if args.smoke and (index != 0 or color != colors[0]):
                    continue
                slot = layout["colors_by_slot"].index(color)
                xy = np.asarray(layout["xy"])
                nearest = min(float(np.linalg.norm(xy[slot]-p)) for j,p in enumerate(xy) if j != slot)
                for actor in ("B3_frozen", "state_expert"):
                    current = {"layout":index,"color":color,"actor":actor}
                    folder = output / "episodes" / f"layout_{index:03d}" / color / actor
                    if actor == "B3_frozen":
                        result = runtime.episode(env,layout,color,folder,actor,model,checkpoint,controller="original",representative=True)
                    else:
                        result = rollout.episode(env,layout,color,folder,"old_expert",save_data=True)
                    row = {**current,"group":layout["category"],"geometry_id":layout["geometry_id"],
                           "target_is_in_close_pair":slot in (0,1),"target_nearest_center_m":nearest,
                           "success":bool(result["success"]),"contact_qualified":bool(result["eligible"]),
                           "wrong_color":bool(result["wrong_color_grasp"]),"control_steps":result["control_steps"],
                           "completion_steps":result["control_steps"] if result["success"] else None,
                           "demo_candidate":actor=="state_expert" and bool(result["success"]) and bool(result["eligible"]),
                           "directory":str(folder.relative_to(output))}
                    rows.append(row)
                    save(output/"episodes.json",rows)
                    print(f'[{len(rows):02d}/{planned}] {layout["category"]} {color} {actor}: success={row["success"]}, contact={row["contact_qualified"]}, steps={row["control_steps"]}',flush=True)
        summaries = {}
        for actor in ("B3_frozen", "state_expert"):
            selected = [r for r in rows if r["actor"]==actor]
            success = [r for r in selected if r["success"]]
            close = [r for r in selected if r["target_is_in_close_pair"]]
            summaries[actor] = {"attempts":len(selected),"successes":len(success),
                "success_rate":len(success)/len(selected),"close_pair_target_successes":sum(r["success"] for r in close),
                "close_pair_target_attempts":len(close),
                "mean_completion_steps_success_only":float(np.mean([r["completion_steps"] for r in success])) if success else None,
                "wrong_colors":sum(r["wrong_color"] for r in selected)}
        summary = {"complete":len(rows)==planned,"smoke_subset":args.smoke,"actors":summaries,"demo_candidates":sum(r["demo_candidate"] for r in rows),
                   "wall_seconds":time.monotonic()-started,"output":str(output)}
        save(output/"summary.json",summary)
        print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    except BaseException as exc:
        save(output/"execution_error.json",{"current":current,"exception":repr(exc),"completed_episodes":len(rows)})
        raise
    finally:
        if env is not None:env.close()


if __name__ == "__main__":
    main()
