"""Download one frozen Vision-ACT checkpoint or record one Push-T rollout.

Place this helper beside reproduce.py. It never invokes training.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parent


def card():
    return json.loads((ROOT / "models.json").read_text(encoding="utf-8"))["full-vision"]


def verified_checkpoint():
    from download_assets import sha

    spec = card()
    checkpoint = ROOT / spec["checkpoint"]
    if not checkpoint.is_file():
        raise SystemExit("Download the model first: python preview_pusht.py --download-only")
    if sha(checkpoint) != spec["sha256"]:
        raise SystemExit("Checkpoint SHA256 mismatch. Run --download-only again.")
    return checkpoint


def download():
    from download_assets import SafeRedirect, asset_request, fetch_release, sha

    spec = card()
    manifest = json.loads((ROOT / "assets-manifest.json").read_text(encoding="utf-8"))
    asset = next(a for a in manifest["assets"] if a.get("path") == spec["checkpoint"])
    if asset["sha256"] != spec["sha256"]:
        raise SystemExit("Model card and asset manifest disagree.")
    dest = ROOT / spec["checkpoint"]
    if dest.is_file() and sha(dest) == spec["sha256"]:
        print("WEIGHT_OK:", dest, flush=True)
        return
    opener = urllib.request.build_opener(SafeRedirect())
    release, token = fetch_release(opener, manifest)
    remote = next(a for a in release["assets"] if a["name"] == asset["name"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".pt.partial")
    print(f"Downloading only full-vision: {asset['size'] / 1e6:.1f} MB", flush=True)
    for attempt in range(3):
        try:
            received, last_report = 0, -1
            with opener.open(asset_request(remote, token), timeout=180) as response:
                with partial.open("wb") as target:
                    while chunk := response.read(4 * 1024 * 1024):
                        target.write(chunk)
                        received += len(chunk)
                        percent = int(received * 100 / asset["size"])
                        if percent >= last_report + 5:
                            print(f"Download {percent}% ({received / 1e6:.1f} MB)", flush=True)
                            last_report = percent
            if partial.stat().st_size != asset["size"] or sha(partial) != spec["sha256"]:
                raise RuntimeError("Downloaded checkpoint size or SHA256 mismatch")
            partial.replace(dest)
            print("WEIGHT_OK:", dest, flush=True)
            return
        except Exception:
            if attempt == 2:
                raise
            print("Download failed; restarting attempt", attempt + 2, flush=True)
            time.sleep(2)


def record(args):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import imageio_ffmpeg
    import numpy as np
    import torch
    from act_v2.full_random_env import CAMERAS, make_full_env, observe_full
    from act_v2.full_random_vision import FullVisionACTPolicy

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = card()
    policy = FullVisionACTPolicy(
        checkpoint_path=verified_checkpoint(), weight_kind="ema", **spec["inference"]
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.out or ROOT / "preview_videos" / f"seed_{args.seed}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    video_path = output / "preview.mp4"
    env = make_full_env(images=True)
    writer = None
    peak_coverage, max_tilt, steps = 0.0, 0.0, 0
    termination = "horizon"

    def frame():
        return np.ascontiguousarray(np.concatenate([
            env.sim.render(width=320, height=320, camera_name=name)[::-1].copy()
            for name in CAMERAS
        ], axis=1))

    try:
        env.reset_task(args.seed)
        policy.reset(args.seed)
        torch.manual_seed(args.seed)
        writer = imageio_ffmpeg.write_frames(
            str(video_path), (640, 320), fps=10, codec="libx264",
            pix_fmt_in="rgb24", pix_fmt_out="yuv420p", ffmpeg_log_level="error",
        )
        writer.send(None)
        writer.send(frame())
        for step in range(1, 2401):
            # Preserve the archived dual 128x128 RGB + robot XY policy boundary.
            observation = observe_full(env)
            env.move(policy.action(observation))
            metrics = env.metrics()
            steps = step
            peak_coverage = max(peak_coverage, metrics["coverage"])
            max_tilt = max(max_tilt, metrics["tilt"])
            terminal = (
                metrics["coverage"] >= 0.95 or metrics["tilt"] > 0.2
                or metrics["z"] < 0.79 or abs(env.xy()).max() > 0.35
            )
            if step % 2 == 0 or terminal:
                writer.send(frame())
            if step % 100 == 0 or terminal:
                print(f"step={step} coverage={metrics['coverage']:.3f}", flush=True)
            if terminal:
                termination = "coverage" if metrics["coverage"] >= 0.95 else "safety_limit"
                break
    finally:
        try:
            if writer is not None:
                writer.close()
        finally:
            env.close()
    result = {
        "seed": args.seed, "model": "full-vision", "checkpoint_sha256": spec["sha256"],
        "success": bool(peak_coverage >= 0.95 and max_tilt < 0.2),
        "steps": steps, "max_coverage": peak_coverage, "max_tilt": max_tilt,
        "termination": termination, "control_hz": 20, "video_fps": 10,
        "video": str(video_path), "inference": spec["inference"],
    }
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print("VIDEO:", video_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--seed", type=int, default=30200000)
    parser.add_argument("--out", type=Path, help="New output directory; must not exist")
    args = parser.parse_args()
    if args.download_only:
        download()
    else:
        record(args)


if __name__ == "__main__":
    main()
