"""批量采集并验证脚本示范，保存动作执行前的图片、状态与动作。"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


SEED_START = {"train": 1000, "val": 2000, "pilot": 10000}
MAX_EPISODES = {"train": 1000, "val": 1000, "pilot": 1000}


def validate(directory, image_size):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    filename = directory / "episode.npz"
    with np.load(filename, allow_pickle=False) as data:
        length = len(data["action"])
        assert length == 250, "轨迹长度异常"
        assert data["images"].shape == (length, image_size, image_size, 3)
        assert data["images"].dtype == np.uint8
        assert data["qpos"].shape == data["next_qpos"].shape == (length, 9)
        assert data["action"].shape == (length, 7)
        assert data["stage"].shape == (length,)
        for key in ["qpos", "next_qpos", "action", "expert_cube_pos"]:
            assert np.isfinite(data[key]).all(), f"{key} 存在非有限值"
        assert np.max(np.abs(data["action"])) <= 1.0 + 1e-6
        assert np.array_equal(data["next_qpos"][:-1], data["qpos"][1:]), "状态转移错位"
        assert int(data["seed"]) == summary["seed"]
        strict_end = summary["final_strict_hold_steps"] >= 20
        assert summary["accepted_as_training_demo"] == bool(summary["environment_success_at_end"] and strict_end)
        assert np.ptp(data["images"][0]) > 0
    with filename.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else None
    if digest is None:
        digest = hashlib.sha256(filename.read_bytes()).hexdigest()
    return {
        "seed": summary["seed"], "directory": directory.name, "steps": length,
        "accepted": summary["accepted_as_training_demo"],
        "height_gain_m": summary["height_gain_m"],
        "final_hold_steps": summary["final_strict_hold_steps"],
        "bytes": filename.stat().st_size, "sha256": digest, "alignment_check": "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=list(SEED_START), default="pilot")
    parser.add_argument("--episodes", type=int, default=3, help="尝试的轨迹条数；失败也计入尝试数")
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.episodes <= MAX_EPISODES[args.split]:
        parser.error("episodes 应为 1 至 1000；种子区间保持互不重叠")
    if args.image_size < 64:
        parser.error("image-size 至少为 64")
    project = Path(__file__).resolve().parents[1]
    folder = project / "data" / "lift" / args.split
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.monotonic()
    script = Path(__file__).with_name("demo_lift.py")
    for index in range(args.episodes):
        seed = SEED_START[args.split] + index
        directory = folder / f"seed_{seed:05d}"
        print(f"\n[{index + 1}/{args.episodes}] {args.split}, seed={seed}", flush=True)
        if (directory / "summary.json").exists() and (directory / "episode.npz").exists():
            print("发现完整轨迹，核验后复用。", flush=True)
        else:
            if directory.exists() and any(directory.iterdir()):
                raise RuntimeError(f"发现未完成录制，请先检查并保留现场：{directory}")
            subprocess.run([
                sys.executable, str(script), "--seed", str(seed),
                "--record-dir", str(directory), "--image-size", str(args.image_size),
            ], check=True)
        row = validate(directory, args.image_size)
        rows.append(row)
        manifest = {
            "split": args.split, "expert": "scripted state-based demonstrator; not ACT",
            "attempted_episodes": len(rows), "accepted_episodes": sum(r["accepted"] for r in rows),
            "policy_inputs": ["images", "qpos"], "action_target": "action",
            "image_size": args.image_size, "control_hz": 20,
            "seed_ranges": {"train": [1000, 1999], "val": [2000, 2999], "test_reserved": [3000, 3999], "pilot": [10000, 10999]},
            "fair_comparison": "The 20-demonstration condition uses a fixed subset of the 50-demonstration training condition.",
            "episodes": rows,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"核验通过；本条可用作训练示范：{row['accepted']}", flush=True)
    print(f"\n采集完成：尝试 {len(rows)} 条，符合成功标准 {sum(r['accepted'] for r in rows)} 条。", flush=True)
    print(f"耗时：{time.monotonic() - started:.1f} 秒；数据目录：{folder}", flush=True)
    print("这是示范数据采集，不是 ACT 的成功率评测。", flush=True)


if __name__ == "__main__":
    main()
