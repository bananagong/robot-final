"""用可解释的脚本完成一次 Lift，验证示范生成流程；本程序不使用 ACT。"""

import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true", help="打开仿真窗口")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--record-dir", type=Path, help="额外保存可用于模仿学习的对齐轨迹")
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()
    if args.image_size < 64:
        parser.error("image-size 至少为 64")
    if args.record_dir is not None:
        args.record_dir.mkdir(parents=True, exist_ok=True)
        if any(args.record_dir.iterdir()):
            parser.error("record-dir 已有文件，请选择新的录制目录")
    os.environ["MUJOCO_GL"] = "glfw" if args.viewer else "osmesa"
    if args.viewer:
        os.environ.pop("PYOPENGL_PLATFORM", None)
    else:
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"

    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation
    import robosuite

    output = Path(__file__).resolve().parents[1] / "results" / "scripted_demo"
    output.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    config = robosuite.load_composite_controller_config(robot="Panda")
    config["body_parts"]["right"]["input_ref_frame"] = "world"
    env = robosuite.make(
        env_name="Lift", robots="Panda", controller_configs=config,
        has_renderer=args.viewer, has_offscreen_renderer=True,
        renderer="mjviewer" if args.viewer else "mujoco",
        use_camera_obs=True, camera_names=["agentview", "frontview"],
        camera_heights=args.image_size, camera_widths=args.image_size,
        control_freq=20, horizon=400, ignore_done=True,
    )
    trace = []
    stages = [("hover", 50), ("descend", 65), ("close", 35), ("lift", 70), ("hold", 30)]
    sustained = 0
    longest = 0
    strict_sustained = 0
    recording = {key: [] for key in ["images", "qpos", "action", "next_qpos", "expert_cube_pos", "success_after", "stage"]}

    def qpos(observation):
        return np.concatenate([observation["robot0_joint_pos"], observation["robot0_gripper_qpos"]]).astype(np.float32)

    try:
        obs = env.reset()
        initial_state = env.sim.get_state().flatten().copy()
        initial_xml = env.sim.model.get_xml() if args.record_dir is not None else None
        table_height = float(env.model.mujoco_arena.table_offset[2])
        orientation = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
        initial_cube = obs["cube_pos"].copy()
        grasp = None
        lift_target = None
        Image.fromarray(np.flipud(obs["frontview_image"])).save(output / f"before_seed{args.seed}.png")
        print("脚本示范：悬停 → 下降 → 闭合夹爪 → 抬起 → 保持。", flush=True)
        print("动作由脚本规划；这不是 ACT 模型的测试结果。", flush=True)
        for stage, duration in stages:
            print("阶段：", stage, flush=True)
            if stage == "close":
                grasp = obs["robot0_eef_pos"].copy()
            if stage == "lift":
                lift_target = grasp + np.array([0.0, 0.0, 0.16])
            for _ in range(duration):
                started = time.monotonic()
                if stage == "hover":
                    target = obs["cube_pos"] + np.array([0.0, 0.0, 0.12])
                elif stage == "descend":
                    target = obs["cube_pos"] + np.array([0.0, 0.0, 0.005])
                elif stage == "close":
                    target = grasp
                else:
                    target = lift_target
                action = np.zeros(env.action_dim)
                action[:3] = np.clip(0.5 * (target - obs["robot0_eef_pos"]) / 0.05, -0.6, 0.6)
                current = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
                rotation_error = Rotation.from_matrix(orientation @ current.T).as_rotvec()
                action[3:6] = np.clip(0.5 * rotation_error / 0.5, -0.5, 0.5)
                action[-1] = -1.0 if stage in {"hover", "descend"} else 1.0
                if args.record_dir is not None:
                    # 必须在 env.step 前保存 obs_t，与本时刻 action_t 对齐。
                    recording["images"].append(np.flipud(obs["agentview_image"]).copy())
                    recording["qpos"].append(qpos(obs))
                    recording["action"].append(action.astype(np.float32))
                    recording["expert_cube_pos"].append(obs["cube_pos"].astype(np.float32))
                    recording["stage"].append(stage)
                obs, reward, done, info = env.step(action)
                success = bool(env._check_success())
                sustained = sustained + 1 if success else 0
                longest = max(longest, sustained)
                strict_sustained = strict_sustained + 1 if obs["cube_pos"][2] > table_height + 0.10 else 0
                if args.record_dir is not None:
                    recording["next_qpos"].append(qpos(obs))
                    recording["success_after"].append(success)
                trace.append({
                    "step": len(trace) + 1, "stage": stage,
                    "cube_pos": obs["cube_pos"].tolist(),
                    "eef_pos": obs["robot0_eef_pos"].tolist(),
                    "action": action.tolist(), "environment_success": success,
                })
                if args.viewer:
                    env.render()
                    time.sleep(max(0.0, 1 / 20 - (time.monotonic() - started)))
        Image.fromarray(np.flipud(obs["frontview_image"])).save(output / f"after_seed{args.seed}.png")
        # 本阶段仅验证脚本是否能生成示范，不计入未来 ACT 的测试集结果。
        result = {
            "method": "scripted state-based demonstrator; not ACT",
            "seed": args.seed, "steps": len(trace), "control_hz": 20,
            "initial_cube_position": initial_cube.tolist(),
            "final_cube_position": obs["cube_pos"].tolist(),
            "height_gain_m": float(obs["cube_pos"][2] - initial_cube[2]),
            "environment_success_at_end": bool(env._check_success()),
            "longest_success_steps": longest,
            "longest_success_seconds": longest / 20,
            "success_definition": "robosuite Lift: cube center z > table surface z + 0.04 m",
            "privileged_expert_inputs": ["cube_pos", "robot0_eef_pos", "robot0_eef_quat"],
            "policy_training_performed": False,
            "accepted_as_training_demo": bool(env._check_success() and strict_sustained >= 20),
            "acceptance_rule": "cube center > table surface + 0.10 m throughout final 20 control steps (1 second)",
            "final_strict_hold_steps": strict_sustained,
        }
        (output / f"summary_seed{args.seed}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (output / f"trace_seed{args.seed}.json").write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
        if args.record_dir is not None:
            arrays = {key: np.asarray(value) for key, value in recording.items()}
            arrays["seed"] = np.asarray(args.seed, dtype=np.int64)
            arrays["initial_sim_state"] = initial_state
            np.savez_compressed(args.record_dir / "episode.npz", **arrays)
            (args.record_dir / "model.xml").write_text(initial_xml, encoding="utf-8")
            result["recording_contract"] = {
                "policy_inputs": ["images", "qpos"],
                "action_target": "action",
                "time_alignment": "images[t], qpos[t] are observed before action[t]; next_qpos[t] follows action[t]",
                "image_convention": "upright RGB HWC uint8; agentview",
                "qpos": "7 arm joint positions + 2 finger joint positions; float32",
                "action": "world-frame OSC_POSE normalized dx,dy,dz,rx,ry,rz plus gripper (-1 open, +1 close)",
                "expert_only_not_policy_inputs": ["expert_cube_pos", "success_after", "stage", "initial_sim_state"],
            }
            (args.record_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        print("结果目录：", output, flush=True)
    except KeyboardInterrupt:
        print("示范已中止，本次不计为成功结果。", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
