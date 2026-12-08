import numpy as np

from .config import COLORS, PHASES


def state_dim():
    """机器人状态维数：7 关节 + 2 夹爪 + 3 EEF + 5 相位 one-hot + 3 颜色 one-hot。"""
    return 7 + 2 + 3 + len(PHASES) + 3


def action_dim():
    """动作维数：XYZ 目标(3) + 相位 logits(5)。夹爪由相位决定，与原 B3 一致。"""
    return 3 + len(PHASES)


def policy_state(obs, phase: int, target_color: str):
    """与 B3 的 policy_state 同构，只是相位 one-hot 从 4 维变 5 维。"""
    phase = int(np.clip(phase, 0, len(PHASES) - 1))
    return np.r_[
        obs["robot0_joint_pos"],
        obs["robot0_gripper_qpos"],
        obs["robot0_eef_pos"],
        np.eye(len(PHASES))[phase],
        np.eye(3)[COLORS.index(target_color)],
    ].astype(np.float32)


