"""Place 数据集：读取 npz episode，构造 (state, image, action-chunk) 批次。

数据格式与 B3 相同，只有两处维度变化：

    states  16 维 -> 20 维（相位 one-hot 从 4 段变 5 段）
    actions  7 维 ->  8 维（xyz + 5 段相位 one-hot）

每个 episode 文件包含 states / images / masks / actions / osc_actions /
metadata；只把 outcome == "placed" 的 episode 用作训练数据。
"""
import json
from pathlib import Path
import numpy as np

from colorlift.config import COLORS

from .config import PHASES


def episode_arrays(path):
    with np.load(Path(path), allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files if key != "metadata"}, json.loads(str(data["metadata"]))


class PlaceDataset:
    """与 colorlift.data.Dataset 对齐，只是状态/动作维度不同。"""

    def __init__(self, paths, stats=None, split="train"):
        states, images, masks, actions, ends, colors = [], [], [], [], [], []
        offset = 0
        for path in paths:
            arrays, metadata = episode_arrays(path)
            if metadata.get("outcome") != "placed":
                continue
            n = len(arrays["states"])
            if n == 0:
                continue
            states.append(arrays["states"])
            images.append(arrays["images"])
            if "masks" in arrays: masks.append(arrays["masks"])
            actions.append(arrays["actions"])
            labels = arrays["colors"]
            end = n - 1
            boundaries = [0] * n
            for idx in reversed(range(n)):
                if idx + 1 < n and labels[idx] != labels[idx+1]: end = idx
                boundaries[idx] = offset + end
            ends.extend(boundaries)
            colors.extend(labels)
            offset += n
        if not states:
            raise RuntimeError(f"{split}: 没有可用的 'placed' episode")
        self.split = split
        self.states = np.concatenate(states).astype(np.float32)
        self.images = np.concatenate(images)
        self.masks = np.concatenate(masks) if masks else None
        self.actions = np.concatenate(actions).astype(np.float32)
        self.ends = np.asarray(ends, dtype=np.int64)
        self.colors = np.asarray(colors, dtype=np.int64)
        self.stats = stats or {
            "state_mean": self.states.mean(0),
            "state_std": self.states.std(0).clip(0.01),
            "xyz_mean": self.actions[:, :3].mean(0),
            "xyz_std": self.actions[:, :3].std(0).clip(0.01),
        }
        self.states = ((self.states - self.stats["state_mean"]) / self.stats["state_std"]).astype(np.float32)
        self.actions = self.actions.copy()
        self.actions[:, :3] = (self.actions[:, :3] - self.stats["xyz_mean"]) / self.stats["xyz_std"]

    def __len__(self):
        return len(self.states)

    def batch(self, indices, chunk, variant="rgb", device="cuda"):
        future = np.asarray(indices)[:, None] + np.arange(chunk)
        final = self.ends[np.asarray(indices), None]
        pad = future > final
        future = np.minimum(future, final)
        if variant == "rgb":
            image = self.images[np.asarray(indices)]
        elif variant == "mask":
            image = self.masks[np.asarray(indices)]
        else:
            image = np.concatenate([self.images[np.asarray(indices)], self.masks[np.asarray(indices)]], axis=-1)
        return {
            "states": _tensor(self.states[np.asarray(indices)], device),
            "image": _tensor(image.transpose(0, 1, 4, 2, 3).copy(), device).float() / 255.0,
            "actions": _tensor(self.actions[future], device),
            "pad": _tensor(pad, device),
            "colors": _tensor(self.colors[np.asarray(indices)], device),
        }

    def validation_batch(self, count=256, seed=2026):
        rng = np.random.default_rng(seed)
        return rng.integers(0, len(self.states), size=min(count, len(self.states)))


def _tensor(value, device):
    import torch
    return torch.as_tensor(value, device=device)


def split_paths(directory, split):
    """按文件名前缀划分，与 B3 的 train_NNN.npz / val_NNN.npz 一致。"""
    root = Path(directory)
    paths = sorted(p for p in root.glob(f"{split}_*.npz"))
    if not paths:
        raise FileNotFoundError(f"{root} 下没有 {split}_*.npz")
    return paths
