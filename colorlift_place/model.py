"""Place 策略：5 段相位 + 颜色条件，结构与 B3 的 ConditionalACT 对齐。

与 B3 `colorlift.conditional.ConditionalACT` 的差别只在两个维度：

    input  52 -> 56   （状态 16 -> 20，颜色条件不变：32 维 embedding + 4 维像素坐标）
    action  7 ->  8   （xyz 3 + 5 段相位 one-hot）

ResNet-18、DETR-VAE、latent=32、chunk 查询机制全部沿用，不重新发明网络。
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lift_act.model import ACT

from .config import PHASES

VARIANTS = ("rgb", "mask", "rgb_mask")


class PlaceColorVision(nn.Module):
    """从 RGB 里学 4 类像素（背景 + 三色），返回选中颜色的注意力位置。

    与 B3 的 LearnedColorVision 相同，只是不依赖 experiments/ 目录。
    """

    def __init__(self):
        super().__init__()
        self.keys = nn.Sequential(nn.Conv2d(3, 32, 1), nn.ReLU(), nn.Conv2d(32, 32, 1))
        self.bias = nn.Parameter(torch.full((3,), -2.0))

    def forward(self, images, embeddings, target):
        b, v, _, h, w = images.shape
        feature = self.keys(images.reshape(b * v, 3, h, w))
        logits = torch.einsum("bdhw,cd->bchw", feature, embeddings) / np.sqrt(32) + self.bias[None, :, None, None]
        logits = logits.reshape(b, v, 3, h, w)
        probabilities = torch.cat((torch.zeros_like(logits[:, :, :1]), logits), dim=2).softmax(2)[:, :, 1:]
        selected = probabilities.gather(2, target[:, None, None, None, None].expand(b, v, 1, h, w))
        attention = selected.pow(4)
        mass = attention.sum((-2, -1)).clamp_min(1e-6)
        x = torch.linspace(-1, 1, w, device=images.device)
        y = torch.linspace(-1, 1, h, device=images.device)
        uv = torch.stack(((attention * x[None, None, None, None, :]).sum((-2, -1)) / mass,
                          (attention * y[None, None, None, :, None]).sum((-2, -1)) / mass), dim=-1).flatten(1)
        return logits, selected, uv


class PlaceACT(ACT):
    def __init__(self, max_chunk=4, pretrained=False):
        super().__init__(max_chunk, pretrained)
        self.color_embedding = nn.Embedding(3, 32)
        self.recognizer = PlaceColorVision()
        self.net.camera_names = ["color_front", "color_side"]
        # 20-D robot/phase state + 32-D color embedding + 4-D pixel coordinates = 56
        self.net.input_proj_robot_state = nn.Linear(59, 256)
        self.net.encoder_joint_proj = nn.Linear(59, 256)
        self.net.encoder_action_proj = nn.Linear(8, 256)
        self.net.action_head = nn.Linear(256, 8)
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        self.register_buffer("image_mean", torch.tensor(mean).view(1, 1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(std).view(1, 1, 3, 1, 1))

    def forward(self, states, images, colors, actions=None, is_pad=None):
        logits, selected, uv = self.recognizer(images, self.color_embedding.weight, colors)
        conditioned = torch.cat((states, self.color_embedding(colors), uv), dim=-1)
        focused = images * (0.25 + 0.75 * selected)
        out = self.net(conditioned, (focused - self.image_mean) / self.image_std, None, actions, is_pad)
        return out


def loss_components(output, actions, pad, kl_weight=10.0, phase_weight=0.25):
    """XYZ L1 + 相位交叉熵 + KL，与 B3 的权重结构一致。"""
    prediction, _, (mu, logvar) = output
    valid = ~pad
    xyz_l1 = ((prediction[..., :3] - actions[..., :3]).abs() * valid[..., None]).sum() / (valid.sum() * 3).clamp_min(1)
    labels = actions[..., 3:].argmax(-1)
    phase_ce = F.cross_entropy(prediction[..., 3:].transpose(1, 2), labels, reduction="none")
    phase_ce = (phase_ce * valid).sum() / valid.sum().clamp_min(1)
    accuracy = (((prediction[..., 3:].argmax(-1) == labels) & valid).sum() / valid.sum().clamp_min(1)).float()
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
    total = xyz_l1 + phase_weight * phase_ce + kl_weight * kl
    return total, xyz_l1, phase_ce, accuracy, kl


def load_policy(path, device="cuda"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = PlaceACT(checkpoint.get("config", {}).get("max_chunk", 4),
                     pretrained=False).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint
