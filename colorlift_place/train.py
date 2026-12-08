"""训练 Place 策略。

与 B3 `colorlift.train` 的差别：数据换成 PlaceDataset（只有 placed episode），
模型换成 PlaceACT（20 维状态 / 8 维动作 / 5 段相位），其余流程一致：
AdamW + 余弦退火、按验证集 XYZ L1 + 相位 CE 选 best.pt。

用法（云上，单个 GPU）：

    cd <repo>
    PYTHONPATH=$PWD:$PWD/../b3-place python -m colorlift_place.train \
        --data experiments/colorlift_place_v1/data \
        --variant rgb --steps 6000 --output experiments/colorlift_place_v1/rgb
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import PlaceConfig
from .data import PlaceDataset, split_paths
from .model import PlaceACT, VARIANTS, loss_components


def save_atomic(payload, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="包含 train_*.npz / val_*.npz 的目录")
    parser.add_argument("--variant", choices=VARIANTS, default="rgb")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--kl-weight", type=float, default=10.0)
    parser.add_argument("--phase-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init",type=Path,required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--place-config", type=Path, default=None)
    args = parser.parse_args()

    assert torch.cuda.device_count() == 1, "每次训练只暴露一个 GPU（与 B3 的协议一致）"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    place = PlaceConfig.load(args.place_config)
    out = (args.output or args.data.parent / args.variant).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "completed.json").exists() and not args.resume:
        raise RuntimeError("已存在完成的训练结果；换一个 --output 或加 --resume")

    started = time.time()
    train = PlaceDataset(split_paths(args.data, "train"), split="train")
    val = PlaceDataset(split_paths(args.data, "val"), stats=train.stats, split="val")
    print(json.dumps({"train_frames": len(train), "val_frames": len(val),
                      "episodes": {"train": len(split_paths(args.data, "train")),
                                   "val": len(split_paths(args.data, "val"))}}), flush=True)

    model = PlaceACT(args.chunk_size).cuda()
    src = torch.load(args.init, map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    compatible = {k:v for k,v in src.items() if k in own and own[k].shape == v.shape}
    if not any("backbone" in k for k in compatible): raise ValueError("Incompatible B3 backbone")
    model.load_state_dict(compatible, strict=False)
    print("Initialized from B3", len(compatible), "matching tensors",flush=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "backbones" not in n], "lr": args.lr},
        {"params": [p for n, p in model.named_parameters() if "backbones" in n], "lr": args.lr_backbone},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-6)
    start, best = 0, float("inf")
    if args.resume and (out / "last.pt").exists():
        checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start, best = checkpoint["step"], checkpoint["best_val_score"]
        rng.bit_generator.state = checkpoint["numpy_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])

    config = {
        "task": "ColorLiftPlace", "variant": args.variant, "steps": args.steps,
        "batch_size": args.batch_size, "chunk_size": args.chunk_size, "seed": args.seed,
        "lr": args.lr, "lr_backbone": args.lr_backbone, "kl_weight": args.kl_weight,
        "phase_weight": args.phase_weight, "max_chunk": args.chunk_size,
        "state_dim": 23, "action_dim": 8, "phases": 5,
        "train_frames": len(train.states), "validation_frames": len(val.states),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "container": place.episode_metadata(),
        "checkpoint_selection": "validation prior XYZ L1 + phase_weight * phase CE",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    val_ids = val.validation_batch()

    for step in range(start + 1, args.steps + 1):
        model.train()
        batch = train.batch(rng.integers(0, len(train), size=args.batch_size), args.chunk_size, args.variant)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["states"], batch["image"], batch["colors"], batch["actions"], batch["pad"])
        loss, xyz, phase, acc, kl = loss_components(output, batch["actions"], batch["pad"],
                                                    args.kl_weight, args.phase_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0:
            row = {"step": step, "loss": loss.item(), "xyz_l1": xyz.item(), "phase_ce": phase.item(),
                   "phase_accuracy": acc.item(), "kl": kl.item(), "seconds": round(time.time() - started, 2)}
            print(json.dumps(row), flush=True)
            with (out / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        if step % 500 == 0 or step == args.steps:
            model.eval()
            scores, xyz_values, phase_values, accuracies = [], [], [], []
            with torch.inference_mode():
                for offset in range(0, len(val_ids), args.batch_size):
                    batch = val.batch(val_ids[offset:offset + args.batch_size], args.chunk_size, args.variant)
                    prediction = model(batch["states"], batch["image"], batch["colors"])
                    fake = torch.zeros(len(batch["states"]), 32, device="cuda")
                    prior = (prediction[0], prediction[1], (fake, fake))
                    score, xyz, phase, accuracy, _ = loss_components(prior, batch["actions"], batch["pad"],
                                                                     0.0, args.phase_weight)
                    scores.append(score.item())
                    xyz_values.append(xyz.item())
                    phase_values.append(phase.item())
                    accuracies.append(accuracy.item())
            value = float(np.mean(scores))
            improved = value < best
            best = min(best, value)
            payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scheduler": scheduler.state_dict(), "stats": train.stats,
                       "step": step, "config": config, "val_score": value, "best_val_score": best,
                       "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                       "cuda_rng": torch.cuda.get_rng_state()}
            save_atomic(payload, out / "last.pt")
            if improved:
                save_atomic(payload, out / "best.pt")
            row = {"step": step, "val_score": value, "val_xyz_l1": float(np.mean(xyz_values)),
                   "val_phase_ce": float(np.mean(phase_values)),
                   "val_phase_accuracy": float(np.mean(accuracies)),
                   "best_val_score": best, "seconds": round(time.time() - started, 2)}
            print(json.dumps(row), flush=True)
            with (out / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")

    (out / "completed.json").write_text(json.dumps(
        {"steps": args.steps, "best_val_score": best, "seconds": time.time() - started}, indent=2))
    print(f"完成：{out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
