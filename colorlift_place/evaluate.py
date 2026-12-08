import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio
from colorlift.config import COLORS
from colorlift.vision import observation_images
from .env import make_env
from .episode import KINDS, rollout, scene_for
from .model import load_policy


class VisualPolicy:
    def __init__(self,path):
        self.model,checkpoint=load_policy(path)
        self.stats=checkpoint["stats"]

    @torch.inference_mode()
    def __call__(self,obs,state,color):
        norm=(state-self.stats["state_mean"])/self.stats["state_std"]
        rgb=observation_images(obs).transpose(0,3,1,2).copy()
        predicted=self.model(torch.as_tensor(norm[None],device="cuda"),
                             torch.as_tensor(rgb[None],device="cuda").float()/255.,
                             torch.tensor([COLORS.index(color)],device="cuda"))[0]
        return predicted[0,0,:3].cpu().numpy()*self.stats["xyz_std"]+self.stats["xyz_mean"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    digest=hashlib.file_digest(args.checkpoint.open("rb"),"sha256").hexdigest()
    policy=VisualPolicy(args.checkpoint)
    env=make_env()
    results=[]
    try:
        for index in range(120):
            kind=KINDS[index%4]
            path=args.out/f"{index:03d}.json"
            if path.exists():
                r=json.loads(path.read_text())
                if r["sha256"]!=digest: raise ValueError("评测目录已包含不同权重的结果")
            else:
                video = args.out / f"{kind}-first-failure.mp4"
                frames = []
                def record(step,color,phase,obs,info):
                    if step % 2 == 0: frames.append(observation_images(obs)[0].copy())
                r=rollout(env,scene_for(kind,300000+index),policy=policy,
                          frame=None if video.is_file() else record)
                if not r["success"] and frames:
                    imageio.mimsave(video,frames,fps=10)
                    r["video"]=video.name
                r["sha256"]=digest
                path.write_text(json.dumps(r))
            results.append(r)
            print(index+1,kind,r["outcome"],flush=True)
    finally:
        env.close()
    counts={k:sum(r["success"] for r in results if r["scene"]["kind"]==k) for k in KINDS}
    wrong=sum(bool(r["wrong_in_box"]) for r in results)
    summary=dict(sha256=digest,successes=counts,attempts_per_kind=30,wrong_color_in_box=wrong,
                 qualified=min(counts.values())>=27 and wrong==0)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
