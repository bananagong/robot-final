"""Balanced successful episodes. Seeds encode the split, family and retry index."""
import argparse
import json
from pathlib import Path
import numpy as np
from colorlift.config import COLORS
from colorlift.vision import observation_images
from .env import make_env
from .episode import KINDS, rollout, scene_for


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    args=parser.parse_args()
    args.data.mkdir(exist_ok=True,parents=True)
    env=make_env()
    try:
        for split,total,base in [("train",240,100000),("val",60,200000)]:
            for index in range(total):
                kind=KINDS[index%4]
                path=args.data/f"{split}_{index:03d}.npz"
                if path.is_file(): continue
                for retry in range(25):
                    seed=base+index*32+retry
                    scene=scene_for(kind,seed)
                    rows=[]
                    tick=0
                    def sample(obs,state,color,goal,phase):
                        nonlocal tick
                        if tick%4==0:
                            rows.append((state, observation_images(obs), COLORS.index(color),
                                         np.r_[goal,np.eye(5)[phase]].astype(np.float32)))
                        tick+=1
                    result=rollout(env,scene,sample=sample)
                    if not result["success"]:
                        with (args.data/"failures.jsonl").open("a") as f:
                            f.write(json.dumps(result)+"\n")
                        continue
                    states,images,colors,actions=map(np.asarray,zip(*rows))
                    temp=path.with_suffix(".tmp")
                    with temp.open("wb") as f:
                        np.savez_compressed(f,states=states,images=images,colors=colors,actions=actions,
                                            metadata=json.dumps(result))
                    temp.replace(path)
                    print(split,index+1,kind,seed,flush=True)
                    break
                else:
                    raise RuntimeError(f"No successful trajectory for {split} {index} ({kind})")
    finally:
        env.close()

if __name__=="__main__":
    main()
