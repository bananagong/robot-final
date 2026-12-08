import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
from .env import make_env
from .episode import KINDS, rollout, scene_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed",type=int,default=9823)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    env=make_env()
    try:
        for kind in KINDS:
            scene=scene_for(kind,args.seed)
            for clear in ([False,True] if kind=="corner" else [True]):
                tag=f"{kind}-{'clear' if clear else 'direct'}"
                with imageio.get_writer(args.out/f"{tag}.mp4",fps=10) as writer:
                    def frame(step,color,phase,obs,info):
                        if step%2==0:
                            writer.append_data(env.sim.render(width=400,height=320,camera_name="color_front")[::-1].copy())
                    result=rollout(env,scene,clear=clear,frame=frame)
                (args.out/f"{tag}.json").write_text(json.dumps(result,indent=2))
                print(tag,result['outcome'],result['steps'],flush=True)
    finally:
        env.close()

if __name__=="__main__":
    main()
