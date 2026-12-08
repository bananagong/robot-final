import base64
import json
import cv2
import imageio.v2 as imageio
import numpy as np
from .config import PHASES
from .episode import rollout
from .env import make_env


def web_run(run, output, policy=None):
    directory=output/run.id
    directory.mkdir(parents=True,exist_ok=False)
    run.directory=directory
    run.state="running"
    env=make_env()
    try:
        with imageio.get_writer(directory/"front.mp4", fps=10,codec="libx264") as writer:
            def frame(step,color,phase,obs,info):
                run.step=step
                if step%2: return
                rgb=env.sim.render(width=480,height=384,camera_name="color_front")[::-1].copy()
                writer.append_data(rgb)
                ok,jpeg=cv2.imencode(".jpg",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                if not ok: raise RuntimeError("相机编码失败")
                run.publish(dict(task="ColorLiftPlace",source=run.source,step=step,hz=20,
                                 phase=PHASES[phase],active_color=color,target_color=run.scene["target"],
                                 lift_m=info["lift_m"],place_seconds=info["place_seconds"],place_success=info["place_success"],
                                 cubes=[dict(color=c,**dict(zip(("x","y","z"),env.sim.data.body_xpos[b].tolist()))) for c,b in env.color_body_ids.items()],
                                 eef=dict(zip(("x","y","z"),obs["robot0_eef_pos"].tolist())),
                                 gripper=float(np.abs(obs["robot0_gripper_qpos"]).sum()),
                                 progress=min(.98,step/env.config.horizon),image="data:image/jpeg;base64,"+base64.b64encode(jpeg).decode()))
            result=rollout(env,run.scene,policy=policy,frame=frame,cancelled=run.cancel.is_set)
    finally:
        env.close()
    status="cancelled" if run.cancel.is_set() else "completed" if result["success"] else "failed"
    reason=result["outcome"]
    result.update(status=status, hz=20, run_id=run.id,termination=reason,
                  message="目标已入盒并稳定 1 秒" if result["success"] else "已停止" if status=="cancelled" else "未完成入盒 · "+reason,
                  artifacts={k:f"/api/runs/{run.id}/{k}" for k in ("video","result")})
    if status=="cancelled": result["success"]=None
    (directory/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return result

