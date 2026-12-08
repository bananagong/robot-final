"""Exercise release geometry with MuJoCo body poses and the real scoring routine."""
import numpy as np
from .env import make_env
from .episode import scene_for, rollout


def main():
    env=make_env()
    try:
        scene=scene_for("separate",192)
        for c in scene["cubes"]: c["yaw"]=np.pi/4
        result=rollout(env,scene)
        assert result["success"],result
        print("45 degree rollout", result["steps"],flush=True)
        target=env.target_color
        for case, placed_color, dx, dz in [
                ("on rim",target,.029,.04),("still above floor",target,0,.012),
                ("wrong color",next(c for c in env.color_body_ids if c!=target),0,0)]:
            env.reset_layout(env.layout,target)
            body=env.color_objects[placed_color]
            x,y=env.place.container_center_xy
            env.sim.data.set_joint_qpos(body.joints[0], np.array([x+dx,y,.82+dz,1,0,0,0]))
            env.sim.forward()
            env._episode["target_grasped_ever"]=True
            env._gripper_qpos=np.array([.04,-.04])
            for _ in range(env.place.place_steps+1):
                info=env._score_step()
                assert not info["place_success"],case
            print("rejected",case,flush=True)
    finally:
        env.close()

if __name__=="__main__":
    main()
