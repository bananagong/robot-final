"""One closed-loop pick-and-place episode for demonstrations, evaluation and web."""
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from colorlift.config import COLORS
from colorlift.event_control import FingerContactSensor
from colorlift.vision import observation_images
from .primitives import policy_state

KINDS = ("separate", "adjacent", "endpoint", "corner")


def scene_for(kind, seed):
    rng = np.random.default_rng(seed)
    gap = rng.uniform(.041, .047)
    positions = {"separate": [[0,0], [.095,0], [0,.105]],
                 "adjacent": [[0,0], [gap,0], [-.088,.073]],
                 "endpoint": [[gap,0], [0,0], [0,gap]],
                 "corner": [[0,0], [gap,0], [0,gap]]}[kind]
    angle = rng.uniform(-np.pi, np.pi)
    r = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    xy = np.array(positions) @ r.T + rng.uniform(-.03,.03,2)
    colors = rng.permutation(COLORS).tolist()
    return dict(target=colors[0], cubes=[dict(color=c,x=float(p[0]),y=float(p[1]),yaw=angle)
                                        for c,p in zip(colors,xy)], seed=seed, kind=kind)


def ordered_jobs(env, target, clear):
    xy = {c:env.sim.data.body_xpos[b,:2].copy() for c,b in env.color_body_ids.items()}
    box = np.array(env.place.container_center_xy)
    final = [(target,box)]
    others = [c for c in COLORS if c != target]
    directions = np.array([xy[c]-xy[target] for c in others])
    distances = np.linalg.norm(directions, axis=1)
    if not clear or max(distances) > .064 or abs(np.dot(*directions)/np.prod(distances)) > .48:
        return final
    candidates = []
    for c in others:
        fixed = [p for k,p in xy.items() if k != c]
        for p in map(np.array, product((-.13,0.,.13),(-.13,0.,.13))):
            clearance = min(np.linalg.norm(p-q) for q in [*fixed,box])
            if clearance >= .105:
                candidates.append((clearance-.5*np.linalg.norm(p-xy[c]),c,p))
    if not candidates:
        raise ValueError("找不到安全的临时落点")
    _,c,p = max(candidates,key=lambda v:v[0])
    return [(c,p),*final]


def rollout(env, scene, *, clear=True, policy=None, sample=None, frame=None, cancelled=lambda:False):
    target = scene["target"]
    cubes = {c["color"]:c for c in scene["cubes"]}
    layout = dict(seed=scene.get("seed",0), xy=[[cubes[c]["x"],cubes[c]["y"]] for c in COLORS],
                  yaw=[cubes[c]["yaw"] for c in COLORS], colors_by_slot=list(COLORS))
    obs = env.reset_layout(layout,target)
    jobs = ordered_jobs(env,target,clear)
    ctl = next(c for c in env.robots[0].part_controllers.values() if hasattr(c,"compute_goal_ori"))
    original = ctl.compute_goal_ori
    def measured(delta, goal_update_mode=None):
        previous = ctl._goal_update_mode
        try:
            ctl._goal_update_mode = "achieved"
            return original(delta, goal_update_mode="achieved")
        finally:
            ctl._goal_update_mode = previous
    ctl.compute_goal_ori = measured
    site = next(iter(env.robots[0].eef_site_id.values()))
    steps, reason, success = 0,"timeout",False
    info = {}
    try:
        for color,destination in jobs:
            env.target_color = color
            env.cube = env.color_objects[color]
            env._reset_scoring()
            env._episode.update(target_grasped_ever=False, reached_height=False, max_lift_m=0.)
            xy = env.sim.data.body_xpos[env.color_body_ids[color],:2].copy()
            jaw = [env.sim.data.geom_xpos[list(ids)].mean(axis=0) for ids in FingerContactSensor(env).sides]
            axis = jaw[0]-jaw[1]
            neighbor = min((env.sim.data.body_xpos[b,:2]-xy for c,b in env.color_body_ids.items()
                            if c != color),key=np.linalg.norm)
            delta = 0.
            if np.linalg.norm(neighbor)<.09:
                delta = (np.arctan2(neighbor[1],neighbor[0])+np.pi/2-np.arctan2(axis[1],axis[0])+np.pi/2)%np.pi-np.pi/2
            orientation = Rotation.from_rotvec([0,0,delta]).as_matrix() @ env.sim.data.site_xmat[site].reshape(3,3)
            active = color != target
            release_height = .839 if active else env.place.place_height
            # First rise vertically and rotate, then approach the object's actual pose.
            start_xy = obs["robot0_eef_pos"][:2].copy()
            waypoints = [(start_xy,1.01,0,-1,2),(xy,.96,0,-1,2),(xy,.818,1,-1,3),
                         (xy,.818,2,1,14),(xy,.948,3,1,3),(destination,.948,4,1,3),
                         (destination,release_height,4,1,2),(destination,release_height,4,-1,8),
                         (destination,.960,4,-1,23)]
            done_job = False
            for stage,(point,z,phase,grip,hold) in enumerate(waypoints):
                # A far +Y destination can push the Panda wrist roll against its
                # joint limit while carrying a square cube. Reorient the cube
                # in free space only when the wrist is already near that limit.
                if stage == 5 and not active:
                    # The container is on +Y. Rotating the square target while
                    # carrying it keeps the Panda wrist away from its roll
                    # limit on the long transfer to the container.
                    orientation = Rotation.from_rotvec([0, 0, np.pi / 2]).as_matrix() @ orientation
                ticks=0
                for tick in range(85):
                    if cancelled():
                        reason="cancelled"
                        break
                    if env.done:
                        reason="horizon"
                        break
                    eef = obs["robot0_eef_pos"]
                    state = np.r_[policy_state(obs,phase,color),destination,stage/8].astype(np.float32)
                    goal = np.r_[point,z]
                    action_goal = goal
                    if policy is not None:
                        action_goal = policy(obs,state,color)
                    if sample is not None:
                        sample(obs,state,color,goal,phase)
                    move = action_goal-eef
                    move *= min(1., .025/max(np.linalg.norm(move),1e-8))
                    rot = Rotation.from_matrix(orientation @ env.sim.data.site_xmat[site].reshape(3,3).T).as_rotvec()
                    if ctl.input_ref_frame == "base":
                        rot = ctl.origin_ori.T @ rot
                    angle = np.linalg.norm(rot)
                    rot *= min(1.,.12/max(angle,1e-8))
                    action = np.r_[move/.05,rot/np.asarray(ctl.output_max)[3:6],grip]
                    obs,_,_,info = env.step(action)
                    steps += 1
                    if frame:
                        frame(steps,color,phase,obs,info)
                    if info["wrong_color_grasp"]:
                        reason="wrong_grasp"
                        break
                    if not active and info["place_success"] and stage==8:
                        done_job=success=True
                        reason="placed"
                        break
                    reached = np.linalg.norm(obs["robot0_eef_pos"]-action_goal)<.006
                    ticks = ticks+1 if reached and (stage!=0 or angle<.045) else 0
                    if ticks>=hold:
                        break
                else:
                    reason=f"timeout_stage_{stage}"
                    break
                if reason in ("cancelled","wrong_grasp","horizon") or success: break
                if stage==4 and not info["reached_height"]:
                    reason="empty_grasp"
                    break
                if stage==8 and active:
                    pos=env.sim.data.body_xpos[env.color_body_ids[color]]
                    done_job=bool(np.linalg.norm(pos[:2]-destination)<.023 and abs(pos[2]-.82)<.004 and info["settled"])
                    reason="cleared" if done_job else "parking_failed"
            if not done_job: break
    finally:
        ctl.compute_goal_ori=original
        env.target_color=target
        env.cube=env.color_objects[target]
    wrong_in_box = []
    for c,b in env.color_body_ids.items():
        half = env.config.cube_size / 2
        extent = half * np.abs(env.sim.data.body_xmat[b].reshape(3,3)).sum(axis=1)
        pos = env.sim.data.body_xpos[b]
        if c != target and np.all(np.abs(pos[:2]-env.place.container_center_xy) + extent[:2] <= env.place.container_inner_half) and abs(pos[2]-extent[2]-env.place.floor_top) <= .002:
            wrong_in_box.append(c)
    if wrong_in_box:
        success,reason=False,"wrong_color_in_box"
    return dict(wrong_in_box=wrong_in_box,task="ColorLiftPlace", scene=scene,target_color=target,success=success,place_success=success,
                outcome="placed" if success else reason,steps=steps,source="model" if policy else "expert",
                moved_color=jobs[0][0] if len(jobs)>1 else None,place_seconds=info.get("place_seconds",0),
                wrong_colors=info.get("wrong_colors",[]),final_positions={c:env.sim.data.body_xpos[b].tolist() for c,b in env.color_body_ids.items()})

