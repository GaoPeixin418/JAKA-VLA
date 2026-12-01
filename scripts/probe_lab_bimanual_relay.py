"""Collision-checked, TOPPRA-retimed dual-Zu7 bimanual tabletop-relay handover expert probe."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import sapien
import torch
import transforms3d as t3d

ROOT = Path('/data/jaka-vla')
CODE_ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / 'repos/RoboTwin'
sys.path[:0] = [str(CODE_ROOT), str(ROOT), str(REPO)]
os.chdir(REPO)

from curobo.types.math import Pose
from curobo.types.robot import JointState
from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
from scripts.eval_policy_xpolicylab import load_task_args, class_decorator
from jaka_vla.contact_acceptance import lab_bimanual_forbidden_contact
from jaka_vla.initial_conditions import apply_left_offset, sample_left_offset
from jaka_vla.lab_cartesian import plan_cartesian, plan_grasp_pair
from jaka_vla.lab_retiming import retime_and_validate
from jaka_vla.lab_scene import install_scene, scene_spec
from jaka_vla.review_video import ReviewVideo
from jaka_vla.short_grasp import joint_arc


def arm_joint_indices(robot, arm):
    entity = getattr(robot, f'{arm}_entity')
    active = entity.get_active_joints()
    return entity, [active.index(j) for j in getattr(robot, f'{arm}_arm_joints')]


def execute_joint_trajectory(task, arm, result):
    """Execute a TOPPRA-retimed trajectory on the given arm via RoboTwin's uniform-sampling step."""
    pos = np.asarray(result['position'], dtype=np.float64)
    vel = np.asarray(result['velocity'], dtype=np.float64)
    r = task.robot
    r.set_arm_joints(pos[-1], np.zeros_like(pos[-1]), arm)  # validate shape
    # RoboTwin take_dense_action executes control-step trajectories via set_arm_joints per physics step
    # Here result is sampled at 250 Hz (dt=0.004s) from retime_and_validate
    for q, qd in zip(pos, vel):
        r.set_arm_joints(q, qd, arm)
        task._jaka_step()


def set_gripper_smooth(task, arm, target_open, steps=25):
    """Smoothly command gripper open (1.0) or closed (0.0) over `steps` control ticks (10 phys ticks each)."""
    r = task.robot
    start_val = float(r.get_left_gripper_val() if arm == 'left' else r.get_right_gripper_val())
    for i in range(1, steps + 1):
        val = start_val + (target_open - start_val) * (i / steps)
        for _ in range(10):
            r.set_gripper(val, arm, gripper_eps=0)
            task._jaka_step()


def hold_steps(task, phys_steps=50):
    for _ in range(phys_steps):
        task._jaka_step()


def plan_js_to_pose(planner, start_q, target_world, yaws=(0, np.pi/2, np.pi, 3*np.pi/2), robot=None, arm='left', center=None):
    """Select minimum-arc collision-free IK branch for a top-down pose and plan joint path."""
    mg = planner.motion_gen
    planner.refresh_other_arm_world()
    best = None
    for yaw in yaws:
        x = np.array([0., 0., -1.])
        y = np.array([np.cos(yaw), np.sin(yaw), 0.])
        z = np.cross(x, y)
        quat = t3d.quaternions.mat2quat(np.stack([x, y, z], axis=1))
        tcp_pose = np.r_[center - x * 0.12, quat].tolist()
        endlink_pose = robot._trans_from_gripper_to_endlink(tcp_pose, arm_tag=arm)
        local = planner.robot_origion_pose.inv() * endlink_pose
        goal = Pose.from_list([*local.p, *local.q])
        solved = mg.ik_solver.solve_single(goal, return_seeds=8)
        cands = solved.solution.detach().cpu().numpy().reshape(-1, 6)[solved.success.detach().cpu().numpy().reshape(-1)]
        for q in sorted(cands, key=lambda v: np.linalg.norm(v - start_q))[:3]:
            try:
                start_js = JointState.from_position(mg.tensor_args.to_device(np.asarray(start_q)[None]), joint_names=planner.active_joints_name)
                goal_js = JointState.from_position(mg.tensor_args.to_device(np.asarray(q)[None]), joint_names=planner.active_joints_name)
                res = mg.plan_single_js(start_js, goal_js, MotionGenPlanConfig(max_attempts=5, enable_graph=True, timeout=15., time_dilation_factor=.5))
                if not bool(res.success.item()):
                    continue
                geom = SimpleNamespace(interpolated_plan=res.optimized_plan)
                traj = retime_and_validate(planner, geom, goal=goal, start=start_js.position)
                cost = joint_arc(traj['position'], start_q)
                if best is None or cost < best[0]:
                    best = (cost, tcp_pose, endlink_pose, traj)
                break
            except Exception:
                continue
    if best is None:
        raise RuntimeError(f'No collision-free joint plan for {arm} at center={center}')
    return best


def plan_grasp_topdown(task, arm, actor, half_size, z_offset=0.035, pre_height=0.12):
    r = task.robot
    planner = getattr(r, f'{arm}_planner')
    entity, indices = arm_joint_indices(r, arm)
    initial = entity.get_qpos()[indices].copy()
    center = actor.get_pose().p.copy()
    center[2] += z_offset
    target_local = planner.robot_origion_pose.inv() * actor.get_pose()
    size = np.array(half_size) * 2.0
    keepout = {'dims': (size + np.array([0.025, 0.025, 0.02])).tolist(), 'pose': list(target_local.p) + list(target_local.q)}

    best = None
    for yaw in (0, np.pi/2, np.pi, 3*np.pi/2):
        x = np.array([0., 0., -1.])
        y = np.array([np.cos(yaw), np.sin(yaw), 0.])
        z = np.cross(x, y)
        quat = t3d.quaternions.mat2quat(np.stack([x, y, z], axis=1))
        grasp = np.r_[center - x * 0.12, quat].tolist()
        pre = grasp.copy(); pre[2] += pre_height
        try:
            first, second = plan_grasp_pair(
                planner, initial,
                r._trans_from_gripper_to_endlink(pre, arm_tag=arm),
                r._trans_from_gripper_to_endlink(grasp, arm_tag=arm),
                keepout,
            )
            after = first['position'][-1]
            cost = joint_arc(first['position'], initial) + joint_arc(second['position'], after)
            if best is None or cost < best[0]:
                best = (cost, pre, grasp, first, second)
        except Exception as exc:
            print(f'  [{arm} grasp yaw={yaw:.2f}] rejected: {exc}', flush=True)
    if best is None:
        raise RuntimeError(f'No valid top-down grasp for {arm}')
    return best


def plan_place_topdown(task, arm, place_center, pre_height=0.12):
    """Plan carry to pre_place above place_center, then vertical Cartesian descent."""
    r = task.robot
    planner = getattr(r, f'{arm}_planner')
    entity, indices = arm_joint_indices(r, arm)
    initial = entity.get_qpos()[indices].copy()
    pre_center = np.array(place_center, dtype=float)
    pre_center[2] += pre_height
    best = None
    for yaw in (0, np.pi/2, np.pi, 3*np.pi/2):
        x = np.array([0., 0., -1.])
        y = np.array([np.cos(yaw), np.sin(yaw), 0.])
        z = np.cross(x, y)
        quat = t3d.quaternions.mat2quat(np.stack([x, y, z], axis=1))
        place_tcp = np.r_[place_center - x * 0.12, quat].tolist()
        pre_tcp = place_tcp.copy(); pre_tcp[2] += pre_height
        try:
            first, second = plan_grasp_pair(
                planner, initial,
                r._trans_from_gripper_to_endlink(pre_tcp, arm_tag=arm),
                r._trans_from_gripper_to_endlink(place_tcp, arm_tag=arm),
                keepout={'dims': [0.001, 0.001, 0.001], 'pose': [0, 0, -10, 1, 0, 0, 0]},
            )
            after = first['position'][-1]
            cost = joint_arc(first['position'], initial) + joint_arc(second['position'], after)
            if best is None or cost < best[0]:
                best = (cost, pre_tcp, place_tcp, first, second)
        except Exception as exc:
            print(f'  [{arm} place yaw={yaw:.2f}] rejected: {exc}', flush=True)
    if best is None:
        raise RuntimeError(f'No valid top-down place for {arm} at {place_center}')
    return best


def plan_return_home(task, arm):
    r = task.robot
    planner = getattr(r, f'{arm}_planner')
    entity, indices = arm_joint_indices(r, arm)
    start_q = entity.get_qpos()[indices].copy()
    home_q = np.asarray(getattr(r, f'{arm}_homestate'), dtype=np.float64)
    mg = planner.motion_gen
    planner.refresh_other_arm_world()
    start_js = JointState.from_position(mg.tensor_args.to_device(start_q[None]), joint_names=planner.active_joints_name)
    goal_js = JointState.from_position(mg.tensor_args.to_device(home_q[None]), joint_names=planner.active_joints_name)
    res = mg.plan_single_js(start_js, goal_js, MotionGenPlanConfig(max_attempts=5, enable_graph=True, timeout=15., time_dilation_factor=.5))
    if not bool(res.success.item()):
        raise RuntimeError(f'{arm} home return failed: {res.status}')
    geom = SimpleNamespace(interpolated_plan=res.optimized_plan)
    fk_goal = mg.compute_kinematics(goal_js)
    goal_pose = Pose(position=fk_goal.ee_pos_seq[0], quaternion=fk_goal.ee_quat_seq[0])
    return retime_and_validate(planner, geom, goal=goal_pose, start=start_js.position)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--layout', type=int, default=0)
    p.add_argument('--target', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--relay-xy', type=float, nargs=2, default=[0.02, 0.30])
    p.add_argument('--pad-xy', type=float, nargs=2, default=[0.30, 0.30])
    p.add_argument('--no-review-video', action='store_true')
    args = p.parse_args()

    out = ROOT / args.output if not args.output.is_absolute() else args.output
    out.mkdir(parents=True, exist_ok=False)

    spec = scene_spec(args.layout, args.target, 'train')
    color = spec['objects'][args.target]['color']
    spec['instruction'] = f'Use the left arm to move the {color} block to the center and the right arm to place it on the green pad.'
    spec['scope'] = 'bimanual_relay_handover'

    rig = json.loads((ROOT / 'configs/robots/dual_zu7_lab.json').read_text())
    cfg, _ = load_task_args({'task_name': 'handover_block', 'task_config': rig['task_config'], 'policy_name': 'SmolVLA'})
    cfg.update(save_data=False, need_plan=True, eval_mode=False, render_freq=0)
    task = class_decorator('handover_block')
    install_scene(task, spec)
    seed = 90000 + args.layout * 3 + args.target
    task.setup_demo(now_ep_num=0, seed=seed, **cfg)
    apply_left_offset(task, np.zeros(6))

    r = task.robot
    # Add background wall & distractors to BOTH planners' collision worlds
    for arm in ('left', 'right'):
        pl = getattr(r, f'{arm}_planner')
        wall = pl.robot_origion_pose.inv() * sapien.Pose([0, 2, 1.5])
        pl.project_world['cuboid']['background_wall'] = {'dims': [6, .2, 3], 'pose': list(wall.p) + list(wall.q)}
        for i, actor in enumerate(task.lab_objects):
            if i == args.target:
                continue
            local = pl.robot_origion_pose.inv() * actor.get_pose()
            dims = (np.array(spec['objects'][i]['half_size']) * 2 + .012).tolist()
            pl.project_world['cuboid'][f'distractor_{i}'] = {'dims': dims, 'pose': list(local.p) + list(local.q)}

    arms_map = {link.entity.global_id: arm for arm in ('left', 'right') for link in getattr(r, f'{arm}_entity').get_links()}
    contacts = {}
    orig_step = task._jaka_step
    t0 = task._jaka_sim_steps
    video = None if args.no_review_video else ReviewVideo(task, out / f'layout_{args.layout}_target_{args.target}_bimanual.mp4', 25, 'LAB BIMANUAL RELAY EXPERT', seed)
    stage_label = ['INIT']

    def tracked_step():
        orig_step()
        now = (task._jaka_sim_steps - t0) * 0.004
        for contact in task.scene.get_contacts():
            if not any(b.entity.global_id in arms_map for b in contact.bodies):
                continue
            impulse = sum(float(np.linalg.norm(pt.impulse)) for pt in contact.points)
            if impulse < 1e-5:
                continue
            labels = sorted(f"{arms_map.get(b.entity.global_id, 'scene')}:{b.entity.name}" for b in contact.bodies)
            key = ' / '.join(labels)
            entry = contacts.setdefault(key, {'pair': labels, 'ticks': 0, 'peak_impulse_ns': 0.0, 'first_time_s': now})
            entry['ticks'] += 1
            entry['last_time_s'] = now
            if impulse > entry['peak_impulse_ns']:
                entry['peak_impulse_ns'] = impulse
        if video and (task._jaka_sim_steps - t0) % 10 == 0:
            video.write(video.capture(task.get_obs()), now, stage_label[0])

    task._jaka_step = tracked_step
    half_size = spec['objects'][args.target]['half_size']
    result_summary = {'layout': args.layout, 'target': args.target, 'color': color, 'stages_completed': [], 'success': False}

    try:
        # 1. Left grasp target block
        stage_label[0] = f'1/6 LEFT GRASP ({color})'
        print(stage_label[0], flush=True)
        _, pre_g, grasp_p, first_g, second_g = plan_grasp_topdown(task, 'left', task.box, half_size)
        execute_joint_trajectory(task, 'left', first_g)
        execute_joint_trajectory(task, 'left', second_g)
        set_gripper_smooth(task, 'left', 0.0, steps=15)
        hold_steps(task, 50)
        # Lift vertically
        l_ent, l_idx = arm_joint_indices(r, 'left')
        lift_traj = plan_cartesian(r.left_planner, l_ent.get_qpos()[l_idx].copy(), r._trans_from_gripper_to_endlink(pre_g, arm_tag='left'))
        execute_joint_trajectory(task, 'left', lift_traj)
        result_summary['stages_completed'].append('left_grasp_and_lift')

        # 2. Left place at shared center relay zone
        stage_label[0] = '2/6 LEFT TRANSFER TO CENTER RELAY'
        print(stage_label[0], flush=True)
        relay_center = np.array([args.relay_xy[0], args.relay_xy[1], 0.74 + half_size[2] + 0.035 + 0.008])
        _, pre_rel, rel_p, first_rel, second_rel = plan_place_topdown(task, 'left', relay_center, pre_height=0.12)
        execute_joint_trajectory(task, 'left', first_rel)
        execute_joint_trajectory(task, 'left', second_rel)
        set_gripper_smooth(task, 'left', 1.0, steps=15)
        hold_steps(task, 50)
        ret_traj = plan_cartesian(r.left_planner, l_ent.get_qpos()[l_idx].copy(), r._trans_from_gripper_to_endlink(pre_rel, arm_tag='left'))
        execute_joint_trajectory(task, 'left', ret_traj)
        result_summary['stages_completed'].append('left_place_relay')

        # 3. Left arm retreat to home
        stage_label[0] = '3/6 LEFT RETREAT HOME'
        print(stage_label[0], flush=True)
        home_l = plan_return_home(task, 'left')
        execute_joint_trajectory(task, 'left', home_l)
        hold_steps(task, 25)
        result_summary['stages_completed'].append('left_retreat_home')

        # 4. Right arm grasp from center relay zone
        stage_label[0] = '4/6 RIGHT GRASP FROM RELAY'
        print(stage_label[0], flush=True)
        _, pre_rg, rg_p, first_rg, second_rg = plan_grasp_topdown(task, 'right', task.box, half_size)
        execute_joint_trajectory(task, 'right', first_rg)
        execute_joint_trajectory(task, 'right', second_rg)
        set_gripper_smooth(task, 'right', 0.0, steps=15)
        hold_steps(task, 50)
        r_ent, r_idx = arm_joint_indices(r, 'right')
        lift_r = plan_cartesian(r.right_planner, r_ent.get_qpos()[r_idx].copy(), r._trans_from_gripper_to_endlink(pre_rg, arm_tag='right'))
        execute_joint_trajectory(task, 'right', lift_r)
        result_summary['stages_completed'].append('right_grasp_and_lift')

        # 5. Right arm place on green target pad
        stage_label[0] = '5/6 RIGHT PLACE ON GREEN PAD'
        print(stage_label[0], flush=True)
        pad_center = np.array([args.pad_xy[0], args.pad_xy[1], 0.75 + half_size[2] + 0.035 + 0.008])
        _, pre_pad, pad_p, first_pad, second_pad = plan_place_topdown(task, 'right', pad_center, pre_height=0.12)
        execute_joint_trajectory(task, 'right', first_pad)
        execute_joint_trajectory(task, 'right', second_pad)
        set_gripper_smooth(task, 'right', 1.0, steps=15)
        hold_steps(task, 50)
        ret_r = plan_cartesian(r.right_planner, r_ent.get_qpos()[r_idx].copy(), r._trans_from_gripper_to_endlink(pre_pad, arm_tag='right'))
        execute_joint_trajectory(task, 'right', ret_r)
        hold_steps(task, 100)
        result_summary['stages_completed'].append('right_place_pad')

        # 6. Verify final placement
        box_pos = task.box.get_pose().p
        xy_err = float(np.linalg.norm(box_pos[:2] - np.array(args.pad_xy)))
        r_open = float(r.get_right_gripper_val())
        bad_c = [c['pair'] for c in contacts.values() if lab_bimanual_forbidden_contact(c['pair'])]
        interarm = [c['pair'] for c in contacts.values() if any(s.startswith('left:') for s in c['pair']) and any(s.startswith('right:') for s in c['pair'])]
        placed_ok = (xy_err < 0.045) and (box_pos[2] > 0.74) and (r_open > 0.85)
        result_summary.update(
            final_box_xyz=box_pos.tolist(),
            pad_xy_err_cm=round(xy_err * 100, 2),
            right_gripper_open=round(r_open, 3),
            sim_seconds=round((task._jaka_sim_steps - t0) * 0.004, 2),
            forbidden_contacts=bad_c,
            interarm_contacts=interarm,
            placed_ok=placed_ok,
            success=bool(placed_ok and not bad_c and not interarm),
        )
        stage_label[0] = '6/6 SUCCESS' if result_summary['success'] else '6/6 FAILED'
        if video:
            video.write(video.capture(task.get_obs()), result_summary['sim_seconds'], stage_label[0], 50)
    except Exception as exc:
        result_summary['error'] = repr(exc)
        print('PROBE_ERROR:', repr(exc), flush=True)
    finally:
        if video:
            video.close()
        (out / 'contacts.json').write_text(json.dumps(list(contacts.values()), indent=2) + '\n')
        (out / 'result.json').write_text(json.dumps(result_summary, indent=2) + '\n')
        print(json.dumps(result_summary, indent=2), flush=True)
        task.close_env(clear_cache=True)


if __name__ == '__main__':
    main()
