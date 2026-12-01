"""Archived dual-Zu7 bimanual tabletop-relay handover expert probe & 25 Hz collector.

Executes a collision-checked, TOPPRA-retimed 6-stage bimanual handover on the
archived dual-Zu7 lab rig:
  1. Left arm top-down grasp of target colored block & vertical lift
  2. Left arm transfer to shared center relay zone & gentle release
  3. Left arm retreat to home configuration (clearing shared workspace)
  4. Right arm top-down grasp of target block from relay zone & vertical lift
  5. Right arm transfer to green target pad [0.30, 0.30] & release
  6. Final placement & contact audit (zero inter-arm or forbidden contacts)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import sapien
import transforms3d as t3d

ROOT = Path('/data/jaka-vla')
CODE_ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'repos/RoboTwin'
sys.path[:0] = [str(CODE_ROOT), str(ROOT), str(REPO)]
os.chdir(REPO)

from curobo.types.math import Pose
from curobo.types.robot import JointState
from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
from scripts.eval_policy_xpolicylab import load_task_args, class_decorator
from jaka_vla.contact_acceptance import lab_bimanual_forbidden_contact
from jaka_vla.identity import rig_urdf_hash
from jaka_vla.initial_conditions import apply_left_offset, sample_left_offset
from jaka_vla.lab_cartesian import plan_cartesian, plan_grasp_pair
from jaka_vla.lab_retiming import retime_and_validate
from jaka_vla.lab_scene import install_scene, scene_spec
from jaka_vla.review_video import ReviewVideo
from jaka_vla.short_grasp import joint_arc


def bimanual_instruction(color: str) -> str:
    return (
        f'Use the left arm to move the {color} block to the center '
        f'and the right arm to place it on the green pad.'
    )


def arm_joint_indices(robot, arm):
    entity = getattr(robot, f'{arm}_entity')
    active = entity.get_active_joints()
    return entity, [active.index(j) for j in getattr(robot, f'{arm}_arm_joints')]


def execute_joint_trajectory(task, arm, result):
    """Execute a TOPPRA-retimed trajectory (250 Hz) on the given arm."""
    pos = np.asarray(result['position'], dtype=np.float64)
    vel = np.asarray(result['velocity'], dtype=np.float64)
    r = task.robot
    for q, qd in zip(pos, vel):
        r.set_arm_joints(q, qd, arm)
        task._jaka_step()


def set_gripper_smooth(task, arm, target_open, steps=15):
    """Smoothly command gripper open (1.0) or closed (0.0) over `steps` control ticks."""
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


def plan_grasp_topdown(task, arm, actor, half_size, z_offset=0.035, pre_height=0.12):
    r = task.robot
    planner = getattr(r, f'{arm}_planner')
    entity, indices = arm_joint_indices(r, arm)
    initial = entity.get_qpos()[indices].copy()
    center = actor.get_pose().p.copy()
    center[2] += z_offset
    target_local = planner.robot_origion_pose.inv() * actor.get_pose()
    size = np.array(half_size) * 2.0
    keepout = {
        'dims': (size + np.array([0.025, 0.025, 0.02])).tolist(),
        'pose': list(target_local.p) + list(target_local.q),
    }

    best = None
    for yaw in (0, np.pi / 2, np.pi, 3 * np.pi / 2):
        x = np.array([0., 0., -1.])
        y = np.array([np.cos(yaw), np.sin(yaw), 0.])
        z = np.cross(x, y)
        quat = t3d.quaternions.mat2quat(np.stack([x, y, z], axis=1))
        grasp = np.r_[center - x * 0.12, quat].tolist()
        pre = grasp.copy()
        pre[2] += pre_height
        try:
            first, second = plan_grasp_pair(
                planner,
                initial,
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
    best = None
    for yaw in (0, np.pi / 2, np.pi, 3 * np.pi / 2):
        x = np.array([0., 0., -1.])
        y = np.array([np.cos(yaw), np.sin(yaw), 0.])
        z = np.cross(x, y)
        quat = t3d.quaternions.mat2quat(np.stack([x, y, z], axis=1))
        place_tcp = np.r_[place_center - x * 0.12, quat].tolist()
        pre_tcp = place_tcp.copy()
        pre_tcp[2] += pre_height
        try:
            first, second = plan_grasp_pair(
                planner,
                initial,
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
    start_js = JointState.from_position(
        mg.tensor_args.to_device(start_q[None]), joint_names=planner.active_joints_name
    )
    goal_js = JointState.from_position(
        mg.tensor_args.to_device(home_q[None]), joint_names=planner.active_joints_name
    )
    res = mg.plan_single_js(
        start_js,
        goal_js,
        MotionGenPlanConfig(max_attempts=5, enable_graph=True, timeout=15., time_dilation_factor=0.5),
    )
    if not bool(res.success.item()):
        raise RuntimeError(f'{arm} home return failed: {res.status}')
    geom = SimpleNamespace(interpolated_plan=res.optimized_plan)
    fk_goal = mg.compute_kinematics(goal_js)
    goal_pose = Pose(position=fk_goal.ee_pos_seq[0], quaternion=fk_goal.ee_quat_seq[0])
    return retime_and_validate(planner, geom, goal=goal_pose, start=start_js.position)


def run_episode(args):
    os.chdir(REPO)
    out = Path(args.output)
    if not out.is_absolute():
        out = CODE_ROOT / out
    out.mkdir(parents=True, exist_ok=False)

    if args.scene_spec:
        spec = json.loads(Path(args.scene_spec).read_text())
        layout = int(spec['layout_id'])
        target = int(spec['target_index'])
    else:
        layout = int(args.layout)
        target = int(args.target)
        spec = scene_spec(layout, target, 'train')
        color = spec['objects'][target]['color']
        spec['instruction'] = bimanual_instruction(color)
        spec['scope'] = 'bimanual_relay_handover'

    color = spec['objects'][target]['color']
    seed = int(args.seed) if args.seed is not None else (90000 + layout * 3 + target)
    rig = json.loads((ROOT / 'configs/robots/dual_zu7_lab.json').read_text())
    cfg, _ = load_task_args(
        {'task_name': 'handover_block', 'task_config': rig['task_config'], 'policy_name': 'SmolVLA'}
    )
    cfg.update(
        save_data=False,
        need_plan=True,
        eval_mode=False,
        render_freq=0,
        save_freq=10 if args.collect else None,
        save_path=str(out / 'raw'),
    )
    task = class_decorator('handover_block')
    install_scene(task, spec)
    start_wall = time.perf_counter()
    task.setup_demo(now_ep_num=0, seed=seed, **cfg)
    initial_condition = apply_left_offset(task, sample_left_offset(seed, float(args.initial_offset)))

    if args.collect:
        task.save_data = True
        task._jaka_capture_active = True
        task._take_picture(_jaka_force=True)

    r = task.robot
    for arm in ('left', 'right'):
        pl = getattr(r, f'{arm}_planner')
        wall = pl.robot_origion_pose.inv() * sapien.Pose([0, 2, 1.5])
        pl.project_world['cuboid']['background_wall'] = {
            'dims': [6, 0.2, 3],
            'pose': list(wall.p) + list(wall.q),
        }
        for i, actor in enumerate(task.lab_objects):
            if i == target:
                continue
            local = pl.robot_origion_pose.inv() * actor.get_pose()
            dims = (np.array(spec['objects'][i]['half_size']) * 2 + 0.012).tolist()
            pl.project_world['cuboid'][f'distractor_{i}'] = {
                'dims': dims,
                'pose': list(local.p) + list(local.q),
            }

    arms_map = {
        link.entity.global_id: arm
        for arm in ('left', 'right')
        for link in getattr(r, f'{arm}_entity').get_links()
    }
    contacts = {}
    orig_step = task._jaka_step
    t0 = task._jaka_sim_steps
    video = (
        None
        if args.no_review_video
        else ReviewVideo(
            task,
            out / f'layout_{layout}_target_{target}_bimanual.mp4',
            25,
            'LAB BIMANUAL RELAY EXPERT',
            seed,
        )
    )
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
            entry = contacts.setdefault(
                key, {'pair': labels, 'ticks': 0, 'peak_impulse_ns': 0.0, 'first_time_s': now}
            )
            entry['ticks'] += 1
            entry['last_time_s'] = now
            if impulse > entry['peak_impulse_ns']:
                entry['peak_impulse_ns'] = impulse
        if video and (task._jaka_sim_steps - t0) % 10 == 0:
            video.write(video.capture(task.get_obs()), now, stage_label[0])

    task._jaka_step = tracked_step

    half_size = np.array(spec['objects'][target]['half_size'], dtype=float)
    result_summary = {
        'layout': layout,
        'target': target,
        'color': color,
        'seed': seed,
        'instruction': spec['instruction'],
        'relay_xy': list(args.relay_xy),
        'pad_xy': list(args.pad_xy),
        'initial_condition': initial_condition,
        'stages_completed': [],
        'success': False,
        'error': None,
    }

    try:
        if video:
            video.write(video.capture(task.get_obs()), 0.0, 'INIT / BIMANUAL RELAY', 25)

        # 1. Left arm grasp & lift
        stage_label[0] = '1/6 LEFT GRASP & LIFT'
        print(stage_label[0], flush=True)
        _, pre_g, g_pose, first_g, second_g = plan_grasp_topdown(task, 'left', task.box, half_size)
        execute_joint_trajectory(task, 'left', first_g)
        execute_joint_trajectory(task, 'left', second_g)
        set_gripper_smooth(task, 'left', 0.0, steps=15)
        hold_steps(task, 50)
        l_ent, l_idx = arm_joint_indices(r, 'left')
        lift_traj = plan_cartesian(
            r.left_planner,
            l_ent.get_qpos()[l_idx].copy(),
            r._trans_from_gripper_to_endlink(pre_g, arm_tag='left'),
        )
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
        ret_traj = plan_cartesian(
            r.left_planner,
            l_ent.get_qpos()[l_idx].copy(),
            r._trans_from_gripper_to_endlink(pre_rel, arm_tag='left'),
        )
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
        lift_r = plan_cartesian(
            r.right_planner,
            r_ent.get_qpos()[r_idx].copy(),
            r._trans_from_gripper_to_endlink(pre_rg, arm_tag='right'),
        )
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
        ret_r = plan_cartesian(
            r.right_planner,
            r_ent.get_qpos()[r_idx].copy(),
            r._trans_from_gripper_to_endlink(pre_pad, arm_tag='right'),
        )
        execute_joint_trajectory(task, 'right', ret_r)
        hold_steps(task, 100)
        result_summary['stages_completed'].append('right_place_pad')

        # 6. Verify final placement
        box_pos = task.box.get_pose().p
        xy_err = float(np.linalg.norm(box_pos[:2] - np.array(args.pad_xy)))
        r_open = float(r.get_right_gripper_val())
        bad_c = [c['pair'] for c in contacts.values() if lab_bimanual_forbidden_contact(c['pair'])]
        interarm = [
            c['pair']
            for c in contacts.values()
            if any(s.startswith('left:') for s in c['pair']) and any(s.startswith('right:') for s in c['pair'])
        ]
        placed_ok = (xy_err < 0.045) and (box_pos[2] > 0.74) and (r_open > 0.85)
        duration = round((task._jaka_sim_steps - t0) * 0.004, 2)
        result_summary.update(
            final_box_xyz=box_pos.tolist(),
            pad_xy_err_cm=round(xy_err * 100, 2),
            right_gripper_open=round(r_open, 3),
            sim_seconds=duration,
            wall_seconds=round(time.perf_counter() - start_wall, 2),
            forbidden_contacts=bad_c,
            interarm_contacts=interarm,
            placed_ok=placed_ok,
            success=bool(placed_ok and not bad_c and not interarm),
        )
        stage_label[0] = '6/6 SUCCESS' if result_summary['success'] else '6/6 FAILED'
        if video:
            video.write(video.capture(task.get_obs()), duration, stage_label[0], 50)
    except Exception as exc:
        result_summary['error'] = repr(exc)
        result_summary['wall_seconds'] = round(time.perf_counter() - start_wall, 2)
        print('PROBE_ERROR:', repr(exc), flush=True)
    finally:
        if video:
            video.close()
        duration_s = (task._jaka_sim_steps - t0) * 0.004
        if args.collect:
            if result_summary['success'] and duration_s >= 0.04:
                task.merge_pkl_to_hdf5_video(instructions=[spec['instruction']])
                raw = out / 'raw'
                identity = {
                    'robot_id': rig['robot_id'],
                    'rig': rig,
                    'scene_spec': spec,
                    'urdf_sha256': rig_urdf_hash(rig),
                    'task_scope': 'bimanual_relay_handover',
                    'seed': seed,
                    'initial_condition': initial_condition,
                    'expert_probe_passed': True,
                    'requires_bounded_servo_replay_acceptance': True,
                }
                (raw / 'robot_identity.json').write_text(json.dumps(identity, indent=2) + '\n')
                (raw / 'seed.txt').write_text(f'{seed}\n')
                with h5py.File(raw / 'data/episode_0000000.hdf5', 'r+') as hf:
                    hf.attrs['robot_id'] = identity['robot_id']
                    hf.attrs['rig_urdf_sha256'] = identity['urdf_sha256']
                    hf.attrs['task_scope'] = identity['task_scope']
                result_summary['dataset_saved'] = True
            else:
                result_summary['dataset_saved'] = False
            task.remove_data_cache()
        (out / 'contacts.json').write_text(json.dumps(list(contacts.values()), indent=2) + '\n')
        (out / 'result.json').write_text(json.dumps(result_summary, indent=2) + '\n')
        print(json.dumps(result_summary, indent=2), flush=True)
        task.close_env(clear_cache=True)
    return result_summary


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--layout', type=int, default=0)
    p.add_argument('--target', type=int, default=0)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--scene-spec', type=Path, default=None)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--relay-xy', type=float, nargs=2, default=[0.06, 0.28])
    p.add_argument('--pad-xy', type=float, nargs=2, default=[0.30, 0.30])
    p.add_argument('--initial-offset', type=float, default=0.0)
    p.add_argument('--collect', action='store_true')
    p.add_argument('--no-review-video', action='store_true')
    return p


def main():
    args = build_parser().parse_args()
    run_episode(args)


if __name__ == '__main__':
    main()
