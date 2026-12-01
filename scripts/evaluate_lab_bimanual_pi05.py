"""Matched unseen-layout evaluation for bimanual relay handover pi0.5 policies.

Supports Fixed vs Adaptive v3 replanning, simulated latency (0/120/240 ms) with
Naive vs Aligned chunk splicing, language ablations, and 4-stage funnel analytics:
  Stage 1: Left arm verified grasp & lift (>5cm, 0.6s hold)
  Stage 2: Target block delivered to center relay zone (within 10cm of [0.06, 0.28])
  Stage 3: Right arm lifted target block from center relay zone (x > -0.02, z > table + half_z + 0.04)
  Stage 4: Target block placed on green pad [0.30, 0.30] (<4.5cm XY, stable 0.4s, right open >85%)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path('/data/jaka-vla')
CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(ROOT))

from jaka_vla.contact_acceptance import lab_bimanual_forbidden_contact
from jaka_vla.lab_scene import scene_spec


def bimanual_instruction(color: str, mode: str = 'normal') -> str:
    if mode == 'empty':
        return ''
    if mode == 'paraphrase':
        return f'Hand the {color} cube from the left arm to the right arm and put it on the green pad.'
    return f'Use the left arm to move the {color} block to the center and the right arm to place it on the green pad.'


def extract_stage_metrics(trace_path: Path, spec: dict, relay_xy=(0.06, 0.28)):
    data = np.load(trace_path)
    ct = data['control_trace']
    # control_trace layout: [step(1), measured(14), vel(14), raw(14), clipped(14), object_xyz(3), left_tcp(7), right_tcp(7)]
    obj_xyz = ct[:, 57:60]
    half_z = float(spec['objects'][spec['target_index']]['half_size'][2])
    rest_z = 0.74 + half_z

    relay_dist = np.linalg.norm(obj_xyz[:, :2] - np.array(relay_xy), axis=1)
    min_relay_dist_cm = float(relay_dist.min() * 100.0)
    reached_relay = bool(np.any((relay_dist < 0.10) & (obj_xyz[:, 2] < rest_z + 0.04)))

    # Right arm lift from center/right side: x > -0.02 and lifted > 4 cm above table
    right_lifted = bool(np.any((obj_xyz[:, 0] > -0.02) & (obj_xyz[:, 2] > rest_z + 0.04)))

    # Compute chunk seam jumps (degrees) from measured joint velocity/chunk boundaries if available
    max_jump_deg = 0.0
    mean_jump_deg = 0.0
    if 'chunk_steps' in data:
        csteps = data['chunk_steps']
        jumps = []
        joint_cols = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]
        for s in csteps:
            idx = int(s)
            if 1 <= idx < len(ct):
                dq = np.max(np.abs(ct[idx, joint_cols] - ct[idx - 1, joint_cols]))
                jumps.append(float(np.degrees(dq)))
        if jumps:
            max_jump_deg = round(float(max(jumps)), 3)
            mean_jump_deg = round(float(np.mean(jumps)), 3)

    return {
        'min_relay_dist_cm': round(min_relay_dist_cm, 2),
        'stage2_reached_relay': reached_relay,
        'stage3_right_lifted': right_lifted,
        'max_seam_jump_deg': max_jump_deg,
        'mean_seam_jump_deg': mean_jump_deg,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--deadline', default='2026-12-02T23:59:00+08:00')
    p.add_argument('--max-steps', type=int, default=1500)
    p.add_argument('--layouts', type=int, nargs='+', default=[5030, 5031, 5032, 5033, 5034, 5035])
    p.add_argument('--targets', type=int, choices=[0, 1, 2], nargs='+', default=[0, 1, 2])
    p.add_argument('--k', type=int, choices=range(1, 51), default=25)
    p.add_argument('--replan-mode', choices=['fixed', 'adaptive'], default='fixed')
    p.add_argument('--k-critical', type=int, default=10)
    p.add_argument('--k-min', type=int, default=6)
    p.add_argument('--sim-latency-steps', type=int, default=0)
    p.add_argument('--latency-compensation', choices=['aligned', 'naive'], default='aligned')
    p.add_argument('--split', choices=['development', 'blind_holdout'], default='development')
    p.add_argument('--no-review-video', action='store_true')
    p.add_argument('--instruction-mode', choices=['normal', 'paraphrase', 'empty'], default='normal')
    args = p.parse_args()

    if len(set(args.layouts)) != len(args.layouts) or len(set(args.targets)) != len(args.targets):
        raise ValueError('Duplicate evaluation case')
    if args.split == 'development' and any(l < 5000 or l >= 6000 for l in args.layouts):
        raise ValueError('Development layouts must be in [5000, 6000)')
    if args.split == 'blind_holdout' and any(l < 6000 or l >= 7000 for l in args.layouts):
        raise ValueError('Blind holdout layouts must be in [6000, 7000)')

    run = CODE_ROOT / 'results' / args.name
    run.mkdir(parents=True, exist_ok=False)
    (run / 'logs').mkdir()
    (run / 'scenes').mkdir()
    socket = ROOT / 'run' / f'{args.name}.sock'
    if socket.exists():
        socket.unlink()

    case_count = len(args.layouts) * len(args.targets)
    deadline = datetime.fromisoformat(args.deadline).timestamp()
    rig = json.loads((ROOT / 'configs/robots/dual_zu7_lab.json').read_text())

    report = {
        'checkpoint': str(args.checkpoint),
        'task_scope': 'bimanual_relay_handover',
        'conditions': {
            'K': args.k,
            'H': 50,
            'noise_seed': 42,
            'max_steps': args.max_steps,
            'replan_mode': args.replan_mode,
            'k_critical': args.k_critical,
            'k_min': args.k_min,
            'sim_latency_steps': args.sim_latency_steps,
            'latency_compensation': args.latency_compensation,
            'split': args.split,
            'instruction_mode': args.instruction_mode,
            'layouts': args.layouts,
            'targets': args.targets,
        },
        'rollouts': [],
        'completed': False,
    }

    service_env = os.environ.copy()
    service_env.update(
        HF_LEROBOT_HOME=str(ROOT / 'data/openpi'),
        OPENPI_DATA_HOME='/data/pi05-cache/models',
        XLA_PYTHON_CLIENT_PREALLOCATE='false',
        WANDB_MODE='disabled',
        PYTHONPATH=':'.join(map(str, [CODE_ROOT, ROOT, ROOT / 'repos/openpi/src', ROOT / 'repos/openpi/packages/openpi-client/src'])),
    )

    with (run / 'logs/server.log').open('w') as service_log:
        server = subprocess.Popen(
            [
                '/data/pi05-env/bin/python', '-u', str(CODE_ROOT / 'scripts/policy_server_pi05.py'),
                '--checkpoint', str(args.checkpoint),
                '--reload-output-dir', str(run / 'reload_verification'),
                '--robot-id', rig['robot_id'],
                '--socket', str(socket),
                '--noise-mode', 'fixed',
                '--noise-seed', '42',
                '--connections', str(case_count),
            ],
            cwd=CODE_ROOT,
            env=service_env,
            stdout=service_log,
            stderr=subprocess.STDOUT,
        )
        try:
            startup = time.monotonic() + 360
            while 'READY' not in (run / 'logs/server.log').read_text():
                if server.poll() is not None:
                    raise RuntimeError('Policy service exited early')
                if time.monotonic() > startup:
                    raise TimeoutError('Policy service startup exceeded 360s')
                time.sleep(0.25)

            for layout in args.layouts:
                for target in args.targets:
                    if time.time() >= deadline:
                        break
                    spec = scene_spec(layout, target, args.split)
                    color = spec['objects'][target]['color']
                    spec['instruction'] = bimanual_instruction(color, 'normal')
                    spec['scope'] = 'bimanual_relay_handover'
                    key = f'layout_{layout}_target_{target}'
                    scene_path = run / 'scenes' / f'{key}.json'
                    scene_path.write_text(json.dumps(spec, indent=2) + '\n')
                    seed = 70000 + layout * 3 + target
                    output = run / key
                    instr = bimanual_instruction(color, args.instruction_mode)

                    cmd = [
                        str(ROOT / 'envs/robotwin/bin/python'), '-u', str(CODE_ROOT / 'scripts/eval_v2.py'),
                        '--robot-id', rig['robot_id'],
                        '--rig-config', str(ROOT / 'configs/robots/dual_zu7_lab.json'),
                        '--scene-spec', str(scene_path),
                        '--seed-start', str(seed),
                        '--episodes', '1',
                        '--socket', str(socket),
                        '--output', str(output),
                        '--k', str(args.k),
                        '--replan-mode', args.replan_mode,
                        '--k-critical', str(args.k_critical),
                        '--k-min', str(args.k_min),
                        '--sim-latency-steps', str(args.sim_latency_steps),
                        '--latency-compensation', args.latency_compensation,
                        '--max-steps', str(args.max_steps),
                        '--instruction', instr,
                        '--task-scope', 'bimanual_relay_handover',
                        '--policy-label', 'pi0.5-bimanual',
                    ]
                    if not args.no_review_video:
                        cmd.append('--review-video')
                    if args.instruction_mode != 'normal':
                        cmd.append('--allow-instruction-override')

                    with (run / 'logs' / f'{key}.log').open('w') as log:
                        subprocess.run(cmd, cwd=CODE_ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=900, check=True)

                    res = json.loads((output / 'results.json').read_text())[0]
                    contacts = json.loads((output / f'seed_{seed}_contacts.json').read_text())
                    forbidden = [c['pair'] for c in contacts if lab_bimanual_forbidden_contact(c['pair'])]
                    interarm = [
                        c['pair'] for c in contacts
                        if any(s.startswith('left:') for s in c['pair']) and any(s.startswith('right:') for s in c['pair'])
                    ]
                    stages = extract_stage_metrics(output / f'seed_{seed}_trace.npz', spec)
                    qualified = bool(res['success'] and not res['failure_reason'] and not forbidden and not interarm)
                    row = {
                        'split': args.split,
                        'layout': layout,
                        'target': target,
                        'color': color,
                        'seed': seed,
                        'stage1_left_grasp': bool(res['grasp_success']),
                        'stage2_reached_relay': stages['stage2_reached_relay'],
                        'stage3_right_lifted': stages['stage3_right_lifted'],
                        'stage4_placed_on_pad': bool(res['success']),
                        'qualified_bimanual_success': qualified,
                        'final_pad_xy_err_cm': res.get('final_pad_xy_err_cm'),
                        'min_relay_dist_cm': stages['min_relay_dist_cm'],
                        'planning_calls': res.get('planning_calls'),
                        'steps': res.get('steps'),
                        'sim_seconds': round(float(res.get('sim_seconds', 0.0)), 2),
                        'max_seam_jump_deg': stages['max_seam_jump_deg'],
                        'mean_seam_jump_deg': stages['mean_seam_jump_deg'],
                        'failure_reason': res['failure_reason'],
                        'forbidden_contacts': forbidden,
                        'interarm_contacts': interarm,
                        'results': str(output / 'results.json'),
                    }
                    report['rollouts'].append(row)
                    print(json.dumps(row), flush=True)
                    (run / 'summary.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
                if time.time() >= deadline:
                    break
            report['completed'] = len(report['rollouts']) == case_count
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=10)
            rlist = report['rollouts']
            n = max(1, len(rlist))
            report['summary'] = {
                'episodes': len(rlist),
                'stage1_left_grasp': sum(x['stage1_left_grasp'] for x in rlist),
                'stage2_reached_relay': sum(x['stage2_reached_relay'] for x in rlist),
                'stage3_right_lifted': sum(x['stage3_right_lifted'] for x in rlist),
                'stage4_raw_success': sum(x['stage4_placed_on_pad'] for x in rlist),
                'qualified_bimanual_success': sum(x['qualified_bimanual_success'] for x in rlist),
                'mean_planning_calls': round(sum(x['planning_calls'] or 0 for x in rlist) / n, 2),
                'mean_sim_seconds': round(sum(x['sim_seconds'] for x in rlist) / n, 2),
                'mean_seam_jump_deg': round(sum(x['mean_seam_jump_deg'] for x in rlist) / n, 3),
                'max_seam_jump_deg': round(max((x['max_seam_jump_deg'] for x in rlist), default=0.0), 3),
            }
            (run / 'summary.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    print(json.dumps(report['summary'], indent=2), flush=True)


if __name__ == '__main__':
    main()
