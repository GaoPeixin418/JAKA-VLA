"""Collect bounded, replay-verified dual-Zu7 bimanual tabletop-relay demonstrations.

Features:
  - In-process cuRobo planner reuse via JAKA_REUSE_PLANNER=1 (cuts episodes 2+ from ~5 min to ~30-45 s)
  - Mandatory independent-process bounded-servo replay gate via scripts/eval_v2.py
    (--task-scope bimanual_relay_handover) + lab_bimanual_forbidden_contact audit
  - Resumable atomic progress tracking in <output>/progress.json
  - Train-split layouts default to 4100+ (completely disjoint from dev 5030-5035 & blind 6000-6009)
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path('/data/jaka-vla')
CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE_ROOT), str(CODE_ROOT / 'scripts'), str(ROOT)]

from jaka_vla.contact_acceptance import lab_bimanual_forbidden_contact
from jaka_vla.lab_scene import scene_spec
from jaka_vla.planner_cache import release_scene_entities
from probe_lab_bimanual_relay import bimanual_instruction, run_episode


def atomic_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + '\n')
    tmp.replace(path)


def verify_replay(py: Path, scene_path: Path, probe_dir: Path, replay_dir: Path, seed: int, instruction: str, log_path: Path):
    hdf5 = probe_dir / 'raw/data/episode_0000000.hdf5'
    cmd = [
        str(py), '-u', str(CODE_ROOT / 'scripts/eval_v2.py'),
        '--robot-id', 'dual_jaka_zu7_lab_archive',
        '--rig-config', str(ROOT / 'configs/robots/dual_zu7_lab.json'),
        '--scene-spec', str(scene_path),
        '--instruction', instruction,
        '--task-scope', 'bimanual_relay_handover',
        '--expert-hdf5', str(hdf5),
        '--seed-start', str(seed),
        '--episodes', '1',
        '--max-steps', '1600',
        '--output', str(replay_dir),
    ]
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONIOENCODING='utf-8')
    with log_path.open('w', encoding='utf-8') as f:
        proc = subprocess.run(cmd, cwd=CODE_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=600)
    if proc.returncode != 0:
        return {'passed': False, 'reason': f'eval_v2_exit_{proc.returncode}'}

    rep = json.loads((replay_dir / 'results.json').read_text())[0]
    contacts = json.loads((replay_dir / f'seed_{seed}_contacts.json').read_text())
    bad = [c['pair'] for c in contacts if lab_bimanual_forbidden_contact(c['pair'])]
    interarm = [
        c['pair'] for c in contacts
        if any(s.startswith('left:') for s in c['pair']) and any(s.startswith('right:') for s in c['pair'])
    ]
    passed = bool(rep.get('success')) and rep.get('failure_reason') is None and not bad and not interarm
    return {
        'passed': passed,
        'success': bool(rep.get('success')),
        'failure_reason': rep.get('failure_reason'),
        'sim_seconds': rep.get('sim_seconds'),
        'final_pad_xy_err_cm': rep.get('final_pad_xy_err_cm'),
        'forbidden_contacts': bad,
        'interarm_contacts': interarm,
        'tracking_joint_mae_rad': rep.get('tracking_joint_mae_rad'),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--layout-start', type=int, default=4100)
    p.add_argument('--layouts', type=int, default=20)
    p.add_argument('--targets', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--relay-xy', type=float, nargs=2, default=[0.06, 0.28])
    p.add_argument('--pad-xy', type=float, nargs=2, default=[0.30, 0.30])
    p.add_argument('--initial-offset', type=float, default=0.0)
    p.add_argument('--review-every', type=int, default=5, help='Save extra HD ReviewVideo on every Nth layout (0=none)')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()

    out = args.output if args.output.is_absolute() else (CODE_ROOT / args.output)
    if out.exists() and not args.resume:
        raise FileExistsError(f'{out} already exists; pass --resume to continue')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'scenes').mkdir(exist_ok=True)
    (out / 'logs').mkdir(exist_ok=True)

    progress_path = out / 'progress.json'
    if args.resume and progress_path.exists():
        report = json.loads(progress_path.read_text())
        done_keys = {a['key'] for a in report.get('attempts', [])}
    else:
        report = {
            'scope': 'bimanual_relay_handover_expert_collection',
            'layout_start': args.layout_start,
            'layouts': args.layouts,
            'targets': args.targets,
            'relay_xy': args.relay_xy,
            'pad_xy': args.pad_xy,
            'initial_offset': args.initial_offset,
            'attempts': [],
            'accepted': 0,
            'completed': False,
        }
        done_keys = set()

    py = ROOT / 'envs/robotwin/bin/python'
    os.environ['JAKA_REUSE_PLANNER'] = '1'
    t_start = time.perf_counter()

    for idx_l in range(args.layouts):
        layout = args.layout_start + idx_l
        for target in args.targets:
            key = f'layout_{layout:04d}_target_{target}'
            if key in done_keys:
                print(f'[SKIP] {key} already recorded', flush=True)
                continue

            spec = scene_spec(layout, target, 'train')
            color = spec['objects'][target]['color']
            spec['instruction'] = bimanual_instruction(color)
            spec['scope'] = 'bimanual_relay_handover'
            scene_path = out / 'scenes' / f'{key}.json'
            scene_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + '\n')

            seed = 200000 + layout * 10 + target
            probe_dir = out / f'{key}_probe'
            replay_dir = out / f'{key}_replay'
            keep_video = (args.review_every > 0) and (idx_l % args.review_every == 0) and (target == 0)

            print(f'\n=== [{len(report["attempts"])+1}/{args.layouts*len(args.targets)}] {key} (color={color}, seed={seed}) ===', flush=True)
            row = {
                'key': key,
                'layout': layout,
                'target': target,
                'color': color,
                'seed': seed,
                'scene': str(scene_path),
                'probe': str(probe_dir),
                'replay': str(replay_dir),
                'accepted': False,
            }
            ep_args = SimpleNamespace(
                layout=layout,
                target=target,
                seed=seed,
                scene_spec=scene_path,
                output=probe_dir,
                relay_xy=args.relay_xy,
                pad_xy=args.pad_xy,
                initial_offset=args.initial_offset,
                collect=True,
                no_review_video=not keep_video,
            )
            try:
                probe_res = run_episode(ep_args)
            finally:
                release_scene_entities()
                gc.collect()

            row['probe_success'] = bool(probe_res.get('success'))
            row['probe_pad_xy_err_cm'] = probe_res.get('pad_xy_err_cm')
            row['probe_sim_seconds'] = probe_res.get('sim_seconds')
            row['probe_wall_seconds'] = probe_res.get('wall_seconds')
            row['probe_error'] = probe_res.get('error')

            if row['probe_success'] and (probe_dir / 'raw/data/episode_0000000.hdf5').is_file():
                replay_res = verify_replay(
                    py, scene_path, probe_dir, replay_dir, seed, spec['instruction'],
                    out / 'logs' / f'{key}_replay.log',
                )
                row['replay_result'] = replay_res
                row['accepted'] = bool(replay_res.get('passed'))
                if row['accepted']:
                    report['accepted'] += 1
                    print(
                        f'[ACCEPTED #{report["accepted"]}] {key}: probe_err={row["probe_pad_xy_err_cm"]}cm, '
                        f'replay_err={replay_res.get("final_pad_xy_err_cm")}cm, wall={row["probe_wall_seconds"]}s',
                        flush=True,
                    )
                else:
                    print(f'[REPLAY REJECTED] {key}: {replay_res}', flush=True)
            else:
                print(f'[PROBE FAILED] {key}: err={row["probe_error"]}', flush=True)

            report['attempts'].append(row)
            report['elapsed_seconds'] = round(time.perf_counter() - t_start, 1)
            atomic_json(progress_path, report)

    report['completed'] = True
    report['elapsed_seconds'] = round(time.perf_counter() - t_start, 1)
    atomic_json(progress_path, report)
    print(f'\nDONE: accepted {report["accepted"]}/{len(report["attempts"])} in {report["elapsed_seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
