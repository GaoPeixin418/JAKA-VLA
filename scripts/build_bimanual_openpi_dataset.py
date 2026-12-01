"""Build an OpenPI v2.1 LeRobot dataset directly from accepted bimanual HDF5 episodes.

Reads one or more progress.json manifests produced by scripts/collect_lab_bimanual_relay.py,
keeps ONLY accepted (probe + bounded-servo replay + contact-audit passed) episodes,
decodes original JPEG camera frames directly to RGB (no intermediate lossy MP4 re-encode),
validates 25 Hz uniform timestamps and 14-D finite state/action vectors, and writes
an OpenPI-compatible LeRobot v2.1 dataset ready for prepare_pi05_stats.py and train_pi05_zu7.py.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import h5py
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


CAMERAS = {
    'cam_head': 'image',
    'cam_left_wrist': 'left_wrist_image',
    'cam_right_wrist': 'right_wrist_image',
}

STATE_KEYS = [
    'left_arm_joint_states',
    'left_ee_joint_states',
    'right_arm_joint_states',
    'right_ee_joint_states',
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def decode_rgb(jpeg_bytes) -> np.ndarray:
    arr = np.frombuffer(bytes(jpeg_bytes), dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Failed to decode JPEG camera frame')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape != (240, 320, 3):
        raise ValueError(f'Unexpected decoded image shape: {rgb.shape}')
    return rgb


def load_accepted_entries(progress_files: list[Path]):
    entries = []
    seen_keys = set()
    for pf in progress_files:
        data = json.loads(pf.read_text())
        for row in data.get('attempts', []):
            if not row.get('accepted'):
                continue
            key = row['key']
            if key in seen_keys:
                continue
            seen_keys.add(key)
            hdf5_path = Path(row['probe']) / 'raw/data/episode_0000000.hdf5'
            id_path = Path(row['probe']) / 'raw/robot_identity.json'
            if not hdf5_path.is_file() or not id_path.is_file():
                raise FileNotFoundError(f'Missing HDF5 or identity for accepted episode {key}')
            entries.append((row, hdf5_path, id_path))
    entries.sort(key=lambda item: (int(item[0]['layout']), int(item[0]['target'])))
    return entries


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--progress-files', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repo-id', required=True)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    entries = load_accepted_entries(args.progress_files)
    if not entries:
        raise RuntimeError('No accepted episodes found in provided progress files')

    color_counts = Counter(row['color'] for row, _, _ in entries)
    target_counts = Counter(int(row['target']) for row, _, _ in entries)
    layouts = sorted({int(row['layout']) for row, _, _ in entries})
    print(json.dumps({
        'accepted_episodes': len(entries),
        'unique_layouts': len(layouts),
        'color_counts': dict(color_counts),
        'target_counts': dict(target_counts),
    }, indent=2), flush=True)

    if args.dry_run:
        # Validate first episode HDF5 decoding & shapes
        row, hdf5_path, id_path = entries[0]
        with h5py.File(hdf5_path, 'r') as f:
            state = np.concatenate([f['state'][k][:] for k in STATE_KEYS], axis=1).astype(np.float32)
            actions = np.concatenate([f['action'][k][:] for k in STATE_KEYS], axis=1).astype(np.float32)
            ts = f['observation_timestamps'][:]
            rgb = decode_rgb(f['vision/cam_head/colors'][0])
        assert state.shape == actions.shape and state.shape[1] == 14
        assert np.allclose(np.diff(ts), 0.04, atol=1e-5)
        print(f'DRY_RUN_OK: sample={row["key"]} frames={len(state)} rgb_shape={rgb.shape} mean_rgb={rgb.mean(axis=(0,1)).round(2).tolist()}')
        return

    if args.output.exists():
        raise FileExistsError(f'Output directory already exists: {args.output}')

    first_id = json.loads(entries[0][2].read_text())
    expected_robot = first_id['robot_id']
    expected_urdf = first_id['urdf_sha256']

    features = {
        'image': {'dtype': 'image', 'shape': (240, 320, 3), 'names': ['height', 'width', 'channel']},
        'left_wrist_image': {'dtype': 'image', 'shape': (240, 320, 3), 'names': ['height', 'width', 'channel']},
        'right_wrist_image': {'dtype': 'image', 'shape': (240, 320, 3), 'names': ['height', 'width', 'channel']},
        'state': {'dtype': 'float32', 'shape': (14,), 'names': ['state']},
        'actions': {'dtype': 'float32', 'shape': (14,), 'names': ['actions']},
    }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=args.output,
        robot_type=expected_robot,
        fps=25,
        features=features,
        use_videos=False,
        image_writer_threads=4,
    )

    checks = []
    scenes_by_episode = {}
    total_frames = 0
    for ep_idx, (row, hdf5_path, id_path) in enumerate(entries):
        ep_id = json.loads(id_path.read_text())
        if ep_id['robot_id'] != expected_robot or ep_id['urdf_sha256'] != expected_urdf:
            raise ValueError(f'Robot/URDF identity mismatch in {row["key"]}')
        scenes_by_episode[str(ep_idx)] = ep_id['scene_spec']
        task_text = ep_id['scene_spec']['instruction']

        with h5py.File(hdf5_path, 'r') as f:
            if f.attrs.get('state_semantics') != 'measured_qpos':
                raise ValueError(f'Unexpected state_semantics in {hdf5_path}')
            state = np.concatenate([f['state'][k][:] for k in STATE_KEYS], axis=1).astype(np.float32)
            actions = np.concatenate([f['action'][k][:] for k in STATE_KEYS], axis=1).astype(np.float32)
            ts = np.asarray(f['observation_timestamps'][:], dtype=np.float64)
            next_ts = np.asarray(f['action_timestamps'][:], dtype=np.float64)
            if len(state) != len(actions) or len(state) != len(ts):
                raise ValueError(f'Length mismatch in {row["key"]}')
            if not np.isfinite(state).all() or not np.isfinite(actions).all():
                raise ValueError(f'Non-finite state/action in {row["key"]}')
            if len(ts) > 1 and not np.allclose(np.diff(ts), 0.04, atol=1e-5):
                raise ValueError(f'Non-uniform timestamps in {row["key"]}')
            if not np.allclose(next_ts - ts, 0.04, atol=1e-5):
                raise ValueError(f'Action timestamp offset mismatch in {row["key"]}')

            cam_arrays = {dst: f['vision'][src]['colors'][:] for src, dst in CAMERAS.items()}

        for t in range(len(state)):
            frame = {
                'state': state[t],
                'actions': actions[t],
                'task': task_text,
            }
            for dst, raw_seq in cam_arrays.items():
                frame[dst] = decode_rgb(raw_seq[t])
            dataset.add_frame(frame)
        dataset.save_episode()
        total_frames += len(state)
        checks.append({
            'episode_index': ep_idx,
            'key': row['key'],
            'layout': int(row['layout']),
            'target': int(row['target']),
            'color': row['color'],
            'seed': int(row['seed']),
            'frames': int(len(state)),
            'task': task_text,
            'probe_pad_xy_err_cm': row.get('probe_pad_xy_err_cm'),
            'replay_pad_xy_err_cm': row.get('replay_result', {}).get('final_pad_xy_err_cm'),
            'hdf5_sha256': sha256(hdf5_path),
        })
        print(f'[{ep_idx+1}/{len(entries)}] Saved {row["key"]} ({row["color"]}, {len(state)} frames)', flush=True)

    project_identity = {
        'robot_id': expected_robot,
        'rig': first_id['rig'],
        'urdf_sha256': expected_urdf,
        'task_scope': 'bimanual_relay_handover',
        'state_semantics': 'measured_qpos_and_gripper_aperture_14d',
        'action_semantics': 'next_sample_absolute_drive_targets_14d',
        'fps': 25,
        'episodes': len(checks),
        'total_frames': total_frames,
        'unique_layouts': layouts,
        'color_counts': dict(color_counts),
        'target_counts': dict(target_counts),
        'scenes_by_episode': scenes_by_episode,
    }
    (args.output / 'meta/project_identity.json').write_text(json.dumps(project_identity, indent=2) + '\n')

    manifest = {
        'repo_id': args.repo_id,
        'output': str(args.output.resolve()),
        'progress_files': [str(p.resolve()) for p in args.progress_files],
        'episodes': len(checks),
        'total_frames': total_frames,
        'color_counts': dict(color_counts),
        'target_counts': dict(target_counts),
        'image_semantics': 'Direct HDF5 JPEG -> RGB PNG conversion (no intermediate MP4 re-encode)',
        'episodes_detail': checks,
    }
    (args.output / 'jaka_conversion_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'completed': True, 'episodes': len(checks), 'total_frames': total_frames}, indent=2), flush=True)


if __name__ == '__main__':
    main()
