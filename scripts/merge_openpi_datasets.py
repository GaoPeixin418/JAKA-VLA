"""Merge two audited OpenPI v2.1 Zu7 datasets with strict identity and task-index remapping."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path('/data/jaka-vla')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sources', nargs='+', required=True, help='Dataset names under data/openpi')
    p.add_argument('--output', required=True, help='Output dataset name under data/openpi')
    args = p.parse_args()

    out_dir = ROOT / 'data/openpi' / args.output
    if out_dir.exists():
        raise FileExistsError(out_dir)

    src_dirs = [ROOT / 'data/openpi' / s for s in args.sources]
    base_ident = json.loads((src_dirs[0] / 'meta/project_identity.json').read_text())
    base_info = json.loads((src_dirs[0] / 'meta/info.json').read_text())
    ident_keys = ('robot_id', 'urdf_sha256', 'rig', 'task_scope')
    for sd in src_dirs[1:]:
        ident = json.loads((sd / 'meta/project_identity.json').read_text())
        info = json.loads((sd / 'meta/info.json').read_text())
        for k in ident_keys:
            if ident.get(k) != base_ident.get(k):
                raise ValueError(f'Identity mismatch on {k} between {src_dirs[0].name} and {sd.name}')
        if info['fps'] != base_info['fps'] or info['features'] != base_info['features']:
            raise ValueError(f'Feature/FPS mismatch in {sd.name}')

    tmp_dir = out_dir.with_name(out_dir.name + '.tmp')
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (tmp_dir / 'data/chunk-000').mkdir(parents=True)
    (tmp_dir / 'meta').mkdir(parents=True)

    task_to_idx = {}
    unified_tasks = []
    unified_episodes = []
    unified_ep_stats = []
    merged_scenes = {}
    merged_init_conds = {}
    seen_sha = set()
    ep_offset = 0
    frame_offset = 0
    provenance = []

    try:
        for s_idx, sd in enumerate(src_dirs):
            ident = json.loads((sd / 'meta/project_identity.json').read_text())
            src_tasks = [json.loads(l) for l in (sd / 'meta/tasks.jsonl').read_text().splitlines() if l.strip()]
            src_task_map = {}
            for t in src_tasks:
                text = t['task']
                if text not in task_to_idx:
                    idx = len(unified_tasks)
                    task_to_idx[text] = idx
                    unified_tasks.append({'task_index': idx, 'task': text})
                src_task_map[int(t['task_index'])] = task_to_idx[text]

            eps = [json.loads(l) for l in (sd / 'meta/episodes.jsonl').read_text().splitlines() if l.strip()]
            ep_stats_list = [json.loads(l) for l in (sd / 'meta/episodes_stats.jsonl').read_text().splitlines() if l.strip()]
            ep_stats_by_idx = {int(x['episode_index']): x for x in ep_stats_list}
            src_scenes = ident.get('scenes_by_episode', {})
            src_inits = ident.get('initial_conditions_by_episode', {})

            start_ep = ep_offset
            for ep in eps:
                old_ep = int(ep['episode_index'])
                src_pq = sd / 'data/chunk-000' / f'episode_{old_ep:06d}.parquet'
                file_hash = sha256(src_pq)
                if file_hash in seen_sha:
                    raise ValueError(f'Duplicate episode parquet sha256: {src_pq}')
                seen_sha.add(file_hash)

                new_ep = ep_offset
                dst_pq = tmp_dir / 'data/chunk-000' / f'episode_{new_ep:06d}.parquet'

                needs_rewrite = (new_ep != old_ep) or (frame_offset != 0) or any(k != v for k, v in src_task_map.items())
                if not needs_rewrite:
                    os.link(src_pq, dst_pq)
                else:
                    tbl = pq.read_table(src_pq)
                    n_rows = tbl.num_rows
                    if n_rows != int(ep['length']):
                        raise ValueError(f'Row count mismatch in {src_pq}: {n_rows} != {ep["length"]}')
                    new_ep_col = pa.array([new_ep] * n_rows, type=pa.int64())
                    new_idx_col = pa.array(list(range(frame_offset, frame_offset + n_rows)), type=pa.int64())
                    old_ti = tbl['task_index'].to_pylist()
                    new_ti_col = pa.array([src_task_map[int(x)] for x in old_ti], type=pa.int64())
                    tbl = tbl.set_column(tbl.schema.get_field_index('episode_index'), 'episode_index', new_ep_col)
                    tbl = tbl.set_column(tbl.schema.get_field_index('index'), 'index', new_idx_col)
                    tbl = tbl.set_column(tbl.schema.get_field_index('task_index'), 'task_index', new_ti_col)
                    pq.write_table(tbl, dst_pq)

                unified_episodes.append({'episode_index': new_ep, 'tasks': ep['tasks'], 'length': int(ep['length'])})
                st = dict(ep_stats_by_idx[old_ep])
                st['episode_index'] = new_ep
                unified_ep_stats.append(st)
                if str(old_ep) in src_scenes:
                    merged_scenes[str(new_ep)] = src_scenes[str(old_ep)]
                if str(old_ep) in src_inits:
                    merged_init_conds[str(new_ep)] = src_inits[str(old_ep)]

                ep_offset += 1
                frame_offset += int(ep['length'])

            provenance.append({
                'dataset': sd.name,
                'episode_start': start_ep,
                'episode_end_exclusive': ep_offset,
                'episodes': len(eps),
                'task_remap': src_task_map,
            })

        info = dict(base_info)
        info['total_episodes'] = ep_offset
        info['total_frames'] = frame_offset
        info['total_tasks'] = len(unified_tasks)
        info['splits'] = {'train': f'0:{ep_offset}'}
        (tmp_dir / 'meta/info.json').write_text(json.dumps(info, indent=4) + '\n')
        (tmp_dir / 'meta/tasks.jsonl').write_text('\n'.join(json.dumps(t) for t in unified_tasks) + '\n')
        (tmp_dir / 'meta/episodes.jsonl').write_text('\n'.join(json.dumps(e) for e in unified_episodes) + '\n')
        (tmp_dir / 'meta/episodes_stats.jsonl').write_text('\n'.join(json.dumps(s) for s in unified_ep_stats) + '\n')

        merged_ident = dict(base_ident)
        merged_ident['scenes_by_episode'] = merged_scenes
        merged_ident['initial_conditions_by_episode'] = merged_init_conds
        merged_ident['openpi_merge_provenance'] = provenance
        (tmp_dir / 'meta/project_identity.json').write_text(json.dumps(merged_ident, indent=2) + '\n')

        os.replace(tmp_dir, out_dir)
        print(json.dumps({'output': str(out_dir), 'episodes': ep_offset, 'frames': frame_offset,
                          'tasks': unified_tasks, 'provenance': provenance}, indent=2))
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


if __name__ == '__main__':
    main()
