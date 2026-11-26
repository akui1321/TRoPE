"""The six correspondence-based metrics in Appendix A.3.1.

Predictions and targets must share coordinates, frames and vertex indexing.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from topology import mesh_graph


def contact_events(target, faces, contact=0.02, separation=0.10, far_hops=20):
    """Construct contact-to-separation events from GT and reference topology.

    Candidates are the union of GT contacts. Keep the first eligible contact and first subsequent separation per pair.
    """
    candidates = [cKDTree(frame).query_pairs(contact, output_type='ndarray') for frame in target]
    pairs = np.unique(np.concatenate(candidates, axis=0), axis=0)
    graph = mesh_graph(target.shape[1], faces)
    _, labels = connected_components(graph, directed=False)
    keep = labels[pairs[:, 0]] != labels[pairs[:, 1]]
    same_ids = np.flatnonzero(~keep)
    for source in np.unique(pairs[same_ids, 0]):
        ids = same_ids[pairs[same_ids, 0] == source]
        distances = dijkstra(graph, directed=False, unweighted=True,
                              indices=int(source), limit=far_hops + 1)
        keep[ids] = distances[pairs[ids, 1]] > far_hops
    pairs = pairs[keep]
    distances = np.linalg.norm(target[:, pairs[:, 0]] - target[:, pairs[:, 1]], axis=-1)
    events = []
    for pair in range(len(pairs)):
        contacts = np.flatnonzero(distances[:, pair] < contact)
        for first in contacts:
            separated = np.flatnonzero(distances[first + 1:, pair] > separation)
            if len(separated):
                events.append((pair, first, first + 1 + separated[0]))
                break
    return pairs, np.asarray(events, dtype=np.int64).reshape(-1, 3)


def evaluate_clip(prediction, target, pairs, events, separation=0.10, scale=1000.0):
    prediction, target = np.asarray(prediction), np.asarray(target)
    if (prediction.shape != target.shape or target.ndim != 3 or target.shape[-1] != 3
            or min(target.shape[:2]) < 1 or not np.isfinite(target).all()
            or not np.isfinite(prediction).all()):
        raise ValueError('Expected finite, matching [T, V, 3] prediction and GT arrays.')
    for value, columns, name in ((pairs, 2, 'pairs'), (events, 3, 'events')):
        value = np.asarray(value)
        if value.ndim != 2 or value.shape[1] != columns or not np.issubdtype(value.dtype, np.integer):
            raise ValueError(f'{name} must be integer [N, {columns}].')
    pairs, events = np.asarray(pairs, dtype=np.int64), np.asarray(events, dtype=np.int64)
    if pairs.size and (pairs.min() < 0 or pairs.max() >= target.shape[1]):
        raise ValueError('Event endpoint outside original vertex indexing.')
    if events.size and ((events < 0).any() or (events[:, 0] >= len(pairs)).any()
            or (events[:, 1:] >= len(target)).any() or (events[:, 1] >= events[:, 2]).any()):
        raise ValueError('Invalid event pair or frame index.')
    error = np.linalg.norm(prediction - target, axis=-1)
    per_vertex = error.mean(axis=0)
    result = dict(EucD=float(error.mean() * scale), WVE=float(per_vertex.max() * scale),
                  FMVE=float(error.max(axis=1).mean() * scale), EETE25=None,
                  SFR=None, MSD=None, events=len(events), failures=0, deficit_sum=0.0)
    if len(events):
        endpoints = np.unique(pairs[events[:, 0]].ravel())
        count = max(1, math.ceil(0.25 * len(endpoints)))
        result['EETE25'] = float(np.partition(per_vertex[endpoints], -count)[-count:].mean() * scale)
        pred_distance = np.linalg.norm(prediction[:, pairs[:, 0]] - prediction[:, pairs[:, 1]], axis=-1)
        gt_distance = np.linalg.norm(target[:, pairs[:, 0]] - target[:, pairs[:, 1]], axis=-1)
        for pair, first, last in events:
            result['failures'] += int(pred_distance[first + 1:, pair].max() < separation)
            interval = slice(first, last + 1)
            result['deficit_sum'] += float(np.maximum(gt_distance[interval, pair]
                                                      - pred_distance[interval, pair], 0).mean() * scale)
        result['SFR'] = 100 * result['failures'] / len(events)
        result['MSD'] = result['deficit_sum'] / len(events)
    return result


def aggregate(rows):
    events = sum(row['events'] for row in rows)
    result = {key: float(np.mean([row[key] for row in rows])) for key in ('EucD', 'WVE', 'FMVE')}
    tails = [row['EETE25'] for row in rows if row['events']]
    result.update(EETE25=float(np.mean(tails)) if tails else None,
                  SFR=100 * sum(row['failures'] for row in rows) / events if events else None,
                  MSD=sum(row['deficit_sum'] for row in rows) / events if events else None,
                  clips=len(rows), event_clips=len(tails), events=events)
    return result


def main():
    parser = argparse.ArgumentParser(description='Evaluate correspondence-based mesh trajectories.')
    parser.add_argument('--prediction', required=True, help='NPZ file or directory of NPZ files.')
    parser.add_argument('--target', required=True, help='GT NPZ file or directory with identical filenames.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--scale', type=float, default=1000.0)
    args = parser.parse_args()
    source, target_path = Path(args.prediction), Path(args.target)
    paths = sorted(source.glob('*.npz')) if source.is_dir() else [source]
    if not paths:
        raise ValueError('No prediction NPZ files found.')
    rows = []
    for path in paths:
        gt_path = target_path / path.name if target_path.is_dir() else target_path
        with np.load(path, allow_pickle=False) as pred_pack, np.load(gt_path, allow_pickle=False) as gt_pack:
            prediction = pred_pack['prediction']
            target = gt_pack['gt']
            faces = gt_pack['faces']
            if 'faces' in pred_pack and not np.array_equal(pred_pack['faces'], faces):
                raise ValueError(f'{path.name}: prediction and GT faces differ.')
            if ('frame_indices' in pred_pack and 'frame_indices' in gt_pack
                    and not np.array_equal(pred_pack['frame_indices'], gt_pack['frame_indices'])):
                raise ValueError(f'{path.name}: prediction and GT frame indices differ.')
            if ('pairs' in gt_pack) != ('events' in gt_pack):
                raise ValueError('GT must supply both pairs and events, or neither.')
            frozen = 'events' in gt_pack
            pairs, events = (gt_pack['pairs'], gt_pack['events']) if frozen else contact_events(target, faces)
            score = evaluate_clip(prediction, target, pairs, events, scale=args.scale)
            rows.append(dict(sample=path.stem, event_source='frozen GT' if frozen else 'GT discovery', **score))
    result = dict(metrics=aggregate(rows), distance_scale=args.scale,
                   aggregation='clip mean for EucD/WVE/FMVE/EETE25; event mean for SFR/MSD',
                   sfr_unit='percent', samples=rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
