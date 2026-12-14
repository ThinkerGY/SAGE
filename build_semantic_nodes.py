#!/usr/bin/env python3
"""SAGE Step 2.2: construct semantic nodes by posterior-threshold soft assignment.

Paper: Appendix D.1/D.3, Table 8, Algorithm 1 line 2. This script consumes
Step 2.1's actual GMM posterior matrix. It never refits the GMM, re-encodes
passages, duplicates passage vectors, or reads benchmark queries.

The paper does not disclose tau_gmm. The default calibration uses only the
corpus posterior distribution and Table 8's rounded mean assignments as a
reproduction target. A single strict threshold is used for each dataset.
Coverage constraints are checked, not enforced by adding artificial edges.
Place this script alongside fit_gmm.py (shared artifact validation helpers).
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout

from fit_gmm import (PAPER, PROJECT_ROOT, FIT_FILES, FIT_MANIFEST, SCHEMA as FIT_SCHEMA,
                     atomic_json, atomic_jsonl, hashes, load_step1, read_json,
                     sha256_file, validate_posterior)

LOG = logging.getLogger(__name__)
SCHEMA = 'sage-semantic-nodes-1.0'
OUTPUTS = ('node_memberships.jsonl', 'passage_memberships.jsonl',
           'clustering_stats.json', 'gmm_config.json')
MANIFEST = 'gmm_manifest.json'


def load_fit(dataset, args, out):
    _, ids, step1 = load_step1(dataset, args.artifacts_dir, args.allow_count_mismatch)
    fit_path = out / FIT_MANIFEST
    fit = read_json(fit_path)
    if (fit.get('schema_version') != FIT_SCHEMA or fit.get('status') != 'complete'
            or fit.get('dataset') != dataset or fit.get('input') != step1):
        raise ValueError('Step 2.1 is incomplete or its Step 1 input has changed')
    if fit.get('output_sha256') != hashes(out, FIT_FILES):
        raise ValueError('Step 2.1 artifact checksum mismatch')
    n, k = len(ids), fit['selected_k']
    if type(k) is not int or not 1 <= k <= n or fit.get('posterior_shape') != [n, k]:
        raise ValueError('Invalid selected component count or posterior shape')
    cfg = read_json(out / 'gmm_fit_config.json')
    bic = read_json(out / 'bic_results.json')
    if cfg != fit.get('config') or bic.get('minimum_bic_k') != k or not bic.get('selection_valid'):
        raise ValueError('GMM configuration or BIC selection is inconsistent')
    p = np.load(out / 'posterior_probabilities.npy', mmap_mode='r', allow_pickle=False)
    validate_posterior(p, n, k)
    return ids, p, fit, sha256_file(fit_path)


def count_edges(p, tau, batch=256):
    return sum(int(np.count_nonzero(p[start:start+batch] > tau))
               for start in range(0, p.shape[0], batch))


def calibrate_threshold(p, target_mean):
    """Choose one nonnegative tau using strict p_ij > tau.

    Among thresholds preserving coverage of every passage and every component
    (if feasible), minimize absolute deviation from the rounded target edge
    count. Otherwise choose the closest count without coverage constraints and
    report the coverage failure. Ties prefer the higher threshold (fewer edges
    when the count is equally close). No forced top-k or argmax memberships.

    The count changes only at observed probability values. Partition finds the
    boundary order statistic without sorting the full dense posterior matrix.
    Exact ties are kept together rather than arbitrarily split.
    """
    n, k = p.shape
    target = int(math.floor(n * target_mean + 0.5))
    row_max = np.empty(n, dtype=np.float64)
    col_max = np.zeros(k, dtype=np.float64)
    for start in range(0, n, 256):
        block = p[start:start+256]
        row_max[start:start+len(block)] = block.max(axis=1)
        np.maximum(col_max, block.max(axis=0), out=col_max)
    min_max = float(min(row_max.min(), col_max.min()))
    coverage_feasible = min_max > 0
    # Strict > requires the next representable value below the smallest max.
    cap = min(1.0, float(np.nextafter(min_max, -np.inf))) if coverage_feasible else 1.0
    cap = max(0.0, cap)
    flat = np.array(p, dtype=np.float64, order='C', copy=True).reshape(-1)
    total = flat.size
    # For target==0 or target>=total, endpoints suffice. Otherwise the
    # target-th largest probability and its predecessor bracket the target.
    if 0 < target <= total:
        idx = total - target
        flat.partition(idx)
        boundary = float(flat[idx])
        trial = [boundary, float(np.nextafter(boundary, -np.inf)), 0.0, cap]
    else:
        trial = [0.0, cap]
    del flat
    candidates = sorted({max(0.0, min(cap, t)) for t in trial})
    evaluated = [{'threshold': t, 'edge_count': count_edges(p, t)} for t in candidates]
    best = min(evaluated, key=lambda r: (abs(r['edge_count']-target), -r['threshold']))
    return best['threshold'], {
        'method': 'table8_corpus_posterior_calibration',
        'target_mean_assignments': target_mean, 'target_edge_count': target,
        'coverage_feasible_at_nonnegative_threshold': coverage_feasible,
        'coverage_threshold_upper_bound': cap if coverage_feasible else None,
        'selected_edge_count': best['edge_count'], 'evaluated_thresholds': evaluated,
        'tie_break': 'larger_threshold',
        'note': 'Table 8 target is rounded; calibration is an implementation choice, not a reported paper algorithm.'}


def build_memberships(ids, p, tau):
    n, k = p.shape
    node_ids = [f'node_{j:06d}' for j in range(k)]
    nodes = [{'node_id': nid, 'component_index': j, 'passage_ids': [],
              'passage_indices': [], 'posterior_probabilities': []}
             for j, nid in enumerate(node_ids)]
    passages = []
    for i, pid in enumerate(ids):
        js = np.flatnonzero(p[i] > tau)
        probabilities = [float(p[i, j]) for j in js]
        passages.append({'passage_id': pid, 'passage_index': i,
                         'node_ids': [node_ids[j] for j in js],
                         'component_indices': js.tolist(),
                         'posterior_probabilities': probabilities})
        for j, prob in zip(js, probabilities):
            node = nodes[j]
            node['passage_ids'].append(pid)
            node['passage_indices'].append(i)
            node['posterior_probabilities'].append(prob)
    return nodes, passages


def validate_memberships(ids, p, tau, nodes, passages):
    """Verify both maps encode exactly the threshold rule, including ties."""
    n, k = p.shape
    if len(nodes) != k or len(passages) != n:
        raise ValueError('Incorrect number of node or passage records')
    cursor = [0] * k
    for i, row in enumerate(passages):
        expected = np.flatnonzero(p[i] > tau).tolist()
        if (row['passage_id'] != ids[i] or row['passage_index'] != i
                or row['component_indices'] != expected
                or row['node_ids'] != [nodes[j]['node_id'] for j in expected]
                or len(row['posterior_probabilities']) != len(expected)):
            raise ValueError('Passage membership mismatch')
        for j, prob in zip(expected, row['posterior_probabilities']):
            node = nodes[j]
            offset = cursor[j]
            if (node['component_index'] != j or node['passage_indices'][offset] != i
                    or node['passage_ids'][offset] != ids[i]
                    or node['posterior_probabilities'][offset] != prob
                    or prob != float(p[i, j]) or not prob > tau):
                raise ValueError('Inconsistent reverse node membership')
            cursor[j] += 1
    for j, node in enumerate(nodes):
        if (node['component_index'] != j or node['node_id'] != f'node_{j:06d}'
                or not cursor[j] == len(node['passage_ids']) == len(node['passage_indices']) == len(node['posterior_probabilities'])):
            raise ValueError('Node membership mismatch')
    return cursor


def make_stats(dataset, ids, nodes, passages, tau, calibration):
    n, k = len(ids), len(nodes)
    sizes = np.array([len(r['passage_ids']) for r in nodes], dtype=np.int64)
    assignments = np.array([len(r['node_ids']) for r in passages], dtype=np.int64)
    edges = int(sizes.sum())
    if edges != int(assignments.sum()):
        raise ValueError('Forward and reverse edge counts differ')
    empty = [r['node_id'] for r in nodes if not r['passage_ids']]
    uncovered = [r['passage_id'] for r in passages if not r['node_ids']]
    # Duplicate member sets are diagnosed, not merged: GMM components are
    # retained as separate nodes, as required by the threshold rule.
    unique_nonempty = {tuple(r['passage_indices']) for r in nodes if r['passage_indices']}
    paper_n, paper_k, paper_a, paper_size = PAPER[dataset]
    return {
        'dataset': dataset, 'num_passages': n, 'num_nodes': k,
        'total_memberships': edges, 'avg_assignments_per_passage': edges/n,
        'avg_node_size': edges/k, 'median_node_size': float(np.median(sizes)),
        'min_node_size': int(sizes.min()), 'max_node_size': int(sizes.max()),
        'multi_assignment_ratio': float(np.mean(assignments > 1)),
        'singleton_nodes': int(np.count_nonzero(sizes == 1)),
        'duplicate_nonempty_member_sets': k-len(empty)-len(unique_nonempty),
        'empty_nodes': len(empty), 'empty_node_ids': empty,
        'unassigned_passages': len(uncovered), 'unassigned_passage_ids': uncovered,
        'passage_coverage': 1-len(uncovered)/n,
        'retained_posterior_mass_mean': sum(sum(r['posterior_probabilities']) for r in passages)/n,
        'num_stored_passage_vectors': n, 'num_stored_node_vectors': 0,
        'planned_total_indexed_vectors': n+k,
        'planned_lsd_nodes': (k+4)//5, 'lsd_nodes_selected': False,
        'tau_gmm': tau, 'threshold_calibration': calibration,
        'ready_for_node_summarization': not empty and not uncovered,
        'paper_table8': {'num_passages': paper_n, 'num_nodes': paper_k,
                         'avg_assignments_per_passage': paper_a, 'avg_node_size': paper_size,
                         'total_indexed_vectors': paper_n+paper_k,
                         'lsd_selected_nodes': (paper_k+4)//5},
        'difference_from_paper': {'num_passages': n-paper_n, 'num_nodes': k-paper_k,
                                  'avg_assignments_per_passage': edges/n-paper_a,
                                  'avg_node_size': edges/k-paper_size},
        'benchmark_queries_read': False,
    }


def build_dataset(dataset, args):
    out = args.artifacts_dir / dataset / 'gmm'
    if not out.is_dir():
        raise ValueError(f'{dataset}: Step 2.1 output directory is missing')
    with FileLock(str(out / '.gmm.lock'), timeout=0):
        ids, p, fit, fit_hash = load_fit(dataset, args, out)
        target = args.target_mean if args.target_mean is not None else PAPER[dataset][2]
        identity = {'schema_version': SCHEMA, 'dataset': dataset,
                    'fit_manifest_sha256': fit_hash,
                    'step1_input': fit['input'], 'num_passages': len(ids),
                    'num_nodes': p.shape[1], 'threshold_rule': 'posterior_strictly_greater_than_tau',
                    'threshold_override': args.tau, 'target_mean_assignments': target,
                    'calibration_version': '1.0'}
        manifest_path = out / MANIFEST
        if args.overwrite:
            manifest_path.unlink(missing_ok=True)
            for name in OUTPUTS:
                (out / name).unlink(missing_ok=True)
        if manifest_path.exists():
            state = read_json(manifest_path)
            if any(state.get(key) != val for key, val in identity.items()):
                raise ValueError('Existing semantic nodes differ in input/config; explicit --overwrite required')
            if state.get('status') == 'complete':
                if hashes(out, OUTPUTS) != state.get('output_sha256'):
                    raise ValueError('Semantic-node artifact checksum mismatch')
                if not state.get('ready_for_node_summarization'):
                    LOG.warning('%s: reused nodes have coverage failures; inspect clustering_stats.json', dataset)
                else:
                    LOG.info('%s: verified semantic nodes reused', dataset)
                return
            if state.get('status') != 'in_progress':
                raise ValueError('Invalid semantic-node checkpoint')
        else:
            if any((out / name).exists() for name in OUTPUTS):
                raise ValueError('Orphaned semantic-node outputs; explicit --overwrite required')
            atomic_json(manifest_path, {**identity, 'status': 'in_progress'})
        if args.tau is None:
            tau, calibration = calibrate_threshold(p, target)
        else:
            tau = args.tau
            calibration = {'method': 'explicit_threshold', 'target_mean_assignments': target,
                           'target_edge_count': int(math.floor(len(ids)*target+0.5)),
                           'selected_edge_count': count_edges(p, tau)}
        nodes, passages = build_memberships(ids, p, tau)
        validate_memberships(ids, p, tau, nodes, passages)
        stats = make_stats(dataset, ids, nodes, passages, tau, calibration)
        if stats['total_memberships'] != calibration['selected_edge_count']:
            raise ValueError('Calibration edge count differs from constructed membership count')
        config = {'gmm_fit': fit['config'], 'selected_k': fit['selected_k'],
                  'tau_gmm': tau, 'membership_rule': 'posterior > tau_gmm',
                  'threshold_calibration': calibration, 'forced_assignments': False,
                  'dimensionality_reduction': False, 'passage_vectors_duplicated': False}
        atomic_jsonl(out / 'node_memberships.jsonl', nodes)
        atomic_jsonl(out / 'passage_memberships.jsonl', passages)
        atomic_json(out / 'clustering_stats.json', stats)
        atomic_json(out / 'gmm_config.json', config)
        # Ensure neither upstream fit nor Step 1 changed before publication.
        _, _, step1_after = load_step1(dataset, args.artifacts_dir, args.allow_count_mismatch)
        if (sha256_file(out / FIT_MANIFEST) != fit_hash or step1_after != fit['input']
                or hashes(out, FIT_FILES) != fit['output_sha256']):
            raise ValueError('Upstream artifacts changed during node construction')
        atomic_json(manifest_path, {**identity, 'status': 'complete', 'tau_gmm': tau,
                    'ready_for_node_summarization': stats['ready_for_node_summarization'],
                    'validation': {'threshold_rule_exact': True, 'bidirectional_mapping_consistent': True,
                                   'all_passages_assigned': not stats['unassigned_passages'],
                                   'all_nodes_nonempty': not stats['empty_nodes'],
                                   'benchmark_queries_read': False},
                    'output_sha256': hashes(out, OUTPUTS)})
        LOG.info('%s: K=%d tau=%.17g memberships=%d mean=%.4f node_size=%.4f',
                 dataset, stats['num_nodes'], tau, stats['total_memberships'],
                 stats['avg_assignments_per_passage'], stats['avg_node_size'])
        if not stats['ready_for_node_summarization']:
            LOG.warning('%s: %d empty nodes, %d uncovered passages; no forced assignments made. '
                        'Inspect stats before Step 3.', dataset, stats['empty_nodes'], stats['unassigned_passages'])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=[*PAPER, 'all'], default='all')
    p.add_argument('--artifacts-dir', type=Path, default=PROJECT_ROOT / 'artifacts')
    p.add_argument('--tau', type=float, help='Explicit dataset-level threshold instead of Table 8 calibration')
    p.add_argument('--target-mean', type=float, help='Override the rounded Table 8 mean assignment target')
    p.add_argument('--allow-count-mismatch', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    if a.tau is not None and not (math.isfinite(a.tau) and 0 <= a.tau <= 1):
        p.error('--tau must be finite and within [0, 1]')
    if a.target_mean is not None and not (math.isfinite(a.target_mean) and a.target_mean > 0):
        p.error('--target-mean must be finite and positive')
    if a.tau is not None and a.target_mean is not None:
        p.error('choose either --tau or --target-mean, not both')
    return a


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = parse_args()
    try:
        for dataset in (PAPER if args.dataset == 'all' else [args.dataset]):
            build_dataset(dataset, args)
    except KeyboardInterrupt:
        LOG.warning('Interrupted; GMM fit and committed artifacts retained')
        return 130
    except Timeout:
        LOG.error('Another process holds the GMM dataset lock')
        return 1
    except Exception:
        LOG.exception('Semantic-node construction failed')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
