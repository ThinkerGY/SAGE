#!/usr/bin/env python3
"""SAGE Step 8: Local Separability Deficit and entangled-node selection.

Paper: Section 4.2, Eq. (3)-(4), Appendix A.2, E.2, D.3 Table 8,
G.1 Table 19, Algorithm 1 lines 9-13. Defaults m=0.6, rho=0.2.
Uses the raw cosine scores already saved by Step 7; no new scoring, mining,
LLM calls, encoder inference, ACS training, or benchmark-query access.

Approved boundary conventions (not specified fully in the paper): exclude
empty negative sets from both numerator and denominator; retain their
records with null deficit. Nodes without comparisons have null LSD and
are ineligible. Budget = ceil(rho * ALL nodes). If insufficient eligible
nodes exist, publish diagnostics with a blocked manifest, no selection,
and return failure. Exact score ties use ascending component index.
All comparable pairs, including zero-deficit pairs, contribute equally.

Place beside the previously released scripts. CPU only. Upstream files
(including frozen vectors) are checked for integrity, not re-encoded.
Completed artifacts are reusable; interrupted aggregation can be rerun
without rerunning earlier stages. Manifest published last under locks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import logging
import math
from pathlib import Path
import sys

import numpy as np
from filelock import FileLock, Timeout

import encode_passages as ep
import encode_node_summaries as ne
import generate_node_summaries as ns
import build_semantic_index as si
import validate_atomic_queries as va
import encode_atomic_queries as eq
import filter_atomic_queries as fq
import mine_hard_negatives as hn

LOG = logging.getLogger(__name__)
SCHEMA = 'sage-lsd-1.0'
DEFICITS = 'query_deficits.jsonl'
SCORES = 'node_lsd_scores.jsonl'
SELECTED = 'selected_nodes.json'
CONFIG = 'lsd_config.json'
STATS = 'lsd_stats.json'
MANIFEST = 'lsd_manifest.json'
OUTPUTS = (DEFICITS, SCORES, SELECTED, CONFIG, STATS)
PAIR_KEYS = ('node_id', 'query_id', 'query_index', 'source_passage_id',
             'source_passage_index', 'source_rank', 'source_score')


def settings(args):
    return {
        'target_margin': args.margin, 'selected_ratio': args.selected_ratio,
        'base_score': 'raw_cosine_of_l2_normalized_pooled_vectors',
        'query_deficit': 'max(0, target_margin - (source_score - hardest_valid_negative_score))',
        'node_aggregation': 'arithmetic_mean_over_computable_query_node_pairs',
        'zero_deficits_included': True, 'empty_negative_policy': 'null_deficit_excluded_from_mean',
        'undefined_node_policy': 'null_lsd_ineligible_for_selection',
        'selection_budget': 'ceil(selected_ratio * total_index_nodes)',
        'insufficient_eligible_nodes': 'publish_blocked_diagnostics_no_partial_selection',
        'tie_break': 'ascending_component_index_for_equal_lsd',
        'score_arithmetic': 'float64_using_saved_raw_scores_math_fsum_for_means',
        'gmm_posterior_weighting': False, 'min_max_normalization': False,
        'benchmark_queries_read': False, 'additional_llm_calls': False,
        'new_embedding_inference': False, 'hard_negatives_recomputed': False,
        'acs_calibrated': False, 'source_disjoint_validation': False,
        'paper_defaults': {'target_margin': 0.6, 'selected_ratio': 0.2},
        'implementation_note': 'Empty-comparison and exact-tie policies are approved reproduction choices; paper does not fully specify them.',
    }


def budget(k, ratio):
    # Exact decimal arithmetic avoids ceil(0.2*K) floating-point artifacts.
    return math.ceil(Fraction(str(ratio)) * k)


def valid_score(value):
    return (type(value) in (int, float) and math.isfinite(value)
            and abs(value) <= 1 + hn.SCORE_ATOL)


def load_mining(dataset, base, identity, n, k, pair_count):
    """Validate the Step 7 manifest and exact recorded mining policy."""
    folder = base / 'hard_negatives'
    state = ep.read_json(folder / hn.MANIFEST)
    cfg = state.get('settings', {})
    keys = {'hard_negative_cap': 'hard_negative_cap',
            'near_duplicate_threshold': 'duplicate_threshold',
            'answerability_threshold': 'answerability_threshold',
            'answerability_tolerance': 'answerability_tolerance',
            'score_batch_size': 'score_batch_size', 'cpu_threads': 'cpu_threads'}
    params = {arg: cfg.get(key) for key, arg in keys.items()}
    va.require(all(type(params[x]) is int and params[x] > 0
                   for x in ('hard_negative_cap', 'score_batch_size', 'cpu_threads')),
               'Invalid Step 7 integer settings')
    va.require(all(type(params[x]) in (int, float) and math.isfinite(params[x])
                   for x in ('duplicate_threshold', 'answerability_threshold', 'answerability_tolerance'))
               and 0 < params['duplicate_threshold'] <= 1
               and -1 <= params['answerability_threshold'] <= 1
               and 0 <= params['answerability_tolerance'] <= 2, 'Invalid Step 7 thresholds')
    expected = hn.settings(argparse.Namespace(**params))
    for key in ('numpy_version', 'unicode_version'):
        va.require(isinstance(cfg.get(key), str) and bool(cfg[key]), f'Missing Step 7 {key}')
        expected[key] = cfg[key]
    observed = ne.file_hashes(folder, hn.OUTPUTS)
    va.require(state.get('schema_version') == hn.SCHEMA and state.get('dataset') == dataset
               and state.get('status') == 'complete' and state.get('input') == identity
               and state.get('num_passages') == n and state.get('num_nodes') == k
               and state.get('num_query_node_pairs') == pair_count
               and state.get('output_sha256') == observed
               and cfg == expected and ep.read_json(folder / hn.CONFIG) == cfg,
               'Step 7 incomplete, stale, or corrupt (manifest/checksum/config mismatch)')
    stats = ep.read_json(folder / hn.STATS)
    va.require(stats.get('dataset') == dataset and stats.get('num_passages') == n
               and stats.get('num_nodes') == k and stats.get('num_query_node_pairs') == pair_count
               and all(state.get(key) == stats.get(key) for key in
                       ('num_initial_negatives', 'num_final_negatives', 'num_pairs_eligible_for_acs_and_lsd')),
               'Step 7 statistics/manifest mismatch')
    return folder, cfg, stats, {'hard_negative_manifest_sha256': ep.sha256_file(folder / hn.MANIFEST),
                                'hard_negative_output_sha256': observed}


def check_pair(node, pair, row, audit, passage_ids, cap):
    """Validate the saved pair and its filtered candidate audit, without scoring."""
    nid = node['node_id']; pi = pair['source_passage_index']; members = set(node['passage_indices'])
    expected = {'node_id': nid, **{key: pair[key] for key in hn.PAIR_KEYS if key != 'source_score'}}
    va.require(row is not None and audit is not None
               and all(row.get(key) == value and audit.get(key) == value for key, value in expected.items())
               and valid_score(row.get('source_score'))
               and abs(row['source_score'] - pair['source_score']) <= hn.SCORE_ATOL
               and audit.get('source_score') == row['source_score']
               and pi in members and passage_ids[pi] == pair['source_passage_id'],
               f'Hard-negative pair/source mapping mismatch: {nid}/{pair["query_id"]}')
    initial = min(cap, len(members) - 1)
    candidates, negatives = audit.get('candidates'), row.get('negatives')
    va.require(isinstance(candidates, list) and isinstance(negatives, list)
               and audit.get('node_size') == len(members)
               and row.get('num_initial_negatives') == audit.get('num_initial_negatives') == len(candidates) == initial
               and row.get('num_negatives') == audit.get('num_negatives') == len(negatives),
               'Hard-negative candidate counts mismatch')
    seen = set(); previous = None; kept = []; reasons = Counter()
    for rank, cand in enumerate(candidates, 1):
        ni, score = cand.get('passage_index'), cand.get('score')
        reason = cand.get('filter_reason')
        va.require(type(ni) is int and ni in members and ni != pi and ni not in seen
                   and cand.get('passage_id') == passage_ids[ni] and valid_score(score)
                   and cand.get('initial_negative_rank') == rank
                   and (reason is None or reason in hn.REASONS)
                   and cand.get('kept') is (reason is None), 'Invalid candidate/audit record')
        order = (-score, ni)
        va.require(previous is None or previous <= order, 'Candidate ordering mismatch')
        previous = order; seen.add(ni)
        if reason is None:
            kept.append({key: cand[key] for key in ('passage_id', 'passage_index', 'score')})
        else:
            reasons[reason] += 1
    va.require(kept == negatives, 'Retained negatives differ from audit')
    hardest = kept[0] if kept else None
    va.require(row.get('hardest_negative_id') == (hardest['passage_id'] if hardest else None)
               and row.get('hardest_negative_score') == (hardest['score'] if hardest else None)
               and row.get('eligible_for_acs') is bool(kept)
               and row.get('lsd_computable') is bool(kept), 'Hardest negative or eligibility mismatch')
    return reasons


def query_deficit(row, margin):
    """Eq. 3. Never impute a missing maximum or round before aggregation."""
    computable = row['lsd_computable']
    local = row['source_score'] - row['hardest_negative_score'] if computable else None
    deficit = max(0.0, margin - local) if computable else None
    return {**{key: row[key] for key in PAIR_KEYS},
            'hardest_negative_id': row['hardest_negative_id'],
            'hardest_negative_score': row['hardest_negative_score'],
            'num_negatives': row['num_negatives'], 'local_margin': local,
            'target_margin': margin, 'deficit': deficit, 'lsd_computable': computable,
            'eligible_for_acs': row['eligible_for_acs']}


def mean(values):
    return math.fsum(values) / len(values) if values else None


def distribution(values):
    if not values:
        return {'count': 0, 'mean': None, 'min': None, 'max': None,
                'percentiles': {str(p): None for p in (0, 10, 25, 50, 75, 80, 90, 95, 100)}}
    ps = (0, 10, 25, 50, 75, 80, 90, 95, 100)
    return {'count': len(values), 'mean': mean(values), 'min': min(values), 'max': max(values),
            'percentiles': {str(p): float(v) for p, v in zip(ps, np.percentile(values, ps), strict=True)}}


def aggregate(index, node_queries, rows, audits, cfg, mining_cfg, mining_stats):
    """Read one row per retained pair, including empty negative sets.

    Return query records and one node record for every index node, in index
    order. No weighting by node size, GMM posterior or number of negatives.
    """
    rows, audits = iter(rows), iter(audits)
    deficits, nodes = [], []; counts = Counter(); reasons = Counter(); unique = set()
    for node, nq in zip(index.nodes, node_queries, strict=True):
        nid = node['node_id']; local = []; triplets = 0
        va.require(nq['node_id'] == nid, 'Node-query order mismatch')
        for pair in nq['queries']:
            row, audit = next(rows, None), next(audits, None)
            reasons.update(check_pair(node, pair, row, audit, index.passage_ids, mining_cfg['hard_negative_cap']))
            record = query_deficit(row, cfg['target_margin']); deficits.append(record)
            unique.add(row['query_id']); counts['initial'] += row['num_initial_negatives']
            if record['lsd_computable']:
                local.append(record['deficit']); triplets += row['num_negatives']
        num = len(nq['queries']); counts['triplets'] += triplets; counts['computable'] += len(local)
        score = mean(local)
        nodes.append({'node_id': nid, 'component_index': node['component_index'],
                      'num_passages': len(node['passage_indices']), 'num_retained_queries': num,
                      'num_computable_queries': len(local), 'num_queries_without_negatives': num-len(local),
                      'lsd_score': score, 'lsd_computable': score is not None,
                      'eligible_for_selection': score is not None, 'lsd_rank': None,
                      'selected_for_acs': False, 'num_training_triplets': triplets})
    va.require(next(rows, None) is None and next(audits, None) is None, 'Extra Step 7 pair/audit records')
    expected = {'num_query_node_pairs': len(deficits), 'num_unique_queries': len(unique),
                'num_initial_negatives': counts['initial'], 'num_final_negatives': counts['triplets'],
                'num_pairs_eligible_for_acs_and_lsd': counts['computable'],
                'num_pairs_without_valid_negatives': len(deficits)-counts['computable'],
                'num_nodes_with_valid_comparisons': sum(n['lsd_computable'] for n in nodes),
                'num_nodes_without_valid_comparisons': sum(not n['lsd_computable'] for n in nodes),
                'num_nodes_without_retained_queries': sum(n['num_retained_queries'] == 0 for n in nodes),
                'nodes_without_valid_comparisons': [n['node_id'] for n in nodes if not n['lsd_computable']],
                'removed_by_reason': {r: reasons[r] for r in hn.REASONS},
                'num_filtered_negatives': sum(reasons.values())}
    va.require(all(mining_stats.get(k) == v for k, v in expected.items())
               and counts['initial'] == counts['triplets'] + sum(reasons.values()),
               'Step 7 pair/audit totals differ from published statistics')
    return deficits, nodes


def select_nodes(dataset, nodes, cfg):
    """Eq. 4 + top-rho, with exact budget over ALL nodes (Table 8)."""
    k = len(nodes); va.require(k > 0, 'Empty semantic index')
    wanted = budget(k, cfg['selected_ratio'])
    ranked = sorted((n for n in nodes if n['lsd_computable']),
                    key=lambda n: (-n['lsd_score'], n['component_index']))
    for rank, node in enumerate(ranked, 1):
        node['lsd_rank'] = rank; node['selected_for_acs'] = False
    complete = len(ranked) >= wanted
    chosen = ranked[:wanted] if complete else []
    for node in chosen:
        node['selected_for_acs'] = True
    return {'dataset': dataset, 'status': 'complete' if complete else 'blocked',
            'selection_complete': complete, 'num_nodes': k, 'num_eligible_nodes': len(ranked),
            'num_undefined_nodes': k-len(ranked), 'selected_ratio': cfg['selected_ratio'],
            'target_margin': cfg['target_margin'], 'selection_budget': wanted,
            'num_selected_nodes': len(chosen), 'selected_node_ids': [n['node_id'] for n in chosen],
            'selected_component_indices': [n['component_index'] for n in chosen],
            'selection_cutoff': chosen[-1]['lsd_score'] if chosen else None,
            'selected_query_node_pairs': sum(n['num_computable_queries'] for n in chosen),
            'selected_training_triplets': sum(n['num_training_triplets'] for n in chosen),
            'blocked_reason': None if complete else 'insufficient_nodes_with_valid_comparisons'}


def make_stats(dataset, deficits, nodes, selection, cfg):
    valid = [q for q in deficits if q['lsd_computable']]
    margins = [q['local_margin'] for q in valid]; ds = [q['deficit'] for q in valid]
    lsd = [n['lsd_score'] for n in nodes if n['lsd_computable']]
    positive = sum(d > 0 for d in ds); outrank = sum(m < 0 for m in margins); ties = sum(m == 0 for m in margins)
    chosen = set(selection['selected_node_ids']); selected = [q for q in valid if q['node_id'] in chosen]
    paper_k = si.PAPER[dataset][1]
    return {'dataset': dataset, 'status': selection['status'], 'num_nodes': len(nodes),
            'num_query_node_pairs': len(deficits), 'num_unique_queries': len({q['query_id'] for q in deficits}),
            'num_computable_query_node_pairs': len(valid), 'num_pairs_without_valid_negatives': len(deficits)-len(valid),
            'num_positive_deficits': positive, 'num_zero_deficits': len(valid)-positive,
            'deficit_rate': va.ratio(positive, len(valid)), 'deficit_rate_denominator': len(valid),
            'deficit_rate_unit': 'computable_query_node_pairs',
            'negative_outranking_rate': va.ratio(outrank, len(valid)), 'num_negative_outranking_pairs': outrank,
            'num_tied_source_negative_pairs': ties, 'nonpositive_margin_rate': va.ratio(outrank+ties, len(valid)),
            'mean_local_margin': mean(margins), 'mean_query_deficit': mean(ds), 'mean_node_lsd': mean(lsd),
            'local_margin_distribution': distribution(margins), 'query_deficit_distribution': distribution(ds),
            'node_lsd_distribution': distribution(lsd), 'percentile_method': 'numpy_linear',
            'num_nodes_with_valid_comparisons': len(lsd), 'num_undefined_lsd_nodes': len(nodes)-len(lsd),
            'undefined_lsd_node_ids': [n['node_id'] for n in nodes if not n['lsd_computable']],
            'num_nodes_without_retained_queries': sum(n['num_retained_queries'] == 0 for n in nodes),
            'num_nodes_with_zero_lsd': sum(v == 0 for v in lsd),
            'total_training_triplets_before_selection': sum(n['num_training_triplets'] for n in nodes),
            'selection_budget': selection['selection_budget'], 'num_selected_nodes': selection['num_selected_nodes'],
            'selection_cutoff': selection['selection_cutoff'], 'selection_complete': selection['selection_complete'],
            'selected_query_node_pairs': len(selected), 'selected_unique_queries': len({q['query_id'] for q in selected}),
            'selected_zero_deficit_pairs': sum(q['deficit'] == 0 for q in selected),
            'selected_training_triplets': sum(q['num_negatives'] for q in selected),
            'paper_table8_num_nodes': paper_k, 'paper_table8_selected_nodes_at_default_ratio': budget(paper_k, 0.2),
            'paper_node_count_matches': len(nodes) == paper_k,
            'paper_table9_atomic_deficit_rate_five_dataset_average': 0.368,
            'paper_comparison_note': 'Table 9 is a five-dataset average, not a target or guaranteed identical denominator; no tuning to match it.',
            'target_margin': cfg['target_margin'], 'selected_ratio': cfg['selected_ratio'],
            'benchmark_queries_read': False, 'acs_calibrated': False}


def run_dataset(dataset, args):
    # Lock order matches Step 7; add only the Step 8 output lock at the end.
    with va.locked(dataset, args) as base, ne.locked_dataset(dataset, args) as idx:
        for name in ('query_embeddings', 'query_filtering', 'hard_negatives'):
            va.require((base / name).is_dir(), f'Missing {name} directory')
        out = base / 'lsd'; out.mkdir(parents=True, exist_ok=True)
        with FileLock(str(base / 'query_embeddings' / '.query_encoding.lock'), timeout=0), \
             FileLock(str(base / 'query_filtering' / '.filtering.lock'), timeout=0), \
             FileLock(str(base / 'hard_negatives' / '.hard_negatives.lock'), timeout=0), \
             FileLock(str(out / '.lsd.lock'), timeout=0):
            inputs = eq.load_inputs(dataset, args); texts = inputs[0]
            queries, qvec, qidentity = eq.verify_encoding(dataset, args, inputs)
            index, iidentity = fq.load_index(dataset, args, idx)
            va.require(list(texts) == index.passage_ids and qidentity['corpus_sha256'] == index.identity['file_sha256']['corpus']
                       and qidentity['passage_encoding_manifest_sha256'] == index.identity['file_sha256']['passage_encoding_manifest'],
                       'Query and index provenance mismatch')
            # qvec was opened only for upstream checksum/shape/norm validation.
            del qvec
            node_queries, fidentity, pair_count = hn.load_filtering(dataset, base, queries, index, qidentity, iidentity)
            upstream = {**qidentity, **iidentity, **fidentity}
            folder, mining_cfg, mining_stats, hidentity = load_mining(dataset, base, upstream, len(texts), len(index.nodes), pair_count)
            cfg = settings(args)
            identity = {'schema_version': SCHEMA, 'dataset': dataset, 'input': {**upstream, **hidentity},
                        'settings': cfg, 'num_passages': len(texts), 'num_nodes': len(index.nodes),
                        'num_query_node_pairs': pair_count}
            mp = out / MANIFEST
            if mp.exists() and not args.overwrite:
                state = ep.read_json(mp)
                va.require(all(state.get(key) == value for key, value in identity.items())
                           and state.get('status') in ('complete', 'blocked'),
                           'LSD inputs/settings changed; explicit overwrite required')
                va.require(state.get('output_sha256') == ne.file_hashes(out, OUTPUTS)
                           and ep.read_json(out / CONFIG) == cfg, 'LSD output checksum/config mismatch')
                va.require(state['status'] == 'complete', 'LSD selection blocked: insufficient eligible nodes; diagnostics retained')
                LOG.info('%s: verified and reused LSD selection', dataset); return
            va.require(not args.verify_only, 'No complete LSD manifest to verify')
            deficits, nodes = aggregate(index, node_queries, ns.read_jsonl(folder / hn.NEGATIVES),
                                        ns.read_jsonl(folder / hn.RECORDS), cfg, mining_cfg, mining_stats)
            va.require(len(deficits) == pair_count, 'LSD pair coverage mismatch')
            selection = select_nodes(dataset, nodes, cfg)
            stats = make_stats(dataset, deficits, nodes, selection, cfg)
            va.require(stats['selected_query_node_pairs'] == selection['selected_query_node_pairs']
                       and stats['selected_training_triplets'] == selection['selected_training_triplets'],
                       'Selected sample counts mismatch')
            # Recheck upstream hashes before publishing, never mutate inputs.
            hn.verify_unchanged(base, idx, index, qidentity, iidentity, fidentity)
            va.require(ep.sha256_file(folder / hn.MANIFEST) == hidentity['hard_negative_manifest_sha256']
                       and ne.file_hashes(folder, hn.OUTPUTS) == hidentity['hard_negative_output_sha256'],
                       'Step 7 changed during LSD computation')
            mp.unlink(missing_ok=True); ep.sync_dir(out)
            ns.atomic_jsonl(out / DEFICITS, deficits); ns.atomic_jsonl(out / SCORES, nodes)
            ep.atomic_json(out / SELECTED, selection); ep.atomic_json(out / CONFIG, cfg); ep.atomic_json(out / STATS, stats)
            ep.atomic_json(mp, {**identity, 'status': selection['status'], 'selection_complete': selection['selection_complete'],
                'selection_budget': selection['selection_budget'], 'num_selected_nodes': selection['num_selected_nodes'],
                'num_computable_query_node_pairs': stats['num_computable_query_node_pairs'],
                'selected_query_node_pairs': stats['selected_query_node_pairs'],
                'selected_training_triplets': stats['selected_training_triplets'],
                'output_sha256': ne.file_hashes(out, OUTPUTS),
                'validation': {'all_retained_query_node_pairs_processed': True, 'all_index_nodes_recorded': True,
                    'negative_audit_matches_retained_negatives': True, 'zero_deficits_included': True,
                    'undefined_deficits_preserved': True, 'selection_budget_satisfied': selection['selection_complete'],
                    'benchmark_queries_read': False, 'acs_calibrated': False}})
            va.require(selection['selection_complete'],
                       f'LSD selection blocked: {selection["num_eligible_nodes"]} eligible nodes for budget {selection["selection_budget"]}; diagnostics saved')
            LOG.info('%s: selected %d/%d nodes; %d ACS triplets', dataset,
                     selection['num_selected_nodes'], len(nodes), selection['selected_training_triplets'])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=[*ep.DATASETS, 'all'], default='all')
    p.add_argument('--data-dir', type=Path, default=ep.PROJECT_ROOT / 'datasets')
    p.add_argument('--artifacts-dir', type=Path, default=ep.PROJECT_ROOT / 'artifacts')
    p.add_argument('--margin', type=float, default=0.6)
    p.add_argument('--selected-ratio', type=float, default=0.2, help='0..1; 0 is the no-ACS ablation')
    p.add_argument('--allow-count-mismatch', action='store_true')
    p.add_argument('--overwrite', action='store_true'); p.add_argument('--verify-only', action='store_true')
    a = p.parse_args(argv)
    if not math.isfinite(a.margin) or a.margin <= 0 or not 0 <= a.selected_ratio <= 1 or (a.overwrite and a.verify_only):
        p.error('Margin must be finite and positive; ratio must be in [0,1]; flags are mutually exclusive')
    return a


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = parse_args(); ok = True
    try:
        for dataset in (ep.DATASETS if args.dataset == 'all' else [args.dataset]):
            try:
                run_dataset(dataset, args)
            except (ValueError, OSError, Timeout, ep.EncodingError) as exc:
                LOG.error('%s: %s', dataset, exc); ok = False
    except KeyboardInterrupt:
        return 130
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
