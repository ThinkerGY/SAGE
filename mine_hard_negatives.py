#!/usr/bin/env python3
"""SAGE Step 7: in-node hard negatives and false-negative filtering (CPU).

Paper: Sec. 4.2 Eq. (2), Appendix E.2, G.1 Table 19, Algorithm 1 lines 7-8.
Retrieve top M=20 non-source passages by raw cosine, THEN filter. No refill.
The paper specifies tau_ans=0.92 but not a numeric definition of 'approaches'
or a near-duplicate algorithm. Approved reproduction choices: normalized
exact text, word trigram Jaccard >=0.85, and one-sided answerability tolerance
0.05 (s_neg > tau_ans AND s_neg >= s_pos - delta_ans). These are recorded.
Same-source means equal known parent IDs, not equal titles or two null IDs.
NarrativeQA requires complete parent IDs. Empty negative sets are preserved;
no LSD is computed and no artificial scores are assigned.

Requires the previously released scripts in the same directory. No LLM,
GPU, benchmark queries, labels, or new embeddings are used. Completed outputs
are checksummed; interrupted CPU mining restarts from the beginning, without
rerunning any upstream stage. Publication uses temporary files and a manifest
written last. All scores are raw FP32 inner products of normalized vectors.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

import numpy as np
from filelock import FileLock, Timeout
from threadpoolctl import threadpool_limits

import encode_passages as ep
import encode_node_summaries as ne
import generate_node_summaries as ns
import validate_atomic_queries as va
import encode_atomic_queries as eq
import filter_atomic_queries as fq
import generate_atomic_queries as aq

LOG = logging.getLogger(__name__)
SCHEMA = 'sage-hard-negatives-1.0'
NEGATIVES = 'hard_negatives.jsonl'
RECORDS = 'negative_filter_records.jsonl'
CONFIG = 'hard_negative_config.json'
STATS = 'hard_negative_stats.json'
MANIFEST = 'hard_negative_manifest.json'
OUTPUTS = (NEGATIVES, RECORDS, CONFIG, STATS)
REASONS = ('exact_duplicate', 'near_duplicate', 'same_source', 'answerability')
PAIR_KEYS = ('query_id', 'source_passage_id', 'query_index', 'source_passage_index',
             'source_rank', 'source_score')
SCORE_ATOL = 1e-5  # Cross-batch FP32 GEMM consistency check, not a filter threshold.


def settings(args):
    return {
        'hard_negative_cap': args.hard_negative_cap,
        'scope': 'same_semantic_node', 'score': 'raw_cosine_of_l2_normalized_pooled_vectors',
        'score_dtype': 'float32', 'tie_break': 'ascending_passage_index',
        'exclude_source_passage': True, 'top_m_before_filtering': True, 'refill': False,
        'exact_duplicate': 'NFKC_casefold_whitespace_normalization',
        'near_duplicate': 'unicode_word_trigram_set_jaccard_against_source',
        'near_duplicate_threshold': args.duplicate_threshold,
        'near_duplicate_comparison': '>=', 'short_text_policy': 'exact_only_if_either_has_fewer_than_3_tokens',
        'same_source': 'equal_non_null_explicit_parent_ids',
        'narrativeqa_requires_complete_parent_ids': True,
        'missing_parent_policy': 'unknown_not_equal',
        'answerability_threshold': args.answerability_threshold,
        'answerability_tolerance': args.answerability_tolerance,
        'answerability_rule': 'negative_score > threshold AND negative_score >= source_score - tolerance',
        'filter_order': list(REASONS), 'empty_negatives': 'retain_record_no_acs_no_defined_lsd',
        'score_consistency_atol': SCORE_ATOL, 'score_batch_size': args.score_batch_size,
        'cpu_threads': args.cpu_threads, 'numpy_version': np.__version__,
        'unicode_version': unicodedata.unidata_version,
        'paper_defaults': {'hard_negative_cap': 20, 'answerability_threshold': 0.92},
        'implementation_note': 'Near-duplicate method/threshold, one-sided answerability tolerance and tie-breaking are approved reproduction choices, not fully specified in the paper.',
        'additional_llm_calls': False, 'benchmark_queries_read': False,
        'min_max_normalization': False, 'lsd_computed': False, 'acs_calibrated': False,
    }


def normalize_text(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def trigram_set(normalized):
    tokens = re.findall(r'\w+', normalized, flags=re.UNICODE)
    return frozenset(zip(tokens, tokens[1:], tokens[2:])) if len(tokens) >= 3 else frozenset()


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else None


def read_parents(dataset, corpus_path, texts, expected_sha):
    va.require(ep.sha256_file(corpus_path) == expected_sha, 'Corpus checksum mismatch')
    ids, parents = [], []
    for row in ns.read_jsonl(corpus_path):
        pid, parent = row.get('passage_id'), row.get('source_id')
        va.require(pid in texts and row.get('text') == texts[pid], 'Corpus metadata/text mismatch')
        va.require(parent is None or (isinstance(parent, str) and bool(parent.strip())),
                   f'Invalid source_id for {pid}')
        ids.append(pid); parents.append(parent)
    va.require(ids == list(texts) and ep.sha256_file(corpus_path) == expected_sha,
               'Corpus order or contents changed')
    missing = sum(p is None for p in parents)
    va.require(dataset != 'narrativeqa' or missing == 0,
               'NarrativeQA requires verified parent source_id for every passage; repair Step 0 metadata and rebuild dependent artifacts')
    if missing:
        LOG.warning('%s: %d/%d passages lack parent IDs; unknown pairs cannot be same-source filtered', dataset, missing, len(parents))
    return parents


def load_filtering(dataset, base, queries, index, qidentity, iidentity):
    """Check Step 6.3 identity, hashes and all query/node/rank mappings.

    Validate ranks structurally and against the published cutoff; do not
    re-run the local recoverability filter or use rejected pairs for mining.
    """
    folder = base / 'query_filtering'
    state = ep.read_json(folder / fq.MANIFEST)
    cfg = state.get('settings', {})
    params = {k: cfg.get(k) for k in ('local_recoverability_top_k', 'rank_batch_size', 'cpu_threads')}
    va.require(all(type(v) is int and v > 0 for v in params.values()), 'Invalid Step 6.3 settings')
    # A different NumPy version may be used for this CPU stage. The recorded
    # version belongs to the upstream computation, not the current process.
    expected = fq.settings(argparse.Namespace(local_top_k=params['local_recoverability_top_k'],
        rank_batch_size=params['rank_batch_size'], cpu_threads=params['cpu_threads']))
    expected['numpy_version'] = cfg.get('numpy_version')
    va.require(isinstance(expected['numpy_version'], str) and cfg == expected,
               'Unexpected Step 6.3 filtering policy')
    observed = ne.file_hashes(folder, fq.OUTPUTS)
    va.require(state.get('schema_version') == fq.SCHEMA and state.get('dataset') == dataset
        and state.get('status') == 'complete' and state.get('input') == {**qidentity, **iidentity}
        and state.get('output_sha256') == observed and ep.read_json(folder / fq.CONFIG) == cfg
        and state.get('num_passages') == len(index.passage_ids)
        and state.get('num_nodes') == len(index.nodes)
        and state.get('num_semantically_valid_queries') == len(queries),
        'Step 6.3 incomplete, stale or corrupt')
    pindex = {pid: i for i, pid in enumerate(index.passage_ids)}
    by_source = defaultdict(list)
    for qi, q in enumerate(queries):
        by_source[pindex[q['source_passage_id']]].append(qi)
    ranks = iter(ns.read_jsonl(folder / fq.RANKS))
    node_rows = iter(ns.read_jsonl(folder / fq.NODE_QUERIES))
    accepted_nodes = defaultdict(list)
    result = []; pair_count = 0; all_pairs = 0
    for node in index.nodes:
        nid = node['node_id']; indices = node['passage_indices']; size = len(indices)
        expected_q = sorted(qi for pi in indices for qi in by_source[pi])
        cutoff = min(size, params['local_recoverability_top_k'])
        accepted = []
        for qi in expected_q:
            row = next(ranks, None); q = queries[qi]; pi = pindex[q['source_passage_id']]
            va.require(row is not None and row.get('node_id') == nid and row.get('query_id') == q['query_id']
                and row.get('source_passage_id') == q['source_passage_id'] and row.get('query_index') == qi
                and row.get('source_passage_index') == pi and row.get('node_size') == size
                and row.get('rank_cutoff') == cutoff, 'Step 6.3 rank row mismatch')
            rank, score = row.get('source_rank'), row.get('source_score')
            va.require(type(rank) is int and 1 <= rank <= size and type(score) in (int, float)
                and math.isfinite(score) and abs(score) <= 1 + SCORE_ATOL
                and row.get('recoverable') is (rank <= cutoff), 'Invalid Step 6.3 rank/score')
            if rank <= cutoff:
                accepted.append({key: row[key] for key in PAIR_KEYS}); accepted_nodes[qi].append(nid)
            all_pairs += 1
        expected_node = {'node_id': nid, 'component_index': node['component_index'],
                         'num_candidate_queries': len(expected_q), 'num_queries': len(accepted), 'queries': accepted}
        va.require(next(node_rows, None) == expected_node, 'Step 6.3 node query mapping mismatch')
        result.append(expected_node); pair_count += len(accepted)
    va.require(next(ranks, None) is None and next(node_rows, None) is None, 'Extra Step 6.3 records')
    filtered = iter(ns.read_jsonl(folder / fq.FILTERED))
    for qi, q in enumerate(queries):
        if qi in accepted_nodes:
            expected_row = {'query_id': q['query_id'], 'question': q['question'],
                'source_passage_id': q['source_passage_id'], 'source_passage_index': pindex[q['source_passage_id']],
                'query_index': qi, 'retained_node_ids': accepted_nodes[qi], 'num_retained_nodes': len(accepted_nodes[qi])}
            va.require(next(filtered, None) == expected_row, 'Step 6.3 filtered query mapping mismatch')
    va.require(next(filtered, None) is None and state.get('num_retained_unique_queries') == len(accepted_nodes)
        and state.get('num_retained_query_node_pairs') == pair_count, 'Step 6.3 query count mismatch')
    stats = ep.read_json(folder / fq.STATS)
    va.require(stats.get('num_query_node_pairs') == all_pairs and stats.get('num_retained_query_node_pairs') == pair_count
        and stats.get('num_retained_unique_queries') == len(accepted_nodes), 'Step 6.3 statistics mismatch')
    return result, {'filtering_manifest_sha256': ep.sha256_file(folder / fq.MANIFEST),
                    'filtering_output_sha256': observed}, pair_count


def filter_candidate(pi, ni, pos_score, neg_score, normalized, grams, parents, cfg):
    """First applicable reason wins; no filtering against other negatives."""
    parent_known = parents[pi] is not None and parents[ni] is not None
    same_parent = parents[pi] == parents[ni] if parent_known else None
    overlap = None
    if normalized[pi] == normalized[ni]:
        reason = 'exact_duplicate'
    else:
        overlap = jaccard(grams[pi], grams[ni])
        if overlap is not None and overlap >= cfg['near_duplicate_threshold']:
            reason = 'near_duplicate'
        elif same_parent is True:
            reason = 'same_source'
        elif neg_score > cfg['answerability_threshold'] and neg_score >= pos_score - cfg['answerability_tolerance']:
            reason = 'answerability'
        else:
            reason = None
    return reason, overlap, same_parent


def mine_pairs(nodes, node_queries, pvec, qvec, passage_ids, texts, parents, cfg):
    """Yield (hard-negative row, full audit row) in node/query order.

    Scores are batched per node; memory does not scale as Q times corpus size.
    Only the source and candidate IDs are used for text filtering. All
    candidates are distinct passage IDs by the validated membership mapping.
    """
    normalized = [normalize_text(texts[pid]) for pid in passage_ids]
    # Cache only source/candidate comparisons' token sets, not full pair matrices.
    @lru_cache(maxsize=None)
    def get_grams(i):
        return trigram_set(normalized[i])

    class GramLookup:
        def __getitem__(self, i): return get_grams(i)
    grams = GramLookup()
    for node, row in zip(nodes, node_queries, strict=True):
        nid = node['node_id']; indices = np.asarray(node['passage_indices'], dtype=np.int64)
        va.require(row['node_id'] == nid and len(indices) > 0 and len(set(indices.tolist())) == len(indices),
                   'Invalid node mapping')
        pairs = row['queries']; local_pos = {int(pi): j for j, pi in enumerate(indices)}
        if not pairs:
            continue
        docs = np.ascontiguousarray(pvec[indices], dtype=np.float32)
        for start in range(0, len(pairs), cfg['score_batch_size']):
            batch = pairs[start:start + cfg['score_batch_size']]
            scores = np.asarray(qvec[[p['query_index'] for p in batch]] @ docs.T, dtype=np.float32)
            va.require(np.isfinite(scores).all() and np.max(np.abs(scores)) <= 1 + SCORE_ATOL,
                       'Invalid local cosine scores')
            for pair, s in zip(batch, scores, strict=True):
                pi = pair['source_passage_index']; pos = local_pos[pi]; pos_score = float(s[pos])
                va.require(passage_ids[pi] == pair['source_passage_id'] and
                    abs(pos_score - pair['source_score']) <= SCORE_ATOL, 'Source score/ID differs from Step 6.3')
                # Primary key: descending score. Secondary: ascending global row.
                order = np.lexsort((indices, -s))
                candidates = [int(j) for j in order if j != pos][:cfg['hard_negative_cap']]
                negatives, audit = [], []
                for rank, j in enumerate(candidates, 1):
                    ni = int(indices[j]); neg_score = float(s[j])
                    reason, overlap, same_parent = filter_candidate(pi, ni, pos_score, neg_score,
                                                                   normalized, grams, parents, cfg)
                    item = {'passage_id': passage_ids[ni], 'passage_index': ni, 'score': neg_score}
                    if reason is None:
                        negatives.append(item)
                    audit.append({**item, 'initial_negative_rank': rank, 'kept': reason is None,
                                  'filter_reason': reason, 'trigram_jaccard': overlap,
                                  'same_source': same_parent})
                identity = {'node_id': nid, 'query_id': pair['query_id'], 'query_index': pair['query_index'],
                            'source_passage_id': pair['source_passage_id'], 'source_passage_index': pi,
                            'source_rank': pair['source_rank'], 'source_score': pos_score}
                hardest = negatives[0] if negatives else None
                yield ({**identity, 'num_initial_negatives': len(candidates), 'num_negatives': len(negatives),
                        'negatives': negatives, 'hardest_negative_id': hardest['passage_id'] if hardest else None,
                        'hardest_negative_score': hardest['score'] if hardest else None,
                        'eligible_for_acs': bool(negatives), 'lsd_computable': bool(negatives)},
                       {**identity, 'node_size': len(indices), 'num_initial_negatives': len(candidates),
                        'num_negatives': len(negatives), 'candidates': audit})


def write_line(f, row):
    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')


def mine_to_files(dataset, out, index, node_queries, pvec, qvec, texts, parents, cfg, expected_pairs):
    """Stream both JSONL outputs to temporary files; return paths and stats."""
    counts = Counter(); reasons = Counter(); eligible_nodes = set(); eligible_queries = set()
    kept_queries = set(); seen_nodes = set(); missing = sum(p is None for p in parents)
    temp_paths = []
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=out,
                prefix='.mining-', suffix='.jsonl.tmp', delete=False) as f:
            temp_paths.append(Path(f.name))
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', dir=out,
                    prefix='.mining-', suffix='.jsonl.tmp', delete=False) as g:
                temp_paths.append(Path(g.name))
                with threadpool_limits(limits=cfg['cpu_threads']):
                    for row, audit in mine_pairs(index.nodes, node_queries, pvec, qvec, index.passage_ids, texts, parents, cfg):
                        write_line(f, row); write_line(g, audit)
                        counts['pairs'] += 1; counts['initial'] += row['num_initial_negatives']; counts['kept'] += row['num_negatives']
                        kept_queries.add(row['query_id']); seen_nodes.add(row['node_id'])
                        if row['eligible_for_acs']:
                            counts['eligible'] += 1; eligible_nodes.add(row['node_id']); eligible_queries.add(row['query_id'])
                        if not row['num_initial_negatives']: counts['no_initial'] += 1
                        for cand in audit['candidates']:
                            if cand['filter_reason'] is not None: reasons[cand['filter_reason']] += 1
                            if cand['same_source'] is None:
                                counts['unknown_parent'] += 1
                                if cand['filter_reason'] not in ('exact_duplicate', 'near_duplicate'):
                                    counts['unknown_parent_after_dedup'] += 1
                        if counts['pairs'] % 10000 == 0:
                            LOG.info('%s: mined %d/%d query-node pairs', dataset, counts['pairs'], expected_pairs)
                for stream in (f, g):
                    stream.flush(); os.fsync(stream.fileno())
        va.require(counts['pairs'] == expected_pairs and counts['initial'] == counts['kept'] + sum(reasons.values()),
                   'Mining output counts inconsistent')
        stats = {'dataset': dataset, 'num_passages': len(texts), 'num_nodes': len(index.nodes),
            'num_query_node_pairs': counts['pairs'], 'num_unique_queries': len(kept_queries),
            'num_initial_negatives': counts['initial'], 'num_filtered_negatives': sum(reasons.values()),
            'removed_by_reason': {reason: reasons[reason] for reason in REASONS},
            'num_final_negatives': counts['kept'], 'potential_acs_triplets_before_node_selection': counts['kept'],
            'mean_initial_negatives_per_pair': va.ratio(counts['initial'], counts['pairs']),
            'mean_final_negatives_per_pair': va.ratio(counts['kept'], counts['pairs']),
            'mean_final_negatives_per_eligible_pair': va.ratio(counts['kept'], counts['eligible']),
            'num_passages_missing_source_id': missing, 'parent_id_coverage': va.ratio(len(texts)-missing, len(texts)),
            'num_initial_candidates_unknown_parent_relation': counts['unknown_parent'],
            'num_candidates_unknown_parent_after_duplicate_filter': counts['unknown_parent_after_dedup'],
            'num_pairs_without_initial_negatives': counts['no_initial'],
            'num_pairs_without_valid_negatives': counts['pairs']-counts['eligible'],
            'num_pairs_eligible_for_acs_and_lsd': counts['eligible'],
            'num_unique_queries_with_valid_negatives': len(eligible_queries),
            'num_nodes_without_retained_queries': len(index.nodes)-len(seen_nodes),
            'num_nodes_without_valid_comparisons': len(index.nodes)-len(eligible_nodes),
            'num_nodes_with_valid_comparisons': len(eligible_nodes),
            'nodes_without_valid_comparisons': [n['node_id'] for n in index.nodes if n['node_id'] not in eligible_nodes],
            'filter_count_policy': 'first applicable reason; each removed candidate counted once',
            'benchmark_queries_read': False, 'lsd_computed': False, 'acs_calibrated': False}
        return temp_paths, stats
    except BaseException:
        for path in temp_paths: path.unlink(missing_ok=True)
        raise


def verify_unchanged(base, idx, index, qidentity, iidentity, fidentity):
    ne.verify_unchanged(index)
    va.require(ep.sha256_file(idx / ne.INDEX_MANIFEST) == iidentity['index_manifest_sha256']
        and ep.sha256_file(idx / ne.INDEX_STATS) == iidentity['index_stats_sha256']
        and all(ep.sha256_file(idx / ref['path']) == ref['sha256'] for ref in iidentity['index_file_references'].values()),
        'Semantic index changed during mining')
    for folder, manifest, identity_key, outputs, output_key in (
        ('atomic_queries', aq.MANIFEST, 'atomic_query_manifest_sha256', aq.OUTPUTS, None),
        ('query_validation', va.MANIFEST, 'validation_manifest_sha256', va.OUTPUTS, 'validation_output_sha256'),
        ('query_embeddings', eq.MANIFEST, 'query_encoding_manifest_sha256', eq.OUTPUTS, 'query_encoding_output_sha256'),
        ('query_filtering', fq.MANIFEST, 'filtering_manifest_sha256', fq.OUTPUTS, 'filtering_output_sha256')):
        path = base / folder; identity = fidentity if folder == 'query_filtering' else qidentity
        va.require(ep.sha256_file(path / manifest) == identity[identity_key], f'{folder} manifest changed during mining')
        expected = identity[output_key] if output_key else ep.read_json(path / manifest)['output_sha256']
        va.require(ne.file_hashes(path, outputs) == expected, f'{folder} outputs changed during mining')


def run_dataset(dataset, args):
    # Same advisory lock order as Step 6.3, then the Step 7 output lock.
    with va.locked(dataset, args) as base, ne.locked_dataset(dataset, args) as idx:
        qfolder, ffolder = base / 'query_embeddings', base / 'query_filtering'
        va.require(qfolder.is_dir() and ffolder.is_dir(), 'Missing Step 6.2 or 6.3 directory')
        out = base / 'hard_negatives'; out.mkdir(parents=True, exist_ok=True)
        with FileLock(str(qfolder / '.query_encoding.lock'), timeout=0), \
             FileLock(str(ffolder / '.filtering.lock'), timeout=0), \
             FileLock(str(out / '.hard_negatives.lock'), timeout=0):
            inputs = eq.load_inputs(dataset, args); texts = inputs[0]
            queries, qvec, qidentity = eq.verify_encoding(dataset, args, inputs)
            index, iidentity = fq.load_index(dataset, args, idx)
            va.require(list(texts) == index.passage_ids and qidentity['corpus_sha256'] == index.identity['file_sha256']['corpus']
                and qidentity['passage_encoding_manifest_sha256'] == index.identity['file_sha256']['passage_encoding_manifest'],
                'Query and semantic index provenance mismatch')
            parents = read_parents(dataset, index.files['corpus'], texts, qidentity['corpus_sha256'])
            node_queries, fidentity, pair_count = load_filtering(dataset, base, queries, index, qidentity, iidentity)
            cfg = settings(args)
            identity = {'schema_version': SCHEMA, 'dataset': dataset,
                        'input': {**qidentity, **iidentity, **fidentity}, 'settings': cfg,
                        'num_passages': len(texts), 'num_nodes': len(index.nodes), 'num_query_node_pairs': pair_count}
            mp = out / MANIFEST
            if mp.exists() and not args.overwrite:
                state = ep.read_json(mp)
                va.require(state.get('status') == 'complete' and all(state.get(k) == v for k, v in identity.items()),
                           'Hard-negative inputs/settings changed; explicit overwrite required')
                va.require(state.get('output_sha256') == ne.file_hashes(out, OUTPUTS)
                    and ep.read_json(out / CONFIG) == cfg, 'Hard-negative output checksum/config mismatch')
                LOG.info('%s: verified and reused hard negatives', dataset); return
            va.require(not args.verify_only, 'No complete hard-negative manifest to verify')
            # Clean only orphaned temporary files owned by this stage under lock.
            for path in out.glob('.mining-*.jsonl.tmp'): path.unlink(missing_ok=True)
            pvec = ep.open_vectors(index.files['passage_embeddings'], len(index.passage_ids), 'r')
            paths, stats = mine_to_files(dataset, out, index, node_queries, pvec, qvec, texts, parents, cfg, pair_count)
            try:
                verify_unchanged(base, idx, index, qidentity, iidentity, fidentity)
                # Invalidate old manifest before replacing outputs. A crash
                # before publication leaves no falsely complete manifest.
                mp.unlink(missing_ok=True); ep.sync_dir(out)
                for path, name in zip(paths, (NEGATIVES, RECORDS), strict=True):
                    os.replace(path, out / name)
                ep.sync_dir(out)
                ep.atomic_json(out / CONFIG, cfg); ep.atomic_json(out / STATS, stats)
                ep.atomic_json(mp, {**identity, 'status': 'complete',
                    'num_initial_negatives': stats['num_initial_negatives'], 'num_final_negatives': stats['num_final_negatives'],
                    'num_pairs_eligible_for_acs_and_lsd': stats['num_pairs_eligible_for_acs_and_lsd'],
                    'output_sha256': ne.file_hashes(out, OUTPUTS),
                    'validation': {'all_retained_query_node_pairs_processed': True, 'source_excluded': True,
                        'negatives_within_node': True, 'top_m_before_filtering_no_refill': True,
                        'empty_negative_sets_preserved': True, 'parent_id_coverage': stats['parent_id_coverage'],
                        'semantic_answerability_guaranteed': False, 'benchmark_queries_read': False,
                        'lsd_computed': False, 'acs_calibrated': False}})
            finally:
                for path in paths: path.unlink(missing_ok=True)
            LOG.info('%s: %d/%d initial negatives retained, %d/%d pairs eligible for comparisons', dataset,
                     stats['num_final_negatives'], stats['num_initial_negatives'],
                     stats['num_pairs_eligible_for_acs_and_lsd'], pair_count)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=[*ep.DATASETS, 'all'], default='all')
    p.add_argument('--data-dir', type=Path, default=ep.PROJECT_ROOT / 'datasets')
    p.add_argument('--artifacts-dir', type=Path, default=ep.PROJECT_ROOT / 'artifacts')
    p.add_argument('--hard-negative-cap', type=int, default=20)
    p.add_argument('--duplicate-threshold', type=float, default=0.85)
    p.add_argument('--answerability-threshold', type=float, default=0.92)
    p.add_argument('--answerability-tolerance', type=float, default=0.05)
    p.add_argument('--score-batch-size', type=int, default=256)
    p.add_argument('--cpu-threads', type=int, default=8)
    p.add_argument('--allow-count-mismatch', action='store_true')
    p.add_argument('--overwrite', action='store_true'); p.add_argument('--verify-only', action='store_true')
    a = p.parse_args(argv)
    if (min(a.hard_negative_cap, a.score_batch_size, a.cpu_threads) < 1
        or not 0 < a.duplicate_threshold <= 1 or not -1 <= a.answerability_threshold <= 1
        or not 0 <= a.answerability_tolerance <= 2 or (a.overwrite and a.verify_only)):
        p.error('Invalid mining settings or mutually exclusive flags')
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
