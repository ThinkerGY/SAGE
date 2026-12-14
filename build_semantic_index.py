#!/usr/bin/env python3
"""SAGE Step 4.2: publish the immutable two-layer semantic index.

Paper: Section 4.1, Appendix D, G.1, Algorithm 1 line 3. CPU-only; uses
encode_node_summaries.py and the preceding released scripts for validation.
The index is a manifest referencing existing matrices and membership maps.
Each passage vector is stored once, even with multiple GMM memberships.
No vector copies, new embeddings, centroid substitution, approximate search,
benchmark queries, LSD selection, ACS training or online retrieval.

Dependencies: Python 3.10+, numpy, filelock, httpx (upstream validator import).
The relative-path manifest is the common entry point for later SAGE stages.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import encode_passages as ep
import encode_node_summaries as ne
from filelock import Timeout

LOG = logging.getLogger(__name__)
SCHEMA = 'sage-semantic-index-1.0'
PAPER = {
    'nq': (9633, 2408, 3.0, 12.0), 'popqa': (8676, 2169, 3.1, 12.4),
    'musique': (11656, 2914, 3.0, 12.0), '2wiki': (6119, 1529, 3.2, 12.8),
    'hotpotqa': (9811, 2452, 3.0, 12.0), 'narrativeqa': (4111, 1027, 3.1, 12.4),
}


def relative_ref(path, folder, sha256):
    # Paths are relative to the index manifest, including custom data roots.
    # Moving the complete directory tree preserves references.
    return {'path': Path(os.path.relpath(path.resolve(), folder.resolve())).as_posix(),
            'sha256': sha256}


def make_stats(upstream):
    n, k = len(upstream.passage_ids), len(upstream.nodes)
    sizes = [len(row['passage_ids']) for row in upstream.nodes]
    edges = sum(sizes)
    ne.require(n > 0 and k > 0 and min(sizes) > 0, 'Empty index or node')
    pn, pk, pa, ps = PAPER[upstream.dataset]
    actual = {'num_passages': n, 'num_nodes': k, 'total_memberships': edges,
              'avg_assignments_per_passage': edges/n, 'avg_node_size': edges/k,
              'total_indexed_vectors': n+k, 'planned_lsd_nodes': (k+4)//5}
    paper = {'num_passages': pn, 'num_nodes': pk, 'avg_assignments_per_passage': pa,
             'avg_node_size': ps, 'total_indexed_vectors': pn+pk, 'planned_lsd_nodes': (pk+4)//5}
    ne.require(edges == upstream.stats['total_memberships'], 'Index membership count mismatch')
    return {'dataset': upstream.dataset, 'index_depth': 2, **actual,
            'num_stored_passage_vectors': n, 'num_stored_node_vectors': k,
            'embedding_dimension': ep.DIM, 'storage_dtype': 'float32_little_endian',
            'passage_vector_bytes': n*ep.DIM*4, 'node_vector_bytes': k*ep.DIM*4,
            'total_vector_bytes': (n+k)*ep.DIM*4, 'empty_nodes': 0, 'unassigned_passages': 0,
            'min_node_size': min(sizes), 'max_node_size': max(sizes),
            'lsd_nodes_selected': False, 'acs_calibrated': False,
            'paper_table8': paper, 'difference_from_paper': {key: actual[key]-v for key,v in paper.items()},
            'paper_node_count_matches': k == pk, 'benchmark_queries_read': False}


def build_dataset(dataset, args):
    with ne.locked_dataset(dataset, args) as out:
        upstream = ne.load_upstream(dataset, args)
        state, config, node_hashes, max_error = ne.verify_node_encoding(upstream, out)
        n, k = len(upstream.passage_ids), len(upstream.nodes)
        stats = make_stats(upstream)
        refs = {key: relative_ref(path, out, upstream.identity['file_sha256'][key])
                for key, path in upstream.files.items()}
        for key, name in (('node_embeddings', ne.VECTOR), ('node_ids', ne.IDS),
                          ('node_encoding_config', ne.CONFIG)):
            refs[key] = relative_ref(out/name, out, node_hashes[name])
        refs['node_encoding_manifest'] = relative_ref(out/ne.MANIFEST, out, ep.sha256_file(out/ne.MANIFEST))
        identity = {'schema_version': SCHEMA, 'dataset': dataset, 'status': 'complete',
                    'index_depth': 2, 'num_passages': n, 'num_nodes': k,
                    'embedding_dimension': ep.DIM, 'total_indexed_vectors': n+k,
                    'total_memberships': stats['total_memberships'],
                    'encoder': {'model_id': config['settings']['model_id'],
                                'model_revision': config['settings']['model_revision'],
                                'remote_code_revision': config['settings']['remote_code_revision'],
                                'normalization': 'l2_fp32', 'storage_dtype': 'float32_little_endian',
                                'frozen': True},
                    'path_base': 'directory_containing_index_manifest', 'files': refs,
                    'layers': {'semantic_nodes': {'embeddings': 'node_embeddings', 'ids': 'node_ids',
                                                  'shape': [k, ep.DIM], 'representation': 'encoded_node_summary'},
                               'leaf_passages': {'embeddings': 'passage_embeddings', 'ids': 'passage_ids',
                                                 'shape': [n, ep.DIM], 'representation': 'original_passage_embedding'}},
                    'membership': {'forward': 'node_memberships', 'reverse': 'passage_memberships',
                                   'node_row_field': 'component_index', 'passage_row_field': 'passage_indices',
                                   'rule': 'posterior > tau_gmm', 'tau_gmm': upstream.stats['tau_gmm'],
                                   'posterior_used_as_retrieval_weight': False},
                    'validation': {'all_nodes_summarized_and_encoded': True, 'all_passages_assigned': True,
                                   'all_nodes_nonempty': True, 'bidirectional_memberships_consistent': True,
                                   'row_ids_aligned': True, 'finite_l2_normalized_vectors': True,
                                   'max_node_norm_error': max_error, 'same_encoder_revision_and_dtype': True,
                                   'passage_vectors_reused_without_copy': True,
                                   'benchmark_queries_read': False},
                    'retrieval_structure': 'exact_dense_matrices_and_membership_associations',
                    'lsd_nodes_selected': False, 'acs_calibrated': False}
        manifest_path, stats_path = out/ne.INDEX_MANIFEST, out/ne.INDEX_STATS
        if manifest_path.exists() and not args.overwrite:
            existing = ep.read_json(manifest_path)
            ne.require(all(existing.get(key) == value for key, value in identity.items()),
                       'Existing index differs from current inputs; explicit --overwrite required')
            ne.require(stats_path.exists() and ep.read_json(stats_path) == stats
                       and existing.get('index_stats') == relative_ref(stats_path, out, ep.sha256_file(stats_path)),
                       'Index statistics checksum or content mismatch')
            LOG.info('%s: verified and reused complete index (%d + %d vectors)', dataset, n, k)
            return
        ne.require(not args.verify_only, 'No complete index manifest to verify')
        # Recheck all consumed artifacts before publication. Advisory locks
        # protect against concurrent writers using the released scripts.
        ne.verify_unchanged(upstream)
        ne.require(ne.file_hashes(out, ne.OUTPUTS) == node_hashes and
                   ep.sha256_file(out/ne.MANIFEST) == refs['node_encoding_manifest']['sha256'],
                   'Node encoding changed during index construction')
        # Publish manifest last. If interrupted after writing stats, the next
        # run can safely recompute this cheap CPU step without re-encoding.
        manifest_path.unlink(missing_ok=True)
        ep.sync_dir(out)
        ep.atomic_json(stats_path, stats)
        ep.atomic_json(manifest_path, {**identity,
                       'index_stats': relative_ref(stats_path, out, ep.sha256_file(stats_path))})
        if not stats['paper_node_count_matches']:
            LOG.warning('%s: actual K=%d differs from Table 8 K=%d; no nodes changed', dataset, k, PAPER[dataset][1])
        LOG.info('%s: complete index: %d passages + %d nodes = %d vectors; %d memberships',
                 dataset, n, k, n+k, stats['total_memberships'])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=[*PAPER, 'all'], default='all')
    p.add_argument('--data-dir', type=Path, default=ne.PROJECT_ROOT/'datasets')
    p.add_argument('--artifacts-dir', type=Path, default=ne.PROJECT_ROOT/'artifacts')
    p.add_argument('--allow-count-mismatch', action='store_true')
    p.add_argument('--overwrite', action='store_true', help='Rebuild only index manifest and statistics')
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args(argv)
    if a.overwrite and a.verify_only:
        p.error('overwrite and verify-only are mutually exclusive')
    return a


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = parse_args()
    try:
        for dataset in PAPER if args.dataset == 'all' else [args.dataset]:
            build_dataset(dataset, args)
    except KeyboardInterrupt:
        LOG.warning('Interrupted; existing vector artifacts remain available')
        return 130
    except Timeout:
        LOG.error('An upstream or Step 4 artifact directory is locked by another process')
        return 1
    except Exception:
        LOG.exception('Index construction failed; no upstream vectors were rewritten')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
