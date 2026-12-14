#!/usr/bin/env python3
"""SAGE Step 4.1: encode semantic-node summaries with frozen NV-Embed-v2.

Paper: Section 4.1, Appendix D.2/D.3, B.4, C.1, G.1, Algorithm 1 line 3.
Requires the previously released encode_passages.py and
 generate_node_summaries.py in the same scripts directory. Reuses their
native encoder and upstream validators. No benchmark queries, GMM refitting,
summary generation, centroid substitution, dimensionality reduction or LSD.

The model/remote-code revision, maximum input length and inference dtype are
inherited from Step 1. Node summaries use the same empty content instruction,
native pooling and FP32 L2 normalization. Batch size defaults to 8. These
encoding/storage details are implementation choices, not all paper-specified.
As in Step 1, native encoding may truncate inputs beyond max_length.
Dependencies: Python 3.10+, numpy, filelock, httpx; GPU encoding additionally
requires torch, transformers and the NV-Embed-v2 remote-code dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import sys
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from filelock import FileLock, Timeout

import encode_passages as ep
import generate_node_summaries as ns

LOG = logging.getLogger(__name__)
PROJECT_ROOT = ep.PROJECT_ROOT
DATASETS = ep.DATASETS
DIM = ep.DIM
SCHEMA = 'sage-node-encoding-1.0'
VECTOR = 'node_embeddings.npy'
PARTIAL = 'node_embeddings.partial.npy'
IDS = 'node_ids.json'
CONFIG = 'node_encoding_config.json'
MANIFEST = 'node_encoding_manifest.json'
OUTPUTS = (VECTOR, IDS, CONFIG)
INDEX_MANIFEST = 'index_manifest.json'
INDEX_STATS = 'index_stats.json'


@dataclass
class Upstream:
    dataset: str
    nodes: list[dict]
    summaries: list[str]
    passage_ids: list[str]
    passage_config: dict
    stats: dict
    files: dict[str, Path]
    identity: dict

    @property
    def node_ids(self):
        return [row['node_id'] for row in self.nodes]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hashes(folder, names):
    return {name: ep.sha256_file(folder / name) for name in names}


def validate_passage_config(config):
    expected = {'model_id': ep.MODEL_ID, 'encoding_interface': 'model.encode',
                'pooling': 'native_model', 'passage_instruction': '',
                'input_field': 'text', 'embedding_dimension': DIM,
                'normalization': 'l2_fp32', 'normalization_atol': ep.NORM_ATOL,
                'model_frozen': True, 'dimensionality_reduction': False,
                'storage_dtype': 'float32_little_endian', 'device_type': 'cuda'}
    require(all(config.get(k) == v for k, v in expected.items()),
            'Step 1 does not use the expected frozen NV-Embed-v2 content encoder')
    revision = config.get('model_revision')
    require(isinstance(revision, str) and re.fullmatch(r'[0-9a-f]{40}', revision)
            and config.get('remote_code_revision') == revision,
            'Step 1 model/remote-code revision is invalid')
    require(config.get('inference_dtype') in ('bfloat16', 'float16', 'float32'),
            'Unsupported Step 1 inference dtype')
    length = config.get('max_length')
    require(type(length) is int and 1 <= length <= 32768, 'Invalid Step 1 maximum length')


@contextmanager
def locked_dataset(dataset, args):
    """Lock consumed artifacts and the shared Step 4 output directory.

    Both Step 4 scripts acquire locks in the same order. No upstream files
    are rewritten; only advisory lock files are opened in upstream folders.
    """
    base = args.artifacts_dir / dataset
    for name in ('passage_embeddings', 'gmm', 'node_summaries'):
        require((base / name).is_dir(), f'{dataset}: missing upstream directory {name}')
    out = base / 'semantic_index'
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for folder, name in ((base/'passage_embeddings', '.encoding.lock'),
                             (base/'gmm', '.gmm.lock'),
                             (base/'node_summaries', '.summary.lock'),
                             (out, '.semantic_index.lock')):
            stack.enter_context(FileLock(str(folder/name), timeout=0))
        yield out


def load_upstream(dataset, args):
    """Check the exact Step 0--3 schemas, checksums and bidirectional maps.

    The Step 3 validator verifies corpus order, GMM membership indices,
    strict threshold, coverage and both directions. The Step 1 vector bytes
    are checked here as well. No GMM model/posterior or LLM is loaded.
    """
    base = args.artifacts_dir / dataset
    enc, gmm, summ = (base/'passage_embeddings', base/'gmm', base/'node_summaries')
    nodes, texts, summary_input = ns.load_inputs(dataset, args)
    ids = ep.read_json(enc/'passage_ids.json')
    pc = ep.read_json(enc/'encoding_config.json')
    em = ep.read_json(enc/'encoding_manifest.json')
    n, k = len(ids), len(nodes)
    validate_passage_config(pc)
    require(em.get('schema_version') == ep.SCHEMA_VERSION
            and em.get('encoding_config') == pc
            and em.get('embedding_shape') == [n, DIM]
            and em.get('completed_rows') == n
            and em.get('num_passages') == n,
            'Step 1 manifest/configuration mismatch')
    passage_hashes = file_hashes(enc, (ep.VECTOR_FILE, ep.IDS_FILE, ep.CONFIG_FILE))
    require(em.get('output_sha256') == passage_hashes, 'Step 1 output checksum mismatch')
    digest, _ = ep.check_prefix(enc/ep.VECTOR_FILE, n, n)
    require(digest.hexdigest() == em.get('committed_vector_sha256'),
            'Step 1 committed vector checksum mismatch')
    sm = ep.read_json(summ/ns.MANIFEST)
    require(sm.get('schema_version') == ns.SCHEMA and sm.get('dataset') == dataset
            and sm.get('status') == 'complete' and sm.get('input') == summary_input
            and sm.get('num_nodes') == k and sm.get('completed_nodes') == k
            and sm.get('pending_nodes') == 0,
            'Step 3 is incomplete or its upstream identity changed')
    summary_hashes = file_hashes(summ, ns.OUTPUTS)
    require(sm.get('output_sha256') == summary_hashes, 'Step 3 output checksum mismatch')
    gen = sm.get('generation', {})
    require(ep.read_json(summ/ns.CONFIG).get('generation') == gen,
            'Step 3 generation configuration mismatch')
    expected_gen = {'model': ns.MODEL, 'system_prompt': ns.SYSTEM_PROMPT,
                    'user_prompt': ns.USER_PROMPT, 'passage_separator': ns.PASSAGE_SEPARATOR,
                    'input_field': 'text', 'summaries_per_node': 1,
                    'input_truncation': False, 'benchmark_queries_read': False}
    require(all(gen.get(key) == value for key, value in expected_gen.items()),
            'Step 3 model/prompt/input policy differs from the approved method')
    # Reconstruct request hashes from actual corpus texts and membership order.
    # tokenizer=None makes this a pure CPU check with no model/service access.
    requests = ns.make_requests(dataset, nodes, texts, gen, None, args)
    req_by_id = {r['node_id']: r for r in requests}
    saved_requests = list(ns.read_jsonl(summ/ns.REQUESTS))
    require(len(saved_requests) == k, 'Step 3 request count mismatch')
    for saved, expected in zip(saved_requests, requests):
        require(all(saved.get(key) == expected[key] for key in
                    ('node_id', 'passage_ids', 'num_passages', 'request_sha256')),
                'Step 3 saved request differs from reconstructed request')
    results = ns.read_checkpoint(summ/ns.SUMMARIES, req_by_id, gen)
    require(len(results) == k and not list(ns.read_jsonl(summ/ns.FAILURES)),
            'Step 3 has missing summaries or unresolved failures')
    summaries = [results[node['node_id']]['summary'] for node in nodes]
    stats = ep.read_json(gmm/'clustering_stats.json')
    # Named file references are stable across machines; the index builder
    # resolves them relative to the index directory rather than storing paths
    # tied to a particular server. Fit manifest is provenance only.
    files = {'corpus': args.data_dir/dataset/'corpus.jsonl',
             'passage_embeddings': enc/ep.VECTOR_FILE,
             'passage_ids': enc/ep.IDS_FILE,
             'passage_encoding_config': enc/ep.CONFIG_FILE,
             'passage_encoding_manifest': enc/ep.MANIFEST_FILE,
             'node_memberships': gmm/'node_memberships.jsonl',
             'passage_memberships': gmm/'passage_memberships.jsonl',
             'clustering_stats': gmm/'clustering_stats.json',
             'gmm_config': gmm/'gmm_config.json',
             'gmm_manifest': gmm/'gmm_manifest.json',
             'gmm_fit_manifest': gmm/'gmm_fit_manifest.json',
             'node_summaries': summ/ns.SUMMARIES,
             'summary_requests': summ/ns.REQUESTS,
             'summary_failures': summ/ns.FAILURES,
             'summary_config': summ/ns.CONFIG,
             'summary_stats': summ/ns.STATS,
             'summary_manifest': summ/ns.MANIFEST}
    # Use already-verified hashes instead of reading the large matrix again.
    observed = {'corpus': summary_input['corpus_sha256'],
                'passage_embeddings': passage_hashes[ep.VECTOR_FILE],
                'passage_ids': passage_hashes[ep.IDS_FILE],
                'passage_encoding_config': passage_hashes[ep.CONFIG_FILE],
                'passage_encoding_manifest': summary_input['step1_manifest_sha256'],
                'gmm_manifest': summary_input['gmm_manifest_sha256'],
                'gmm_fit_manifest': summary_input['gmm_fit_manifest_sha256'],
                'summary_manifest': ep.sha256_file(summ/ns.MANIFEST)}
    for key, name in (('node_memberships','node_memberships.jsonl'),
                      ('passage_memberships','passage_memberships.jsonl'),
                      ('clustering_stats','clustering_stats.json'), ('gmm_config','gmm_config.json')):
        observed[key] = summary_input['gmm_output_sha256'][name]
    for key, name in (('node_summaries',ns.SUMMARIES), ('summary_requests',ns.REQUESTS),
                      ('summary_failures',ns.FAILURES), ('summary_config',ns.CONFIG),
                      ('summary_stats',ns.STATS)):
        observed[key] = summary_hashes[name]
    require(set(files) == set(observed), 'Internal file reference mismatch')
    identity = {'file_sha256': observed, 'num_passages': n, 'num_nodes': k}
    return Upstream(dataset, nodes, summaries, ids, pc, stats, files, identity)


def verify_unchanged(upstream):
    for key, path in upstream.files.items():
        require(ep.sha256_file(path) == upstream.identity['file_sha256'][key],
                f'Upstream changed during Step 4: {key}')


def encoding_settings(upstream, batch_size):
    """Stable settings inherited from Step 1; runtime provenance is separate."""
    pc = upstream.passage_config
    keys = ('model_id', 'model_revision', 'remote_code_revision', 'encoding_interface',
            'pooling', 'passage_instruction', 'embedding_dimension', 'normalization',
            'normalization_atol', 'model_frozen', 'dimensionality_reduction',
            'max_length', 'inference_dtype', 'storage_dtype', 'device_type')
    return {**{key: pc[key] for key in keys}, 'input_field': 'summary',
            'batch_size': batch_size, 'source_passage_encoding_sha256':
            upstream.identity['file_sha256']['passage_encoding_config']}


def runtime_config(encoder, settings):
    # NativeEncoder describes its input as 'text'; the actual content passed
    # to it here is the unmodified summary field, not a query or passage.
    cfg = {**encoder.config, 'input_field': 'summary'}
    require(all(cfg.get(key) == value for key, value in settings.items()
                if key != 'source_passage_encoding_sha256'),
            'Native encoder configuration differs from Step 1-derived settings')
    return cfg


def validate_config(config, upstream):
    settings = config.get('settings', {})
    batch = settings.get('batch_size')
    require(type(batch) is int and batch > 0 and settings == encoding_settings(upstream, batch),
            'Node encoding settings do not match Step 1')
    actual = config.get('native_encoder_runtime', {})
    require(all(actual.get(key) == value for key, value in settings.items()
                if key != 'source_passage_encoding_sha256'), 'Node encoder runtime configuration mismatch')
    require(config.get('schema_version') == SCHEMA, 'Unsupported node encoding config schema')
    return settings


def verify_node_encoding(upstream, out):
    """CPU-only validation of completed Step 4.1 outputs for Step 4.2."""
    state = ep.read_json(out/MANIFEST)
    config = ep.read_json(out/CONFIG)
    settings = validate_config(config, upstream)
    k = len(upstream.nodes)
    require(state.get('schema_version') == SCHEMA and state.get('dataset') == upstream.dataset
            and state.get('status') == 'complete' and state.get('input') == upstream.identity
            and state.get('settings') == settings and state.get('encoding_config') == config
            and state.get('embedding_shape') == [k, DIM] and state.get('completed_rows') == k,
            'Node encoding is incomplete or stale')
    require(ep.read_json(out/IDS) == upstream.node_ids, 'Node ID order mismatch')
    require(not (out/PARTIAL).exists(), 'Unexpected partial node matrix alongside completed output')
    observed = file_hashes(out, OUTPUTS)
    require(state.get('output_sha256') == observed, 'Node encoding output checksum mismatch')
    digest, max_error = ep.check_prefix(out/VECTOR, k, k)
    require(digest.hexdigest() == state.get('committed_vector_sha256'),
            'Node embedding committed vector checksum mismatch')
    return state, config, observed, max_error


def create_encoder(args, settings):
    native_args = argparse.Namespace(device=args.device, dtype=settings['inference_dtype'],
        revision=settings['model_revision'], batch_size=settings['batch_size'],
        max_length=settings['max_length'], model_cache_dir=args.model_cache_dir,
        local_files_only=args.local_files_only)
    return ep.NativeEncoder(native_args)


def encode_dataset(dataset, args, encoder_factory=create_encoder):
    with locked_dataset(dataset, args) as out:
        upstream = load_upstream(dataset, args)
        settings = encoding_settings(upstream, args.batch_size)
        k = len(upstream.nodes)
        identity = {'schema_version': SCHEMA, 'dataset': dataset, 'input': upstream.identity,
                    'settings': settings, 'embedding_shape': [k, DIM]}
        manifest_path, final, partial = out/MANIFEST, out/VECTOR, out/PARTIAL
        if args.overwrite:
            # A new encoding invalidates the published index. Upstream data
            # and other datasets are never deleted.
            for name in (INDEX_MANIFEST, INDEX_STATS, MANIFEST, PARTIAL, *OUTPUTS):
                (out/name).unlink(missing_ok=True)
            ep.sync_dir(out)
        state = ep.read_json(manifest_path) if manifest_path.exists() else None
        if state is not None:
            require(all(state.get(key) == value for key, value in identity.items()),
                    'Existing node encoding differs from inputs/settings; explicit --overwrite required')
            require(state.get('status') in ('complete','in_progress'), 'Invalid node encoding status')
            if state['status'] == 'complete':
                verify_node_encoding(upstream, out)
                LOG.info('%s: verified and reused %d node vectors', dataset, k)
                return
        else:
            require(not any((out/name).exists() for name in (PARTIAL, *OUTPUTS)),
                    'Orphaned node encoding outputs; explicit --overwrite required')
        require(not args.verify_only, 'No complete node encoding to verify')
        # Publish runtime provenance before committing any vectors. Completed
        # reuse and Step 4.2 do not need CUDA or a model download.
        encoder = None
        if state is None:
            encoder = encoder_factory(args, settings)
            config = {'schema_version': SCHEMA, 'settings': settings,
                      'native_encoder_runtime': runtime_config(encoder, settings),
                      'note': 'Content encoding and node L2 normalization are reproduction choices.'}
            state = {**identity, 'encoding_config': config, 'status': 'in_progress',
                     'completed_rows': 0, 'committed_vector_sha256': hashlib.sha256().hexdigest()}
            atomic = ep.atomic_json
            atomic(manifest_path, state)
        else:
            config = state.get('encoding_config', {})
            validate_config(config, upstream)
        completed = state.get('completed_rows')
        require(type(completed) is int and 0 <= completed <= k, 'Invalid committed row count')
        if completed == 0:
            require(not final.exists(), 'Unexpected final node matrix at zero-row checkpoint')
            ep.atomic_json(out/IDS, upstream.node_ids)
            ep.atomic_json(out/CONFIG, config)
            ep.initialize_vectors(partial, k)
        else:
            require(ep.read_json(out/IDS) == upstream.node_ids and ep.read_json(out/CONFIG) == config,
                    'Node ID mapping or config changed')
        require(not (final.exists() and partial.exists()), 'Both final and partial node matrices exist')
        require(not final.exists() or completed == k, 'Final node matrix exists before all rows committed')
        current = final if final.exists() else partial
        require(current.exists(), 'Checkpoint node matrix is missing')
        digest, _ = ep.check_prefix(current, k, completed)
        require(digest.hexdigest() == state.get('committed_vector_sha256'),
                'Committed node vector checksum mismatch')
        if completed < k:
            if encoder is None:
                encoder = encoder_factory(args, settings)
            require(runtime_config(encoder, settings) == config['native_encoder_runtime'],
                    'Resume runtime differs from the original node encoding runtime; explicit --overwrite required')
            arr = ep.open_vectors(partial, k, 'r+')
            try:
                for start in range(completed, k, args.batch_size):
                    stop = min(k, start+args.batch_size)
                    block = ep.normalize_batch(encoder(upstream.summaries[start:stop]), stop-start)
                    arr[start:stop] = block
                    arr.flush()
                    ep.sync_file(partial)
                    digest.update(block.tobytes(order='C'))
                    state['completed_rows'] = stop
                    state['committed_vector_sha256'] = digest.hexdigest()
                    ep.atomic_json(manifest_path, state)
                    if stop == k or start//args.batch_size % 50 == 0:
                        LOG.info('%s: %d/%d node vectors committed', dataset, stop, k)
            finally:
                del arr
        current = final if final.exists() else partial
        digest, max_error = ep.check_prefix(current, k, k)
        require(digest.hexdigest() == state['committed_vector_sha256'], 'Final node vector checksum mismatch')
        verify_unchanged(upstream)
        if current == partial:
            os.replace(partial, final)
            ep.sync_dir(out)
        state.update(status='complete', output_sha256=file_hashes(out, OUTPUTS),
                     validation={'all_nodes_encoded': True, 'unique_node_ids': True,
                                 'embedding_dimension': DIM, 'finite_vectors': True,
                                 'l2_normalized': True, 'max_absolute_norm_error': max_error,
                                 'benchmark_queries_read': False, 'centroid_substitution': False})
        ep.atomic_json(manifest_path, state)
        LOG.info('%s: complete node matrix (%d, %d)', dataset, k, DIM)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=[*DATASETS,'all'], default='all')
    p.add_argument('--data-dir', type=Path, default=PROJECT_ROOT/'datasets')
    p.add_argument('--artifacts-dir', type=Path, default=PROJECT_ROOT/'artifacts')
    p.add_argument('--device', default='cuda', help='One visible CUDA device')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--model-cache-dir', type=Path)
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--allow-count-mismatch', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args(argv)
    if a.batch_size < 1 or (a.overwrite and a.verify_only):
        p.error('positive batch size required; overwrite and verify-only are mutually exclusive')
    return a


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = parse_args()
    # Reuse the same lazy native model across datasets with identical runtime
    # settings; different Step 1 model configurations must not share it.
    cached = None
    cache_key = None
    def factory(a, settings):
        nonlocal cached, cache_key
        key = tuple(settings[k] for k in ('model_revision','inference_dtype','max_length','batch_size'))
        if cached is None or key != cache_key:
            cached = None
            cached = create_encoder(a, settings)
            cache_key = key
        return cached
    try:
        for dataset in DATASETS if args.dataset == 'all' else [args.dataset]:
            encode_dataset(dataset, args, factory)
    except KeyboardInterrupt:
        LOG.warning('Interrupted; committed node batches are retained')
        return 130
    except Timeout:
        LOG.error('An upstream or Step 4 artifact directory is locked by another process')
        return 1
    except Exception:
        LOG.exception('Node encoding failed; committed batches are retained')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
