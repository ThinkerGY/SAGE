#!/usr/bin/env python3
"""SAGE Step 2.1: fit GMM candidates and select the minimum BIC.

Paper: Appendix D.1/D.3, G.1, Algorithm 1 line 2. No benchmark
queries, dimensionality reduction, encoder inference or label-based tuning.
The candidate grid, diagonal covariance, regularization, seed and EM settings
are explicit reproduction choices, not hyperparameters reported by the paper.
Dependencies: numpy, scikit-learn, joblib, threadpoolctl, filelock.
Only load joblib artifacts produced by this script in a trusted directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
import sklearn
from filelock import FileLock, Timeout
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent if ROOT.name == 'scripts' else ROOT
DIM = 4096
# Table 8: passages, semantic nodes, mean assignments, mean node size.
PAPER = {
    'nq': (9633, 2408, 3.0, 12.0),
    'popqa': (8676, 2169, 3.1, 12.4),
    'musique': (11656, 2914, 3.0, 12.0),
    '2wiki': (6119, 1529, 3.2, 12.8),
    'hotpotqa': (9811, 2452, 3.0, 12.0),
    'narrativeqa': (4111, 1027, 3.1, 12.4),
}
SCHEMA = 'sage-gmm-fit-1.0'
LOG = logging.getLogger(__name__)
FIT_FILES = ('bic_results.json', 'best_gmm.joblib', 'posterior_probabilities.npy',
             'gmm_fit_config.json')
FIT_MANIFEST = 'gmm_fit_manifest.json'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def sync_dir(path: Path):
    if os.name == 'posix':
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write(path: Path, writer):
    """Publish only complete files; interrupted temporary files are ignored."""
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        writer(tmp)
        with tmp.open('rb') as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path: Path, obj):
    def write(p):
        with p.open('w', encoding='utf-8', newline='\n') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
    atomic_write(path, write)


def atomic_jsonl(path: Path, records):
    def write(p):
        with p.open('w', encoding='utf-8', newline='\n') as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    atomic_write(path, write)


def hashes(folder: Path, names):
    return {name: sha256_file(folder / name) for name in names}


def load_step1(dataset: str, artifacts: Path, allow_count_mismatch=False):
    """Validate the exact Step 1 manifest, configuration, IDs and vectors."""
    folder = artifacts / dataset / 'passage_embeddings'
    manifest = read_json(folder / 'encoding_manifest.json')
    if manifest.get('status') != 'complete' or manifest.get('dataset') != dataset:
        raise ValueError(f'{dataset}: Step 1 is incomplete or belongs to another dataset')
    ids = read_json(folder / 'passage_ids.json')
    config = read_json(folder / 'encoding_config.json')
    if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x.strip() for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('Invalid or duplicate passage IDs')
    n = len(ids)
    if n != PAPER[dataset][0] and not allow_count_mismatch:
        raise ValueError(f'{dataset}: passage count differs from Table 8; explicit opt-in required')
    if (manifest.get('num_passages') != n or manifest.get('completed_rows') != n
            or manifest.get('embedding_shape') != [n, DIM]
            or manifest.get('encoding_config') != config):
        raise ValueError('Step 1 manifest does not match its outputs')
    names = ('passage_embeddings.npy', 'passage_ids.json', 'encoding_config.json')
    observed = hashes(folder, names)
    if manifest.get('output_sha256') != observed:
        raise ValueError('Step 1 artifact checksum mismatch')
    if config.get('embedding_dimension') != DIM or config.get('model_id') != 'nvidia/NV-Embed-v2' or config.get('normalization') != 'l2_fp32':
        raise ValueError('Unexpected Step 1 encoder, dimension or normalization')
    x = np.load(folder / names[0], mmap_mode='r', allow_pickle=False)
    if x.shape != (n, DIM) or x.dtype != np.dtype('<f4'):
        raise ValueError('Invalid Step 1 matrix shape/dtype')
    for start in range(0, n, 256):
        block = x[start:start+256]
        if not np.isfinite(block).all() or np.max(np.abs(np.linalg.norm(block, axis=1)-1)) > 1e-5:
            raise ValueError('Invalid or non-normalized passage embeddings')
    identity = {'step1_output_sha256': observed,
                'step1_manifest_sha256': sha256_file(folder / 'encoding_manifest.json'),
                'corpus_sha256': manifest.get('corpus_sha256'), 'num_passages': n}
    return x, ids, identity


def candidate_counts(n, ratios):
    return sorted({max(1, int(n * r)) for r in ratios})


def config_for(args, n):
    return {'candidate_ratios': [str(r) for r in args.ratios],
            'candidate_counts': candidate_counts(n, args.ratios),
            'component_selection': 'minimum_bic', 'covariance_type': 'diag',
            'random_state': args.seed, 'init_params': 'kmeans', 'n_init': 1,
            'max_iter': args.max_iter, 'tol': args.tol, 'reg_covar': args.reg_covar,
            'fit_dtype': 'float64', 'posterior_dtype': 'float64',
            'dimensionality_reduction': False, 'cpu_threads': args.threads,
            'posterior_batch_size': args.posterior_batch_size,
            'allow_nonconverged': args.allow_nonconverged,
            'numpy_version': np.__version__, 'sklearn_version': sklearn.__version__,
            'joblib_version': joblib.__version__}


def fit_candidate(x, k, cfg, folder):
    path = folder / f'k_{k}.joblib'
    meta_path = folder / f'k_{k}.json'
    if meta_path.exists():
        meta = read_json(meta_path)
        if (meta.get('k') != k or not path.exists() or meta.get('model_sha256') != sha256_file(path)
                or not math.isfinite(meta.get('bic', float('nan')))):
            raise ValueError(f'Corrupt candidate checkpoint: {k}')
        LOG.info('Reusing verified GMM candidate K=%d', k)
        return meta
    LOG.info('Fitting diagonal GMM K=%d', k)
    model = GaussianMixture(n_components=k, covariance_type='diag',
                            random_state=cfg['random_state'], init_params='kmeans', n_init=1,
                            max_iter=cfg['max_iter'], tol=cfg['tol'], reg_covar=cfg['reg_covar'])
    model.fit(x)
    # sklearn BIC = -2 * total log likelihood + free parameter count * log(n).
    bic = float(model.bic(x))
    if not math.isfinite(bic):
        raise ValueError(f'Nonfinite BIC for K={k}')
    atomic_write(path, lambda p: joblib.dump(model, p, compress=0))
    meta = {'k': k, 'bic': bic, 'converged': bool(model.converged_),
            'n_iter': int(model.n_iter_), 'lower_bound': float(model.lower_bound_),
            'model_sha256': sha256_file(path)}
    atomic_json(meta_path, meta)
    LOG.info('K=%d BIC=%.6g converged=%s', k, bic, model.converged_)
    return meta


def validate_posterior(p, n, k, batch=256):
    if p.shape != (n, k) or p.dtype != np.float64:
        raise ValueError('Invalid posterior matrix shape/dtype')
    for start in range(0, n, batch):
        block = p[start:start+batch]
        if (not np.isfinite(block).all() or np.any(block < 0) or np.any(block > 1 + 1e-12)
                or not np.allclose(block.sum(axis=1), 1.0, rtol=0, atol=1e-8)):
            raise ValueError('Invalid GMM posterior probabilities')


def fit_dataset(dataset, args):
    x, ids, input_identity = load_step1(dataset, args.artifacts_dir, args.allow_count_mismatch)
    n = len(ids)
    cfg = config_for(args, n)
    out = args.artifacts_dir / dataset / 'gmm'
    out.mkdir(parents=True, exist_ok=True)
    candidates = out / 'candidates'
    manifest_path = out / FIT_MANIFEST
    identity = {'schema_version': SCHEMA, 'dataset': dataset, 'input': input_identity, 'config': cfg}
    with FileLock(str(out / '.gmm.lock'), timeout=0):
        if args.overwrite:
            # Invalidate downstream publication, but preserve its files until
            # Step 2.2 is explicitly rebuilt. Never touch Step 1 artifacts.
            (out / 'gmm_manifest.json').unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
            for name in FIT_FILES:
                (out / name).unlink(missing_ok=True)
            if candidates.exists():
                shutil.rmtree(candidates)
        if manifest_path.exists():
            state = read_json(manifest_path)
            if any(state.get(key) != val for key, val in identity.items()):
                raise ValueError('Existing GMM input/config differs; explicit --overwrite required')
            if state.get('status') == 'complete':
                if hashes(out, FIT_FILES) != state.get('output_sha256'):
                    raise ValueError('Completed GMM artifact checksum mismatch')
                LOG.info('%s: verified completed fit reused', dataset)
                return
            if state.get('status') != 'in_progress':
                raise ValueError('Invalid GMM fit checkpoint status')
        else:
            if candidates.exists() or any((out / name).exists() for name in FIT_FILES):
                raise ValueError('Orphaned GMM artifacts; explicit --overwrite required')
            atomic_json(manifest_path, {**identity, 'status': 'in_progress'})
        candidates.mkdir(exist_ok=True)
        atomic_json(out / 'gmm_fit_config.json', cfg)
        # Use a single FP64 copy of the original 4096-d normalized vectors.
        # No PCA, UMAP, scaling or modification of the source file.
        x64 = np.asarray(x, dtype=np.float64, order='C')
        with threadpool_limits(limits=cfg['cpu_threads']):
            results = [fit_candidate(x64, k, cfg, candidates) for k in cfg['candidate_counts']]
            best = min(results, key=lambda r: (r['bic'], r['k']))
            all_converged = all(r['converged'] for r in results)
            report = {'dataset': dataset, 'candidates': results, 'minimum_bic_k': best['k'],
                      'paper_k': PAPER[dataset][1], 'all_candidates_converged': all_converged,
                      'selection_valid': all_converged or args.allow_nonconverged,
                      'tie_break': 'smaller_k'}
            atomic_json(out / 'bic_results.json', report)
            if not all_converged and not args.allow_nonconverged:
                raise ValueError('At least one candidate did not converge; BIC results saved. '
                                 'Increase max_iter with a fresh fit, or explicitly allow nonconverged candidates.')
            k = best['k']
            if k != PAPER[dataset][1]:
                LOG.warning('%s: BIC selected K=%d, paper K=%d; retaining actual result', dataset, k, PAPER[dataset][1])
            source = candidates / f'k_{k}.joblib'
            atomic_write(out / 'best_gmm.joblib', lambda p: shutil.copyfile(source, p))
            model = joblib.load(source)
            if model.n_components != k or model.means_.shape != (k, DIM):
                raise ValueError('Selected model shape mismatch')
            def write_post(path):
                p = np.lib.format.open_memmap(path, mode='w+', dtype=np.float64, shape=(n, k))
                try:
                    for start in range(0, n, cfg['posterior_batch_size']):
                        stop = min(n, start + cfg['posterior_batch_size'])
                        p[start:stop] = model.predict_proba(x64[start:stop])
                    p.flush()
                    validate_posterior(p, n, k)
                finally:
                    del p
            atomic_write(out / 'posterior_probabilities.npy', write_post)
        # Ensure the upstream artifact did not change during the expensive fit.
        _, _, after = load_step1(dataset, args.artifacts_dir, args.allow_count_mismatch)
        if after != input_identity:
            raise ValueError('Step 1 input changed during GMM fitting')
        atomic_json(manifest_path, {**identity, 'status': 'complete', 'selected_k': k,
                    'paper_k_matches': k == PAPER[dataset][1], 'all_candidates_converged': all_converged,
                    'posterior_shape': [n, k], 'benchmark_queries_read': False,
                    'output_sha256': hashes(out, FIT_FILES)})
        LOG.info('%s: fit complete; K=%d, posterior shape=(%d,%d)', dataset, k, n, k)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=[*PAPER, 'all'], default='all')
    p.add_argument('--artifacts-dir', type=Path, default=PROJECT_ROOT / 'artifacts')
    p.add_argument('--ratios', nargs='+', type=Fraction, default=[Fraction(1,8), Fraction(1,4), Fraction(1,2)])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-iter', type=int, default=100)
    p.add_argument('--tol', type=float, default=0.001)
    p.add_argument('--reg-covar', type=float, default=0.0001)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--posterior-batch-size', type=int, default=256)
    p.add_argument('--allow-nonconverged', action='store_true')
    p.add_argument('--allow-count-mismatch', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    a.ratios = sorted(set(a.ratios))
    if any(not Fraction(1,8) <= r <= Fraction(1,2) for r in a.ratios):
        p.error('candidate ratios must be within [1/8, 1/2]')
    if len(a.ratios) < 2:
        p.error('BIC selection requires at least two candidate ratios')
    if min(a.max_iter, a.threads, a.posterior_batch_size) < 1 or not all(math.isfinite(v) and v > 0 for v in (a.tol, a.reg_covar)):
        p.error('invalid EM or resource settings')
    return a


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = parse_args()
    try:
        for dataset in (PAPER if args.dataset == 'all' else [args.dataset]):
            fit_dataset(dataset, args)
    except KeyboardInterrupt:
        LOG.warning('Interrupted; completed candidate checkpoints retained')
        return 130
    except Timeout:
        LOG.error('Another process holds the GMM dataset lock')
        return 1
    except Exception:
        LOG.exception('GMM fitting failed; completed candidate checkpoints retained')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
