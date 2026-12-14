#!/usr/bin/env python3
"""SAGE Step 3: generate one Llama-3.3-70B-Instruct summary per semantic node.

Paper: Appendix B.1/B.4, D.2, G.1, Algorithm 1 line 3 (text only).
Consumes Step 0 corpus.jsonl and Step 2.2 memberships; never reads benchmark
questions, re-embeds passages, changes membership, or selects LSD nodes.
All member passage texts are included in their stored order. The prompts are
from Appendix D.2. No input truncation, recursive summarization or substitute
model is performed by this script.

Dependencies: Python >= 3.10, httpx, filelock. Optional exact local token
preflight: transformers and access to the matching Llama tokenizer. The
OpenAI-compatible endpoint must actually serve Llama-3.3-70B-Instruct and
must reject overlength inputs rather than silently truncate them. A served
model alias is allowed only when it refers to that same model. API credentials
are read from environment variables, never written to artifacts.

Temperature, top-p, output budget, concurrency and retry policy are engineering
choices, not paper-reported generation hyperparameters. The backend and its
model revision must be verified by the operator; an API model label alone
cannot prove the weights being served.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from filelock import FileLock, Timeout

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent if ROOT.name == 'scripts' else ROOT
MODEL = 'meta-llama/Llama-3.3-70B-Instruct'
PAPER = {'nq': (9633, 2408), 'popqa': (8676, 2169),
         'musique': (11656, 2914), '2wiki': (6119, 1529),
         'hotpotqa': (9811, 2452), 'narrativeqa': (4111, 1027)}
SCHEMA = 'sage-node-summaries-1.0'
SYSTEM_PROMPT = ('You are an expert assistant for summarizing a collection of '
                 'related passages. Your goal is to produce a concise and faithful '
                 'summary that preserves the main topic, key entities, relations, '
                 'dates, locations, and other factual details. Do not introduce '
                 'external knowledge or unsupported facts.')
USER_PROMPT = ('Please read the following related passages carefully.\n'
               '––––––––––-\n{cluster_passages}\n––––––––––-\n'
               'Write a unified summary for this group of passages. The summary '
               'should be concise but should not omit important entities or facts '
               'that may be useful for retrieval.')
PASSAGE_SEPARATOR = '\n\n'
REQUESTS = 'summary_requests.jsonl'
SUMMARIES = 'node_summaries.jsonl'
FAILURES = 'failed_nodes.jsonl'
CONFIG = 'summary_config.json'
STATS = 'summary_stats.json'
MANIFEST = 'summary_manifest.json'
OUTPUTS = (REQUESTS, SUMMARIES, FAILURES, CONFIG, STATS)
GMM_OUTPUTS = ('node_memberships.jsonl', 'passage_memberships.jsonl',
               'clustering_stats.json', 'gmm_config.json')


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def read_json(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f'{path.name}: expected object on line {i}')
                yield row


def hashes(folder, names):
    return {name: sha_file(folder / name) for name in names}


def sync_dir(path):
    if os.name == 'posix':
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write(path, writer):
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path, obj):
    atomic_write(path, lambda f: f.write(json.dumps(obj, ensure_ascii=False, indent=2,
                                                    allow_nan=False) + '\n'))


def atomic_jsonl(path, rows):
    def write(f):
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    atomic_write(path, write)


def append_result(path, row):
    data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    with path.open('ab') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def load_inputs(dataset, args):
    """Verify actual Step 0/1/2 identities without loading embedding vectors."""
    corpus_path = args.data_dir / dataset / 'corpus.jsonl'
    gmm = args.artifacts_dir / dataset / 'gmm'
    enc = args.artifacts_dir / dataset / 'passage_embeddings'
    gm_path = gmm / 'gmm_manifest.json'
    em_path = enc / 'encoding_manifest.json'
    gm_hash, em_hash = sha_file(gm_path), sha_file(em_path)
    gm, em = read_json(gm_path), read_json(em_path)
    if (gm.get('schema_version') != 'sage-semantic-nodes-1.0'
            or gm.get('dataset') != dataset or gm.get('status') != 'complete'
            or gm.get('ready_for_node_summarization') is not True):
        raise ValueError('Step 2.2 incomplete or not ready: inspect clustering_stats.json')
    if em.get('dataset') != dataset or em.get('status') != 'complete':
        raise ValueError('Step 1 encoding manifest is incomplete')
    gm_outputs = hashes(gmm, GMM_OUTPUTS)
    if gm.get('output_sha256') != gm_outputs:
        raise ValueError('Step 2.2 output checksum mismatch')
    fit_hash = sha_file(gmm / 'gmm_fit_manifest.json')
    if gm.get('fit_manifest_sha256') != fit_hash:
        raise ValueError('Step 2.1 fit manifest has changed')
    raw = corpus_path.read_bytes()
    corpus_hash = hashlib.sha256(raw).hexdigest()
    step1 = gm.get('step1_input', {})
    if (step1.get('corpus_sha256') != corpus_hash or em.get('corpus_sha256') != corpus_hash
            or step1.get('step1_manifest_sha256') != em_hash
            or step1.get('step1_output_sha256') != em.get('output_sha256')):
        raise ValueError('Corpus or Step 1 identity differs from the GMM input')
    ids_hash = sha_file(enc / 'passage_ids.json')
    if ids_hash != em.get('output_sha256', {}).get('passage_ids.json'):
        raise ValueError('Step 1 passage ID checksum mismatch')
    ids, texts = [], {}
    for i, line in enumerate(raw.decode('utf-8-sig').split('\n'), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f'Invalid corpus record {i}')
        pid, text = row.get('passage_id'), row.get('text')
        if (not isinstance(pid, str) or not pid.strip() or pid in texts
                or not isinstance(text, str) or not text.strip()):
            raise ValueError(f'Invalid or duplicate passage at corpus line {i}')
        ids.append(pid)
        texts[pid] = text  # exact Step 0 text, same field used in Step 1
    if not ids or ids != read_json(enc / 'passage_ids.json'):
        raise ValueError('Corpus ID order differs from Step 1')
    if len(ids) != PAPER[dataset][0] and not args.allow_count_mismatch:
        raise ValueError('Corpus count differs from paper; explicit opt-in required')
    stats = read_json(gmm / 'clustering_stats.json')
    if (stats.get('dataset') != dataset or stats.get('num_passages') != len(ids)
            or gm.get('num_passages') != len(ids) or em.get('num_passages') != len(ids)
            or stats.get('ready_for_node_summarization') is not True
            or stats.get('empty_nodes') != 0 or stats.get('unassigned_passages') != 0):
        raise ValueError('Invalid GMM coverage statistics')
    nodes = list(read_jsonl(gmm / 'node_memberships.jsonl'))
    k = len(nodes)
    if not k or k != gm.get('num_nodes') or k != stats.get('num_nodes'):
        raise ValueError('Node count mismatch')
    reverse = {pid: [] for pid in ids}
    node_ids = set()
    tau = gm.get('tau_gmm')
    if not isinstance(tau, (int, float)) or not 0 <= tau <= 1:
        raise ValueError('Invalid GMM threshold')
    for j, node in enumerate(nodes):
        nid, members = node.get('node_id'), node.get('passage_ids')
        indices, probs = node.get('passage_indices'), node.get('posterior_probabilities')
        if (not isinstance(nid, str) or not nid.strip() or nid in node_ids
                or node.get('component_index') != j or not isinstance(members, list)
                or not members or not isinstance(indices, list) or not isinstance(probs, list)
                or len(members) != len(indices) or len(members) != len(probs)):
            raise ValueError(f'Invalid or empty node record {j}')
        node_ids.add(nid)
        previous = -1
        for pid, idx, prob in zip(members, indices, probs):
            if (type(idx) is not int or not previous < idx < len(ids) or ids[idx] != pid
                    or not isinstance(prob, (float, int)) or not tau < prob <= 1 + 1e-12):
                raise ValueError(f'Invalid member mapping in {nid}')
            reverse[pid].append((nid, j, prob))
            previous = idx
    if any(not v for v in reverse.values()):
        raise ValueError('Unassigned passage: cannot silently repair GMM membership')
    reverse_rows = list(read_jsonl(gmm / 'passage_memberships.jsonl'))
    if len(reverse_rows) != len(ids):
        raise ValueError('Reverse membership count mismatch')
    for i, (pid, row) in enumerate(zip(ids, reverse_rows)):
        expected = reverse[pid]
        if (row.get('passage_id') != pid or row.get('passage_index') != i
                or row.get('node_ids') != [v[0] for v in expected]
                or row.get('component_indices') != [v[1] for v in expected]
                or row.get('posterior_probabilities') != [v[2] for v in expected]):
            raise ValueError('Forward and reverse membership maps disagree')
    if sum(map(len, reverse.values())) != stats.get('total_memberships'):
        raise ValueError('Membership count differs from statistics')
    identity = {'corpus_sha256': corpus_hash, 'gmm_manifest_sha256': gm_hash,
                'gmm_output_sha256': gm_outputs, 'gmm_fit_manifest_sha256': fit_hash,
                'step1_manifest_sha256': em_hash, 'passage_ids_sha256': ids_hash,
                'num_passages': len(ids), 'num_nodes': k}
    return nodes, texts, identity


def messages_for(node, texts):
    joined = PASSAGE_SEPARATOR.join(texts[pid] for pid in node['passage_ids'])
    return [{'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': USER_PROMPT.format(cluster_passages=joined)}]


def generation_config(args):
    return {'model': MODEL, 'served_model': args.served_model,
            'backend_revision': args.backend_revision,
            'endpoint_sha256': hashlib.sha256(args.base_url.encode()).hexdigest(),
            'system_prompt': SYSTEM_PROMPT, 'user_prompt': USER_PROMPT,
            'passage_separator': PASSAGE_SEPARATOR, 'input_field': 'text',
            'temperature': args.temperature, 'top_p': args.top_p,
            'max_output_tokens': args.max_output_tokens, 'summaries_per_node': 1,
            'input_truncation': False, 'benchmark_queries_read': False}


def runtime_config(args):
    return {'context_limit': args.context_limit, 'concurrency': args.concurrency,
            'timeout_seconds': args.timeout, 'max_retries': args.max_retries,
            'tokenizer': args.tokenizer, 'tokenizer_revision': args.tokenizer_revision,
            'token_preflight': 'local_chat_template' if args.tokenizer else 'server_only',
            'httpx_version': httpx.__version__}


def load_tokenizer(args):
    if not args.tokenizer:
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision,
                                         trust_remote_code=False)


def make_requests(dataset, nodes, texts, config, tokenizer, args):
    requests = []
    for node in nodes:
        messages = messages_for(node, texts)
        h = digest({'dataset': dataset, 'node_id': node['node_id'],
                    'passage_ids': node['passage_ids'], 'messages': messages,
                    'generation': config})
        count = None
        if tokenizer is not None:
            tokens = tokenizer.apply_chat_template(messages, tokenize=True,
                                                   add_generation_prompt=True)
            count = len(tokens)
        requests.append({'node_id': node['node_id'], 'passage_ids': node['passage_ids'],
                         'num_passages': len(node['passage_ids']), 'request_sha256': h,
                         'preflight_input_tokens': count,
                         'preflight_status': ('server_only' if count is None else
                            'over_context_limit' if count + args.max_output_tokens > args.context_limit
                            else 'within_context_limit')})
    return requests


def valid_count(value):
    return value if type(value) is int and value >= 0 else None


def validate_result(row, req, config):
    summary = row.get('summary')
    if (row.get('node_id') != req['node_id'] or row.get('passage_ids') != req['passage_ids']
            or row.get('num_passages') != req['num_passages']
            or row.get('request_sha256') != req['request_sha256']
            or row.get('model') != MODEL or row.get('response_model') not in {MODEL, config['served_model']}
            or row.get('finish_reason') != 'stop' or not isinstance(summary, str) or not summary.strip()
            or row.get('summary_sha256') != digest(summary)):
        raise ValueError(f'Invalid saved summary for {req["node_id"]}')
    for key in ('input_tokens', 'output_tokens'):
        if row.get(key) is not None and valid_count(row[key]) is None:
            raise ValueError(f'Invalid token count for {req["node_id"]}')


def read_checkpoint(path, req_by_id, config, repair_tail=False):
    """Only an interrupted final JSONL record can be repaired; never hide corruption."""
    if not path.exists():
        return {}
    result = {}
    with path.open('r+b' if repair_tail else 'rb') as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                if not repair_tail:
                    raise ValueError('Unterminated summary checkpoint record')
                # A record without its newline was not committed. Regenerate it.
                f.seek(offset)
                f.truncate()
                f.flush()
                os.fsync(f.fileno())
                LOG.warning('Removed an uncommitted final summary record')
                break
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('Invalid summary checkpoint record')
            nid = row.get('node_id')
            if nid not in req_by_id or nid in result:
                raise ValueError('Unknown or duplicate summary node ID')
            validate_result(row, req_by_id[nid], config)
            result[nid] = row
    return result


def failure(req, reason, attempts, fatal=False, status=None, usage=None):
    return {'node_id': req['node_id'], 'request_sha256': req['request_sha256'],
            'reason': reason, 'attempts': attempts, 'fatal_service_error': fatal,
            'http_status': status, 'response_usage': usage}


def retry_delay(response, attempt):
    delay = min(60.0, 2.0 ** min(attempt - 1, 6))
    if response is not None:
        try:
            value = float(response.headers.get('Retry-After', ''))
            if math.isfinite(value) and value >= 0:
                delay = max(delay, min(value, 120.0))
        except ValueError:
            pass
    return delay


def generate_one(req, node, texts, args, config, client, stop):
    if req['preflight_status'] == 'over_context_limit':
        return False, failure(req, 'input_plus_output_budget_exceeds_context_limit', 0)
    body = {'model': config['served_model'], 'messages': messages_for(node, texts),
            'temperature': config['temperature'], 'top_p': config['top_p'],
            'max_tokens': config['max_output_tokens'], 'n': 1, 'stream': False}
    for attempt in range(1, args.max_retries + 2):
        if stop.is_set():
            return False, failure(req, 'cancelled_before_request', attempt - 1)
        response = None
        reason = 'unknown_error'
        status = None
        try:
            response = client.post('chat/completions', json=body)
            status = response.status_code
            if status in (401, 403, 404):
                return False, failure(req, 'authentication_or_model_endpoint_error', attempt, True, status)
            if status in (400, 413, 422):
                # Do not log the response body: providers may echo corpus text or credentials.
                return False, failure(req, 'request_rejected_check_context_or_parameters', attempt, False, status)
            if status in (408, 409, 425, 429) or 500 <= status <= 599:
                reason = 'retryable_http_error'
            elif not 200 <= status < 300:
                return False, failure(req, 'unexpected_http_status', attempt, True, status)
            else:
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError('response not an object')
                response_model = data.get('model')
                if response_model not in (MODEL, config['served_model']):
                    return False, failure(req, 'response_model_mismatch_or_missing', attempt, True, status)
                usage = data.get('usage') or {}
                if not isinstance(usage, dict):
                    usage = {}
                input_tokens = valid_count(usage.get('prompt_tokens'))
                output_tokens = valid_count(usage.get('completion_tokens'))
                reported_usage = {'input_tokens': input_tokens, 'output_tokens': output_tokens}
                choices = data.get('choices')
                if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                    raise ValueError('expected exactly one choice')
                choice = choices[0]
                finish = choice.get('finish_reason')
                if finish != 'stop':
                    return False, failure(req, 'incomplete_generation:' + str(finish), attempt,
                                          False, status, reported_usage)
                if input_tokens is not None and input_tokens + (output_tokens or 0) > args.context_limit:
                    return False, failure(req, 'reported_usage_exceeds_context_limit', attempt,
                                          False, status, reported_usage)
                # A matching tokenizer/chat template gives an additional truncation check.
                # Differences are flagged rather than accepted as silently shortened input.
                preflight = req['preflight_input_tokens']
                if preflight is not None and input_tokens is not None and input_tokens < preflight:
                    return False, failure(req, 'server_prompt_tokens_below_local_preflight', attempt,
                                          False, status, reported_usage)
                message = choice.get('message')
                if not isinstance(message, dict):
                    raise ValueError('missing message')
                summary = message.get('content')
                if not isinstance(summary, str) or not summary.strip():
                    reason = 'empty_summary'
                else:
                    summary = summary.strip()
                    row = {'node_id': req['node_id'], 'passage_ids': req['passage_ids'],
                           'num_passages': req['num_passages'], 'summary': summary,
                           'summary_sha256': digest(summary), 'request_sha256': req['request_sha256'],
                           'model': MODEL, 'response_model': response_model,
                           'input_tokens': input_tokens, 'output_tokens': output_tokens,
                           'finish_reason': finish, 'attempts': attempt}
                    validate_result(row, req, config)
                    return True, row
        except httpx.TransportError:
            reason = 'transport_or_timeout_error'
        except (ValueError, TypeError, KeyError):
            reason = 'invalid_response_format'
        if attempt <= args.max_retries and not stop.wait(retry_delay(response, attempt)):
            continue
        return False, failure(req, reason, attempt, False, status)
    raise AssertionError('unreachable')


def make_stats(dataset, nodes, results, failures, elapsed):
    rows = list(results.values())
    def tokens(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return {'known_total': sum(vals) if vals else None, 'reported_nodes': len(vals),
                'missing_nodes': len(rows) - len(vals)}
    return {'dataset': dataset, 'expected_nodes': len(nodes), 'paper_nodes': PAPER[dataset][1],
            'completed_nodes': len(rows), 'pending_nodes': len(nodes)-len(rows),
            'failed_nodes_with_record': len(failures),
            'input_tokens': tokens('input_tokens'), 'output_tokens': tokens('output_tokens'),
            'token_scope': 'accepted summaries only; retries and failed calls may incur additional usage',
            'elapsed_seconds_this_invocation': round(elapsed, 3),
            'all_nodes_summarized': len(rows) == len(nodes), 'benchmark_queries_read': False}


def run_dataset(dataset, args, tokenizer_factory=load_tokenizer, client_factory=httpx.Client):
    start = time.monotonic()
    out = args.artifacts_dir / dataset / 'node_summaries'
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / '.summary.lock'), timeout=0):
        nodes, texts, upstream = load_inputs(dataset, args)
        config = generation_config(args)
        identity = {'schema_version': SCHEMA, 'dataset': dataset, 'input': upstream,
                    'generation': config, 'num_nodes': len(nodes)}
        manifest_path = out / MANIFEST
        if args.overwrite:
            manifest_path.unlink(missing_ok=True)
            for name in OUTPUTS:
                (out / name).unlink(missing_ok=True)
        state = read_json(manifest_path) if manifest_path.exists() else None
        if state is not None:
            if any(state.get(key) != val for key, val in identity.items()):
                raise ValueError('Existing summaries differ in input/model/generation settings; explicit --overwrite required')
            if state.get('status') not in ('complete', 'in_progress'):
                raise ValueError('Invalid summary manifest status')
        elif any((out / name).exists() for name in OUTPUTS):
            raise ValueError('Orphaned summary outputs; explicit --overwrite required')
        # Completed outputs can be checked and reused without tokenizer or API access.
        if state is not None and state['status'] == 'complete':
            if state.get('output_sha256') != hashes(out, OUTPUTS):
                raise ValueError('Completed summary artifact checksum mismatch')
            requests = make_requests(dataset, nodes, texts, config, None, args)
            req_by_id = {r['node_id']: r for r in requests}
            results = read_checkpoint(out / SUMMARIES, req_by_id, config)
            if len(results) != len(nodes):
                raise ValueError('Completed summary count mismatch')
            LOG.info('%s: verified and reused %d summaries', dataset, len(results))
            return True
        if args.verify_only:
            raise ValueError('No complete summary manifest to verify')
        if state is None:
            atomic_json(manifest_path, {**identity, 'status': 'in_progress'})
        tokenizer = tokenizer_factory(args)
        requests = make_requests(dataset, nodes, texts, config, tokenizer, args)
        req_by_id = {r['node_id']: r for r in requests}
        node_by_id = {r['node_id']: r for r in nodes}
        results = read_checkpoint(out / SUMMARIES, req_by_id, config, repair_tail=True)
        failures = {}
        if (out / FAILURES).exists():
            for row in read_jsonl(out / FAILURES):
                nid = row.get('node_id')
                if nid not in req_by_id or row.get('request_sha256') != req_by_id[nid]['request_sha256']:
                    raise ValueError('Stale failure checkpoint')
                if nid not in results:
                    failures[nid] = row
        atomic_json(out / CONFIG, {'generation': config, 'runtime': runtime_config(args),
                                   'paper_specified': ['model', 'prompts', 'all_member_passages'],
                                   'note': 'Generation parameters and service settings are reproduction choices.'})
        atomic_jsonl(out / REQUESTS, requests)
        if not (out / SUMMARIES).exists():
            atomic_jsonl(out / SUMMARIES, [])
        atomic_jsonl(out / FAILURES, failures.values())
        pending = [r for r in requests if r['node_id'] not in results]
        LOG.info('%s: %d complete, %d pending', dataset, len(results), len(pending))
        stop = threading.Event()
        interrupted = False
        fatal = False
        def commit(ok, row):
            nid = row['node_id']
            if ok:
                if nid in results:
                    raise ValueError('Duplicate generated summary')
                append_result(out / SUMMARIES, row)
                results[nid] = row
                if failures.pop(nid, None) is not None:
                    atomic_jsonl(out / FAILURES, failures.values())
                if len(results) % 100 == 0 or len(results) == len(nodes):
                    LOG.info('%s: %d/%d summaries saved', dataset, len(results), len(nodes))
            else:
                failures[nid] = row
                atomic_jsonl(out / FAILURES, failures.values())
                LOG.warning('%s %s: %s', dataset, nid, row['reason'])
        # Preflight failures are committed without contacting the service.
        to_send = []
        for req in pending:
            if req['preflight_status'] == 'over_context_limit':
                commit(False, failure(req, 'input_plus_output_budget_exceeds_context_limit', 0))
            else:
                to_send.append(req)
        if to_send:
            api_key = os.environ.get('SAGE_LLM_API_KEY') or os.environ.get('OPENAI_API_KEY')
            headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
            with client_factory(base_url=args.base_url.rstrip('/')+'/', headers=headers,
                                timeout=httpx.Timeout(args.timeout), follow_redirects=False,
                                limits=httpx.Limits(max_connections=args.concurrency,
                                                    max_keepalive_connections=args.concurrency)) as client:
                executor = cf.ThreadPoolExecutor(max_workers=args.concurrency)
                active = {}
                iterator = iter(to_send)
                def fill():
                    while not stop.is_set() and len(active) < args.concurrency:
                        req = next(iterator, None)
                        if req is None:
                            break
                        future = executor.submit(generate_one, req, node_by_id[req['node_id']],
                                                 texts, args, config, client, stop)
                        active[future] = req
                try:
                    fill()
                    while active:
                        done, _ = cf.wait(active, return_when=cf.FIRST_COMPLETED)
                        for future in done:
                            req = active.pop(future)
                            ok, row = future.result()
                            commit(ok, row)
                            if not ok and row.get('fatal_service_error'):
                                fatal = True
                                stop.set()
                        fill()
                except KeyboardInterrupt:
                    interrupted = True
                    stop.set()
                    LOG.warning('Interrupted; retaining committed summaries and draining active requests')
                finally:
                    stop.set()
                    executor.shutdown(wait=True, cancel_futures=True)
                if interrupted:
                    # Commit any already completed responses not consumed before Ctrl-C.
                    for future, req in active.items():
                        if future.cancelled() or not future.done() or req['node_id'] in results:
                            continue
                        ok, row = future.result()
                        if ok:
                            commit(ok, row)
        # Revalidate the consumed upstream inputs before publishing complete outputs.
        _, _, after = load_inputs(dataset, args)
        if after != upstream:
            raise ValueError('Upstream artifacts changed during summarization')
        # Re-read the durable journal to verify that every committed row is valid.
        results = read_checkpoint(out / SUMMARIES, req_by_id, config, repair_tail=True)
        failures = {nid: row for nid, row in failures.items() if nid not in results}
        atomic_jsonl(out / FAILURES, (failures[r['node_id']] for r in requests if r['node_id'] in failures))
        stats = make_stats(dataset, nodes, results, failures, time.monotonic()-start)
        atomic_json(out / STATS, stats)
        complete = len(results) == len(nodes)
        if complete:
            # Canonical node order for Step 4; no changes to the summary text.
            atomic_jsonl(out / SUMMARIES, (results[r['node_id']] for r in requests))
        final = {**identity, 'status': 'complete' if complete else 'in_progress',
                 'completed_nodes': len(results), 'pending_nodes': len(nodes)-len(results),
                 'benchmark_queries_read': False,
                 'validation': {'all_nodes_summarized': complete, 'all_member_ids_preserved': True,
                                'nonempty_stop_finished_summaries': True,
                                'semantic_faithfulness_automatically_verified': False,
                                'server_no_truncation_requires_matching_backend': True}}
        if complete:
            final['output_sha256'] = hashes(out, OUTPUTS)
        atomic_json(manifest_path, final)
        if interrupted:
            raise KeyboardInterrupt
        if fatal:
            LOG.error('%s: fatal service error; remaining requests were not scheduled', dataset)
        return complete


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=[*PAPER, 'all'], default='all')
    p.add_argument('--data-dir', type=Path, default=PROJECT_ROOT/'datasets')
    p.add_argument('--artifacts-dir', type=Path, default=PROJECT_ROOT/'artifacts')
    p.add_argument('--base-url', default=os.environ.get('SAGE_LLM_BASE_URL', 'http://localhost:8000/v1'),
                   help='OpenAI-compatible API base URL, including /v1 if required')
    p.add_argument('--served-model', default=MODEL, help='Alias only for the exact paper model')
    p.add_argument('--backend-revision', default=None, help='Optional verified model revision/deployment identifier')
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top-p', type=float, default=1.0)
    p.add_argument('--max-output-tokens', type=int, default=1024)
    p.add_argument('--context-limit', type=int, default=131072,
                   help='Actual server context limit; default is an engineering setting')
    p.add_argument('--tokenizer', default=None, help='Optional matching Llama tokenizer ID or local path')
    p.add_argument('--tokenizer-revision', default=None)
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--timeout', type=float, default=180.0)
    p.add_argument('--max-retries', type=int, default=5, help='Retries after the initial request')
    p.add_argument('--allow-count-mismatch', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args(argv)
    a.base_url = a.base_url.rstrip('/')
    url = urlsplit(a.base_url)
    if (url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password
            or url.query or url.fragment):
        p.error('base URL must be HTTP(S), without embedded credentials, query or fragment')
    if not a.served_model.strip():
        p.error('served model cannot be empty')
    if not (math.isfinite(a.temperature) and 0 <= a.temperature <= 2 and
            math.isfinite(a.top_p) and 0 < a.top_p <= 1):
        p.error('invalid sampling parameters')
    if not 0 < a.max_output_tokens < a.context_limit or a.concurrency < 1 or a.max_retries < 0:
        p.error('invalid token budget, concurrency or retries')
    if not math.isfinite(a.timeout) or a.timeout <= 0:
        p.error('timeout must be positive and finite')
    if a.overwrite and a.verify_only:
        p.error('overwrite and verify-only are mutually exclusive')
    return a


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    # HTTPX INFO logs can expose endpoint URLs; do not log requests or payloads.
    logging.getLogger('httpx').setLevel(logging.WARNING)
    args = parse_args()
    complete = True
    try:
        for dataset in (PAPER if args.dataset == 'all' else [args.dataset]):
            try:
                complete = run_dataset(dataset, args) and complete
            except (ValueError, OSError, Timeout) as exc:
                LOG.error('%s: %s', dataset, exc)
                complete = False
    except KeyboardInterrupt:
        LOG.warning('Interrupted; committed summary records retained')
        return 130
    except Exception:
        LOG.exception('Node summarization failed')
        return 1
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
