#!/usr/bin/env python3
"""SAGE Step 5: corpus-side atomic query generation (Appendix E.1).

Generate once per unique passage, using the paper's Llama-3.3-70B-Instruct
and original prompts. Keep the raw response and at most three parsed candidates.
No semantic validity filtering, embedding, local retrieval, negative mining,
LSD, ACS, or benchmark question access occurs here. Step 6 filters candidates.

Place beside generate_node_summaries.py in scripts/. Reuses that module's
atomic I/O, hashing, token preflight, and retry helpers. Python >= 3.10,
httpx, filelock; optional transformers for exact local chat-template preflight.
The OpenAI-compatible server must serve the exact paper model and must not
silently truncate inputs. A model alias is not proof of the served weights.
API credentials are taken from the environment and never saved to artifacts.
Generation parameters, parsing/capping, and service settings are engineering
choices; the paper does not disclose all of them.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from filelock import FileLock, Timeout

from generate_node_summaries import (
    MODEL, PROJECT_ROOT, PAPER as NODE_PAPER, append_result, atomic_json,
    atomic_jsonl, digest, hashes, load_tokenizer, read_json, retry_delay,
    runtime_config, valid_count,
)

LOG = logging.getLogger(__name__)
PAPER = {name: counts[0] for name, counts in NODE_PAPER.items()}
SCHEMA = 'sage-atomic-queries-1.0'
MAX_QUERIES = 3
SYSTEM_PROMPT = (
    'You are an expert assistant for generating retrieval-style atomic questions '
    'from a passage. Each question must be answerable using only the given passage. '
    'Do not use external knowledge. Do not ask vague questions such as “What is '
    'this passage about?” Each question should focus on one specific entity, '
    'relation, attribute, date, location, event, or fact.'
)
USER_PROMPT = (
    'Read the passage below.\n'
    '––––––––––-\n{source_passage}\n––––––––––-\n'
    'Generate concise retrieval-style questions that satisfy the following requirements:\n'
    '1. Each question can be directly answered by the passage.\n'
    '2. Each question expresses one atomic knowledge point.\n'
    '3. Each question should be useful for retrieving this passage from a corpus.\n'
    '4. Avoid overly broad or topic-level questions.\n'
    '5. Do not introduce unsupported facts.\n\n'
    'Return only the questions, one per line.'
)
REQUESTS = 'atomic_query_requests.jsonl'
QUERIES = 'atomic_queries.jsonl'
FAILURES = 'failed_passages.jsonl'
CONFIG = 'atomic_query_config.json'
STATS = 'atomic_query_stats.json'
MANIFEST = 'atomic_query_manifest.json'
OUTPUTS = (REQUESTS, QUERIES, FAILURES, CONFIG, STATS)
# Only remove explicit list markers; no rewriting, semantic filtering or repair.
LIST_PREFIX = re.compile(r'^\s*(?:(?:\d+[.)]|\(\d+\)|[-*•])\s+)')


def load_inputs(dataset, args):
    """Read only the Step 0 corpus and its manifest, not the QA file."""
    folder = args.data_dir / dataset
    raw = (folder / 'corpus.jsonl').read_bytes()
    manifest_raw = (folder / 'dataset_manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    corpus_hash = hashlib.sha256(raw).hexdigest()
    if (manifest.get('schema_version') != '1.0' or manifest.get('dataset') != dataset
            or manifest.get('output_sha256', {}).get('corpus.jsonl') != corpus_hash):
        raise ValueError('Step 0 dataset manifest or corpus checksum mismatch')
    texts = {}
    # Split on JSONL newlines only; preserve Unicode line separators inside text.
    for i, line in enumerate(raw.decode('utf-8-sig').split('\n'), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f'Invalid corpus record at line {i}')
        pid, text = row.get('passage_id'), row.get('text')
        if (not isinstance(pid, str) or not pid.strip() or pid in texts
                or not isinstance(text, str) or not text.strip()):
            raise ValueError(f'Invalid or duplicate passage at corpus line {i}')
        texts[pid] = text
    n = len(texts)
    if not n or manifest.get('observed_counts', {}).get('passages') != n:
        raise ValueError('Corpus count does not match Step 0 manifest')
    if n != PAPER[dataset] and not args.allow_count_mismatch:
        raise ValueError(f'{dataset}: {n} passages, expected {PAPER[dataset]} in Table 7')
    return texts, {'corpus_sha256': corpus_hash,
                   'dataset_manifest_sha256': hashlib.sha256(manifest_raw).hexdigest(),
                   'num_passages': n, 'paper_expected_passages': PAPER[dataset],
                   'paper_count_matches': n == PAPER[dataset]}


def messages_for(text):
    return [{'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': USER_PROMPT.format(source_passage=text)}]


def generation_config(args):
    return {'model': MODEL, 'served_model': args.served_model,
            'backend_revision': args.backend_revision,
            'endpoint_sha256': hashlib.sha256(args.base_url.encode()).hexdigest(),
            'system_prompt': SYSTEM_PROMPT, 'user_prompt': USER_PROMPT,
            'input_field': 'text', 'temperature': args.temperature, 'top_p': args.top_p,
            'max_output_tokens': args.max_output_tokens, 'max_queries_per_passage': MAX_QUERIES,
            'parser_version': 'line-exact-dedup-cap-1.0', 'input_truncation': False,
            'semantic_filtering': False, 'benchmark_queries_read': False}


def parse_candidates(raw, pid):
    """Return first three distinct nonblank lines after list-marker removal.

    Keep even non-question-like lines here: Appendix E.2 filtering is Step 6.
    The full raw response is retained for audit, including excess candidates.
    """
    seen, candidates = set(), []
    nonempty, duplicates = 0, 0
    for line in raw.splitlines():
        line = LIST_PREFIX.sub('', line.strip(), count=1).strip()
        if not line:
            continue
        nonempty += 1
        if line in seen:
            duplicates += 1
            continue
        seen.add(line)
        candidates.append(line)
    queries = [{'query_id': f'{pid}::q{i}', 'question': q}
               for i, q in enumerate(candidates[:MAX_QUERIES])]
    return queries, {'nonempty_parsed_lines': nonempty, 'exact_duplicate_lines': duplicates,
                     'unique_candidates_before_cap': len(candidates),
                     'candidates_discarded_by_cap': max(0, len(candidates)-MAX_QUERIES)}


def make_requests(dataset, texts, config, tokenizer, args):
    rows = []
    for pid, text in texts.items():
        messages = messages_for(text)
        h = digest({'dataset': dataset, 'passage_id': pid, 'messages': messages,
                    'generation': config})
        count = None
        if tokenizer is not None:
            count = len(tokenizer.apply_chat_template(messages, tokenize=True,
                                                      add_generation_prompt=True))
        rows.append({'passage_id': pid, 'request_sha256': h,
                     'preflight_input_tokens': count,
                     'preflight_status': ('server_only' if count is None else
                         'over_context_limit' if count + args.max_output_tokens > args.context_limit
                         else 'within_context_limit')})
    return rows


def validate_result(row, req, config):
    pid = req['passage_id']
    raw = row.get('raw_response')
    if (row.get('passage_id') != pid or row.get('request_sha256') != req['request_sha256']
            or row.get('model') != MODEL
            or row.get('response_model') not in (MODEL, config['served_model'])
            or row.get('finish_reason') != 'stop' or not isinstance(raw, str)
            or row.get('raw_response_sha256') != digest(raw)):
        raise ValueError(f'Invalid saved atomic-query response for {pid}')
    queries, parsing = parse_candidates(raw, pid)
    if (row.get('queries') != queries or row.get('num_queries') != len(queries)
            or row.get('parsing') != parsing):
        raise ValueError(f'Invalid saved query parsing for {pid}')
    for key in ('input_tokens', 'output_tokens'):
        if row.get(key) is not None and valid_count(row[key]) is None:
            raise ValueError(f'Invalid token count for {pid}')


def read_checkpoint(path, req_by_id, config, repair_tail=False, failures=False):
    """Read durable JSONL. Only an uncommitted trailing record may be removed.

    Failure journal may contain repeated attempts; latest failure wins.
    Successful results must have exactly one record per passage.
    """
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
                    raise ValueError(f'Unterminated record in {path.name}')
                f.seek(offset)
                f.truncate()
                f.flush()
                os.fsync(f.fileno())
                LOG.warning('Removed uncommitted final record from %s', path.name)
                break
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'Invalid record in {path.name}')
            pid = row.get('passage_id')
            if pid not in req_by_id or (pid in result and not failures):
                raise ValueError(f'Unknown or duplicate passage in {path.name}')
            req = req_by_id[pid]
            if failures:
                if row.get('request_sha256') != req['request_sha256']:
                    raise ValueError('Stale failure record')
            else:
                validate_result(row, req, config)
            result[pid] = row
    return result


def failure(req, reason, attempts, fatal=False, status=None, usage=None):
    return {'passage_id': req['passage_id'], 'request_sha256': req['request_sha256'],
            'reason': reason, 'attempts': attempts, 'fatal_service_error': fatal,
            'http_status': status, 'response_usage': usage}


def generate_one(req, text, args, config, client, stop):
    if req['preflight_status'] == 'over_context_limit':
        return False, failure(req, 'input_plus_output_budget_exceeds_context_limit', 0)
    body = {'model': config['served_model'], 'messages': messages_for(text),
            'temperature': config['temperature'], 'top_p': config['top_p'],
            'max_tokens': config['max_output_tokens'], 'n': 1, 'stream': False}
    for attempt in range(1, args.max_retries + 2):
        if stop.is_set():
            return False, failure(req, 'cancelled_before_request', attempt-1)
        response, status = None, None
        reason = 'unknown_error'
        try:
            response = client.post('chat/completions', json=body)
            status = response.status_code
            if status in (401, 403, 404):
                return False, failure(req, 'authentication_or_model_endpoint_error', attempt, True, status)
            if status in (400, 413, 422):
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
                reported = {'input_tokens': input_tokens, 'output_tokens': output_tokens}
                choices = data.get('choices')
                if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                    raise ValueError('expected exactly one choice')
                choice = choices[0]
                finish = choice.get('finish_reason')
                if finish != 'stop':
                    return False, failure(req, 'incomplete_generation:' + str(finish), attempt, False, status, reported)
                if input_tokens is not None and input_tokens + (output_tokens or 0) > args.context_limit:
                    return False, failure(req, 'reported_usage_exceeds_context_limit', attempt, False, status, reported)
                preflight = req['preflight_input_tokens']
                if preflight is not None and input_tokens is not None and input_tokens < preflight:
                    return False, failure(req, 'server_prompt_tokens_below_local_preflight', attempt, False, status, reported)
                message = choice.get('message')
                if not isinstance(message, dict) or not isinstance(message.get('content'), str):
                    raise ValueError('missing text content')
                if message.get('refusal'):
                    return False, failure(req, 'model_refusal', attempt, False, status, reported)
                raw = message['content']
                # A completed empty response is a legitimate zero-candidate result.
                # Do not regenerate solely to force a positive query count.
                queries, parsing = parse_candidates(raw, req['passage_id'])
                row = {'passage_id': req['passage_id'], 'queries': queries,
                       'num_queries': len(queries), 'raw_response': raw,
                       'raw_response_sha256': digest(raw), 'parsing': parsing,
                       'request_sha256': req['request_sha256'], 'model': MODEL,
                       'response_model': response_model, 'input_tokens': input_tokens,
                       'output_tokens': output_tokens, 'finish_reason': finish, 'attempts': attempt}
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


def make_stats(dataset, texts, results, failures, elapsed):
    rows = list(results.values())
    counts = [r['num_queries'] for r in rows]
    def tokens(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return {'known_total': sum(vals) if vals else None, 'reported_passages': len(vals),
                'missing_passages': len(rows)-len(vals)}
    return {'dataset': dataset, 'expected_passages': len(texts), 'paper_passages': PAPER[dataset],
            'completed_passages': len(rows), 'pending_passages': len(texts)-len(rows),
            'failed_passages_with_record': len(failures),
            'candidate_questions': sum(counts),
            'candidate_questions_per_completed_passage': sum(counts)/len(rows) if rows else None,
            'query_count_distribution': {str(i): counts.count(i) for i in range(MAX_QUERIES+1)},
            'zero_candidate_passages': counts.count(0),
            'over_three_before_cap': sum(r['parsing']['unique_candidates_before_cap'] > MAX_QUERIES for r in rows),
            'unique_candidates_before_cap': sum(r['parsing']['unique_candidates_before_cap'] for r in rows),
            'exact_duplicate_lines': sum(r['parsing']['exact_duplicate_lines'] for r in rows),
            'candidates_discarded_by_cap': sum(r['parsing']['candidates_discarded_by_cap'] for r in rows),
            'input_tokens': tokens('input_tokens'), 'output_tokens': tokens('output_tokens'),
            'token_scope': 'accepted responses only; failed calls and retries may incur additional usage',
            'elapsed_seconds_this_invocation': round(elapsed, 3),
            'all_passages_processed': len(rows) == len(texts),
            'semantic_validity_evaluated': False, 'benchmark_queries_read': False}


def run_dataset(dataset, args, tokenizer_factory=load_tokenizer, client_factory=httpx.Client):
    start = time.monotonic()
    out = args.artifacts_dir / dataset / 'atomic_queries'
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / '.atomic_query.lock'), timeout=0):
        texts, upstream = load_inputs(dataset, args)
        config = generation_config(args)
        identity = {'schema_version': SCHEMA, 'dataset': dataset, 'input': upstream,
                    'generation': config, 'num_passages': len(texts)}
        manifest_path = out / MANIFEST
        if args.overwrite:
            manifest_path.unlink(missing_ok=True)
            for name in OUTPUTS:
                (out / name).unlink(missing_ok=True)
        state = read_json(manifest_path) if manifest_path.exists() else None
        if state is not None:
            if any(state.get(k) != v for k, v in identity.items()):
                raise ValueError('Existing queries differ in input/model/generation settings; explicit --overwrite required')
            if state.get('status') not in ('complete', 'in_progress'):
                raise ValueError('Invalid atomic query manifest status')
        elif any((out / name).exists() for name in OUTPUTS):
            raise ValueError('Orphaned atomic query outputs; explicit --overwrite required')
        if state is not None and state['status'] == 'complete':
            if state.get('output_sha256') != hashes(out, OUTPUTS):
                raise ValueError('Completed atomic query artifact checksum mismatch')
            reqs = make_requests(dataset, texts, config, None, args)
            results = read_checkpoint(out / QUERIES, {r['passage_id']: r for r in reqs}, config)
            if list(results) != list(texts) or state.get('completed_passages') != len(texts):
                raise ValueError('Completed atomic query count/order mismatch')
            LOG.info('%s: verified and reused %d passage records', dataset, len(results))
            return True
        if args.verify_only:
            raise ValueError('No complete atomic query manifest to verify')
        if state is None:
            atomic_json(manifest_path, {**identity, 'status': 'in_progress'})
        tokenizer = tokenizer_factory(args)
        requests = make_requests(dataset, texts, config, tokenizer, args)
        req_by_id = {r['passage_id']: r for r in requests}
        results = read_checkpoint(out / QUERIES, req_by_id, config, repair_tail=True)
        failures = read_checkpoint(out / FAILURES, req_by_id, config, repair_tail=True, failures=True)
        failures = {pid: r for pid, r in failures.items() if pid not in results}
        atomic_json(out / CONFIG, {'generation': config, 'runtime': runtime_config(args),
                    'paper_specified': ['model', 'prompts', 'max_queries_per_passage'],
                    'note': 'Parsing/capping, decoding and service settings are reproduction choices. Step 6 filters candidates.'})
        atomic_jsonl(out / REQUESTS, requests)
        if not (out / QUERIES).exists():
            atomic_jsonl(out / QUERIES, [])
        atomic_jsonl(out / FAILURES, failures.values())
        pending = [r for r in requests if r['passage_id'] not in results]
        LOG.info('%s: %d complete, %d pending', dataset, len(results), len(pending))
        stop = threading.Event()
        interrupted = False
        fatal = False

        def commit(ok, row):
            pid = row['passage_id']
            if ok:
                if pid in results:
                    raise ValueError('Duplicate successful response')
                append_result(out / QUERIES, row)
                results[pid] = row
                failures.pop(pid, None)
                if len(results) % 100 == 0 or len(results) == len(texts):
                    LOG.info('%s: %d/%d passage records saved', dataset, len(results), len(texts))
            else:
                append_result(out / FAILURES, row)
                failures[pid] = row
                LOG.warning('%s %s: %s', dataset, pid, row['reason'])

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
                        future = executor.submit(generate_one, req, texts[req['passage_id']],
                                                 args, config, client, stop)
                        active[future] = req
                try:
                    fill()
                    while active:
                        done, _ = cf.wait(active, return_when=cf.FIRST_COMPLETED)
                        for future in done:
                            ok, row = future.result()
                            commit(ok, row)
                            active.pop(future)
                            if not ok and row.get('fatal_service_error'):
                                fatal = True
                                stop.set()
                        fill()
                except KeyboardInterrupt:
                    interrupted = True
                    stop.set()
                    LOG.warning('Interrupted; retaining committed responses and draining active requests')
                finally:
                    stop.set()
                    executor.shutdown(wait=True, cancel_futures=True)
                if interrupted:
                    for future, req in active.items():
                        if future.cancelled() or req['passage_id'] in results:
                            continue
                        ok, row = future.result()
                        if ok:
                            commit(ok, row)
        _, after = load_inputs(dataset, args)
        if after != upstream:
            raise ValueError('Upstream corpus changed during generation')
        results = read_checkpoint(out / QUERIES, req_by_id, config, repair_tail=True)
        failures = {pid: row for pid, row in failures.items() if pid not in results}
        atomic_jsonl(out / FAILURES, (failures[pid] for pid in texts if pid in failures))
        stats = make_stats(dataset, texts, results, failures, time.monotonic()-start)
        atomic_json(out / STATS, stats)
        complete = len(results) == len(texts)
        if complete:
            # Canonical corpus order; stable IDs independent of concurrent completion order.
            atomic_jsonl(out / QUERIES, (results[pid] for pid in texts))
        final = {**identity, 'status': 'complete' if complete else 'in_progress',
                 'completed_passages': len(results), 'pending_passages': len(texts)-len(results),
                 'num_candidate_queries': stats['candidate_questions'], 'benchmark_queries_read': False,
                 'validation': {'all_passages_processed': complete,
                                'query_ids_unique': True, 'query_source_mapping_consistent': True,
                                'max_queries_per_passage_respected': True,
                                'raw_responses_preserved': True, 'stop_finished_responses_only': True,
                                'semantic_validity_automatically_verified': False,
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
    p.add_argument('--max-output-tokens', type=int, default=512)
    p.add_argument('--context-limit', type=int, default=131072, help='Actual server context limit')
    p.add_argument('--tokenizer', default=None, help='Optional matching Llama tokenizer ID or local path')
    p.add_argument('--tokenizer-revision', default=None)
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--timeout', type=float, default=180.0)
    p.add_argument('--max-retries', type=int, default=5, help='Retries after initial request')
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
    if not (math.isfinite(a.temperature) and 0 <= a.temperature <= 2
            and math.isfinite(a.top_p) and 0 < a.top_p <= 1):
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
        LOG.warning('Interrupted; committed atomic query records retained')
        return 130
    except Exception:
        LOG.exception('Atomic query generation failed')
        return 1
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
