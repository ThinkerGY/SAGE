#!/usr/bin/env python3
"""Shared Step 9–12 utilities. Place beside the previously released scripts.
All offline functions use corpus-derived artifacts only. Benchmark labels are
opened exclusively by the evaluation scripts (retrieval sees question text).
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager, ExitStack
import json
import math
import os
from pathlib import Path
import tempfile
import numpy as np
from filelock import FileLock
import encode_passages as ep
import encode_node_summaries as ne
import generate_node_summaries as ns
import validate_atomic_queries as va
import encode_atomic_queries as eq
import filter_atomic_queries as fq
import mine_hard_negatives as hn
import detect_lsd as lsd

require = va.require
sha = ep.sha256_file
read = ep.read_json
def rows(path): return list(ns.read_jsonl(path))
write = ep.atomic_json
write_rows = ns.atomic_jsonl
hashes = ne.file_hashes


def parser(doc, gpu=False):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument('--dataset', choices=[*ep.DATASETS, 'all'], default='all')
    p.add_argument('--data-dir', type=Path, default=ep.PROJECT_ROOT/'datasets')
    p.add_argument('--artifacts-dir', type=Path, default=ep.PROJECT_ROOT/'artifacts')
    p.add_argument('--allow-count-mismatch', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--verify-only', action='store_true')
    if gpu:
        p.add_argument('--device', default='cuda')
        p.add_argument('--model-cache-dir', type=Path)
        p.add_argument('--local-files-only', action='store_true')
    return p


def datasets(a):
    require(not (a.overwrite and a.verify_only), 'overwrite and verify-only are mutually exclusive')
    return list(ep.DATASETS) if a.dataset == 'all' else [a.dataset]


@contextmanager
def offline(dataset, a):
    """Same lock order and validation as Step 8. No benchmark access."""
    with va.locked(dataset, a) as base, ne.locked_dataset(dataset, a) as idx, ExitStack() as stack:
        for folder, lock in [('query_embeddings','.query_encoding.lock'),('query_filtering','.filtering.lock'),
                             ('hard_negatives','.hard_negatives.lock'),('lsd','.lsd.lock')]:
            require((base/folder).is_dir(), f'Missing {folder}')
            stack.enter_context(FileLock(str(base/folder/lock), timeout=0))
        inputs = eq.load_inputs(dataset, a)
        texts, _, pc, _ = inputs
        queries, qvec, qi = eq.verify_encoding(dataset, a, inputs)
        index, ii = fq.load_index(dataset, a, idx)
        require(list(texts)==index.passage_ids and qi['corpus_sha256']==index.identity['file_sha256']['corpus']
                and qi['passage_encoding_manifest_sha256']==index.identity['file_sha256']['passage_encoding_manifest'], 'Query/index mismatch')
        node_queries, fi, count = hn.load_filtering(dataset, base, queries, index, qi, ii)
        folder, mc, ms, hi = lsd.load_mining(dataset, base, {**qi,**ii,**fi},len(texts),len(index.nodes),count)
        ld=base/'lsd'; lm=read(ld/lsd.MANIFEST); cfg=read(ld/lsd.CONFIG); sel=read(ld/lsd.SELECTED)
        require(lm.get('schema_version')==lsd.SCHEMA and lm.get('dataset')==dataset and lm.get('status')=='complete'
                and lm.get('input')=={**qi,**ii,**fi,**hi} and lm.get('settings')==cfg
                and lm.get('output_sha256')==hashes(ld,lsd.OUTPUTS) and sel.get('selection_complete') is True,
                'Incomplete or stale LSD selection')
        require(sel['num_nodes']==len(index.nodes) and sel['target_margin']==cfg['target_margin']
                and sel['selected_ratio']==cfg['selected_ratio'] and sel['num_selected_nodes']==lsd.budget(len(index.nodes),cfg['selected_ratio'])
                and len(set(sel['selected_node_ids']))==sel['num_selected_nodes']==len(sel['selected_component_indices'])
                and all(type(i) is int and 0<=i<len(index.nodes) and index.nodes[i]['node_id']==nid
                        for i,nid in zip(sel['selected_component_indices'],sel['selected_node_ids'])), 'Invalid selected nodes')
        chosen=set(sel['selected_node_ids']); node_map={n['node_id']:n for n in index.nodes}
        # Verify all saved negative records against the Step 6 pair ordering and audit.
        neg=iter(rows(folder/hn.NEGATIVES)); audit=iter(rows(folder/hn.RECORDS)); pairs=[]
        for node,nq in zip(index.nodes,node_queries,strict=True):
            for pair in nq['queries']:
                r=next(neg,None); au=next(audit,None)
                lsd.check_pair(node,pair,r,au,index.passage_ids,mc['hard_negative_cap'])
                if node['node_id'] in chosen and r['eligible_for_acs']:
                    pairs.append(r)
        require(next(neg,None) is None and next(audit,None) is None,'Extra negative records')
        require(len(pairs)==sel['selected_query_node_pairs']==lm['selected_query_node_pairs']
                and sum(len(r['negatives']) for r in pairs)==sel['selected_training_triplets']==lm['selected_training_triplets'], 'ACS sample counts mismatch')
        identity={'lsd_manifest_sha256':sha(ld/lsd.MANIFEST),'hard_negative_manifest_sha256':sha(folder/hn.MANIFEST),
                  'index_manifest_sha256':ii['index_manifest_sha256'],'query_encoding_manifest_sha256':qi['query_encoding_manifest_sha256']}
        yield argparse.Namespace(base=base,idx=idx,index=index,queries=queries,qvec=qvec,pc=pc,selection=sel,
                                 pairs=pairs,node_map=node_map,identity=identity)


def query_settings(pc):
    return {k:pc[k] for k in ('model_id','model_revision','remote_code_revision','inference_dtype','max_length')} | {'instruction':eq.INSTRUCTION,'dimension':ep.DIM}


class FrozenQueryEncoder:
    """Use native NV-Embed encode for pooled vectors and capture the final
    backbone hidden states before latent-attention pooling. This hook is an
    explicit implementation choice: paper does not identify a token layer.
    One input at a time, no padding from other inputs. Keep attended tokens,
    including instruction and special tokens. Fail closed on incompatible
    model APIs, rather than substituting a pooled vector.
    """
    def __init__(self,a,pc):
        self.settings=query_settings(pc)
        self.native=eq.create_encoder(a,eq.settings_for(pc,1))

    def encode(self,text,token_level=False):
        import torch
        n=self.native
        # Lazy initialization uses the exact same loading code as Step 6.
        if n.model is None:
            from transformers import AutoModel
            n.model=AutoModel.from_pretrained(ep.MODEL_ID,revision=n.args.revision.lower(),
                code_revision=n.args.revision.lower(),trust_remote_code=True,torch_dtype=n.dtype,
                cache_dir=str(n.args.model_cache_dir) if n.args.model_cache_dir else None,
                local_files_only=n.args.local_files_only).to(n.device).eval()
            n.model.requires_grad_(False)
        captured=[]; handle=None
        if token_level:
            backbone=getattr(n.model,'embedding_model',None)
            require(isinstance(backbone,torch.nn.Module),'NV-Embed backbone embedding_model not exposed; inspect pinned remote code')
            def hook(module,args,kwargs,output):
                h=getattr(output,'last_hidden_state',None)
                if h is None and isinstance(output,dict): h=output.get('last_hidden_state')
                if h is None and isinstance(output,(tuple,list)) and output: h=output[0]
                require(isinstance(h,torch.Tensor) and h.ndim==3 and h.shape[0]==1 and h.shape[-1]==ep.DIM,
                        'Unexpected NV-Embed token representation')
                mask=kwargs.get('attention_mask')
                if mask is not None:
                    require(mask.ndim==2 and tuple(mask.shape)==tuple(h.shape[:2]),'Unexpected backbone attention mask')
                    h=h[0,mask[0].bool()]
                else: h=h[0]  # singleton input, native encoder does not pad to a batch maximum
                captured.append(h.detach().float().cpu().numpy().copy())
            handle=backbone.register_forward_hook(hook,with_kwargs=True)
        try:
            pooled=ep.normalize_batch(n([text]),1)[0]
        finally:
            if handle is not None: handle.remove()
        if not token_level: return pooled,None
        require(len(captured)==1,'Expected exactly one backbone call for one query')
        h=captured[0]; require(h.ndim==2 and h.shape[0]>0 and h.shape[1]==ep.DIM and np.isfinite(h).all(),'Invalid token features')
        return pooled,h


def atomic_binary(path,writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            writer(f); f.flush(); os.fsync(f.fileno())
        os.replace(name,path); ep.sync_dir(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def completed(folder,manifest,identity,outputs,a):
    p=folder/manifest
    if p.exists() and not a.overwrite:
        m=read(p)
        require(all(m.get(k)==v for k,v in identity.items()),f'{folder}: inputs/settings changed; overwrite required')
        if m.get('status')=='complete':
            require(m.get('output_sha256')==hashes(folder,outputs),f'{folder}: checksum mismatch')
            return m
    require(not a.verify_only,f'{folder}: no complete output to verify')
    return None


def questions(dataset,a,corpus_sha=None):
    folder=a.data_dir/dataset; m=read(folder/'dataset_manifest.json'); p=folder/'questions.jsonl'
    h=sha(p); require(m.get('schema_version')=='1.0' and m.get('dataset')==dataset and m['output_sha256']['questions.jsonl']==h,'Benchmark question checksum mismatch')
    if corpus_sha is not None: require(m['output_sha256']['corpus.jsonl']==corpus_sha,'Benchmark corpus mismatch')
    q=rows(p); ids=[r['question_id'] for r in q]
    require(len(ids)==len(set(ids)) and all(isinstance(r['question'],str) and r['question'].strip() for r in q),'Invalid benchmark questions')
    require(len(q)==m['observed_counts']['questions'],'Benchmark count mismatch')
    return q,h


def evaluation_rows(dataset,a,method):
    folder=a.artifacts_dir/dataset/'retrieval'/method
    m=read(folder/'retrieval_manifest.json'); require(m.get('status')=='complete' and m.get('dataset')==dataset and m.get('method')==method,'Incomplete retrieval')
    require(m.get('output_sha256')==hashes(folder,('retrieved_passages.jsonl','retrieval_stats.json')),'Retrieval checksum mismatch')
    q,h=questions(dataset,a,m['corpus_sha256']); require(h==m['questions_sha256'],'Stale retrieval questions')
    corpus=a.data_dir/dataset/'corpus.jsonl'; require(sha(corpus)==m['corpus_sha256'],'Stale retrieval corpus')
    ordered_ids=[r['passage_id'] for r in rows(corpus)]; pids=set(ordered_ids); r=rows(folder/'retrieved_passages.jsonl')
    require(len(r)==len(q),'Retrieval coverage mismatch')
    for x,y in zip(q,r):
        ids=[v['passage_id'] for v in y['passages']]
        require(x['question_id']==y['question_id'] and x['question']==y['question'] and len(ids)==len(set(ids))
                and set(ids)<=pids and len(ids)<=m['settings']['top_k']
                and all(type(v['passage_index']) is int and 0<=v['passage_index']<len(ordered_ids)
                        and ordered_ids[v['passage_index']]==v['passage_id'] and math.isfinite(v['score']) for v in y['passages']), 'Invalid retrieval record')
    return q,r,m,sha(folder/'retrieval_manifest.json')
