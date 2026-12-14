#!/usr/bin/env python3
"""SAGE Step 6.2: frozen NV-Embed-v2 pooled query embeddings.

The retrieval instruction is an approved reproduction setting, not quoted
from the paper. Token-level ACS conditioning is deliberately deferred to
Step 9. Requires the earlier released scripts in the same directory.
"""
from __future__ import annotations
import argparse
import hashlib
import logging
import os
import sys
from pathlib import Path

from filelock import Timeout
import encode_passages as ep
import encode_node_summaries as ne
import validate_atomic_queries as va
import generate_node_summaries as ns

LOG=logging.getLogger(__name__)
SCHEMA='sage-query-encoding-1.0'
INSTRUCTION='Instruct: Given a question, retrieve passages that answer the question\nQuery: '
VECTOR='query_embeddings.npy'
PARTIAL='query_embeddings.partial.npy'
IDS='query_ids.json'
CONFIG='query_encoding_config.json'
MANIFEST='query_encoding_manifest.json'
OUTPUTS=(VECTOR,IDS,CONFIG)


def load_passage_encoding(dataset,args,texts,corpus_sha):
    folder=args.artifacts_dir/dataset/'passage_embeddings'
    state=ep.read_json(folder/ep.MANIFEST_FILE); cfg=ep.read_json(folder/ep.CONFIG_FILE)
    ne.validate_passage_config(cfg)
    n=len(texts)
    va.require(state.get('schema_version')==ep.SCHEMA_VERSION and state.get('dataset')==dataset
        and state.get('status')=='complete' and state.get('corpus_sha256')==corpus_sha
        and state.get('encoding_config')==cfg and state.get('embedding_shape')==[n,ep.DIM]
        and state.get('completed_rows')==n==state.get('num_passages')
        and ep.read_json(folder/ep.IDS_FILE)==list(texts),'Step 1 incomplete or inconsistent with corpus')
    observed=ne.file_hashes(folder,(ep.VECTOR_FILE,ep.IDS_FILE,ep.CONFIG_FILE))
    va.require(state.get('output_sha256')==observed,'Step 1 checksum mismatch')
    h,_=ep.check_prefix(folder/ep.VECTOR_FILE,n,n)
    va.require(h.hexdigest()==state.get('committed_vector_sha256'),'Step 1 committed vector checksum mismatch')
    return cfg,{'passage_encoding_manifest_sha256':ep.sha256_file(folder/ep.MANIFEST_FILE),
                'passage_encoding_output_sha256':observed}


def load_inputs(dataset,args):
    texts,queries,validation=va.load_validated(dataset,args)
    pc,pid=load_passage_encoding(dataset,args,texts,validation['corpus_sha256'])
    ids=[q['query_id'] for q in queries]
    va.require(len(ids)==len(set(ids)) and all(q['source_passage_id'] in texts for q in queries),'Invalid validated query IDs')
    return texts,queries,pc,{**validation,**pid}


def settings_for(pc,batch_size):
    keys=('model_id','model_revision','remote_code_revision','encoding_interface','pooling',
          'embedding_dimension','normalization','normalization_atol','model_frozen',
          'dimensionality_reduction','max_length','inference_dtype','storage_dtype','device_type')
    return {**{k:pc[k] for k in keys},'query_instruction':INSTRUCTION,'input_field':'question',
            'batch_size':batch_size,'representation':'pooled','token_level_representation_saved':False}


class QueryEncoder(ep.NativeEncoder):
    """Same model loading as Step 1, but pass the retrieval query instruction.

    NativeEncoder.__call__ hardcodes empty content instruction; override it
    explicitly rather than prepending text and using content pooling.
    """
    def __init__(self,args):
        super().__init__(args)
        self.config.pop('passage_instruction')
        self.config.update(query_instruction=INSTRUCTION,input_field='question',
                           representation='pooled',token_level_representation_saved=False)

    def __call__(self,texts):
        if self.model is None:
            from transformers import AutoModel
            LOG.info('Loading %s at revision %s',ep.MODEL_ID,self.args.revision)
            model=AutoModel.from_pretrained(ep.MODEL_ID,revision=self.args.revision.lower(),
                code_revision=self.args.revision.lower(),trust_remote_code=True,torch_dtype=self.dtype,
                cache_dir=str(self.args.model_cache_dir) if self.args.model_cache_dir else None,
                local_files_only=self.args.local_files_only)
            self.model=model.to(self.device).eval(); self.model.requires_grad_(False)
        with self.torch.cuda.device(self.device),self.torch.inference_mode():
            return self.model.encode(texts,instruction=INSTRUCTION,max_length=self.args.max_length,batch_size=len(texts))


def create_encoder(args,settings):
    return QueryEncoder(argparse.Namespace(device=args.device,dtype=settings['inference_dtype'],
        revision=settings['model_revision'],batch_size=settings['batch_size'],max_length=settings['max_length'],
        model_cache_dir=args.model_cache_dir,local_files_only=args.local_files_only))


def runtime(encoder,settings):
    cfg=encoder.config
    va.require(all(cfg.get(k)==v for k,v in settings.items()),'Query encoder runtime differs from Step 1-derived settings')
    return cfg


def verify_config(cfg,pc,n):
    s=cfg.get('settings',{}); b=s.get('batch_size')
    va.require(cfg.get('schema_version')==SCHEMA and type(b) is int and b>0 and s==settings_for(pc,b), 'Query encoder settings mismatch')
    r=cfg.get('native_encoder_runtime')
    va.require((n==0 and r is None) or (n>0 and isinstance(r,dict) and all(r.get(k)==v for k,v in s.items())), 'Query encoder runtime mismatch')
    return s


def verify_encoding(dataset,args,inputs=None):
    """CPU-only verification; returns validated rows, query matrix, identity."""
    texts,queries,pc,upstream=inputs if inputs is not None else load_inputs(dataset,args)
    out=args.artifacts_dir/dataset/'query_embeddings'; n=len(queries)
    state=ep.read_json(out/MANIFEST); cfg=ep.read_json(out/CONFIG); s=verify_config(cfg,pc,n)
    va.require(state.get('schema_version')==SCHEMA and state.get('dataset')==dataset and state.get('status')=='complete'
        and state.get('input')==upstream and state.get('settings')==s and state.get('encoding_config')==cfg
        and state.get('embedding_shape')==[n,ep.DIM] and state.get('completed_rows')==n
        and ep.read_json(out/IDS)==[q['query_id'] for q in queries] and not (out/PARTIAL).exists(), 'Query encoding incomplete or stale')
    observed=ne.file_hashes(out,OUTPUTS)
    va.require(state.get('output_sha256')==observed,'Query encoding output checksum mismatch')
    h,_=ep.check_prefix(out/VECTOR,n,n)
    va.require(h.hexdigest()==state.get('committed_vector_sha256'),'Committed query vector checksum mismatch')
    return queries,ep.open_vectors(out/VECTOR,n,'r'),{**upstream,
        'query_encoding_manifest_sha256':ep.sha256_file(out/MANIFEST),'query_encoding_output_sha256':observed}


def run_dataset(dataset,args,encoder_factory=create_encoder):
    with va.locked(dataset,args,extra=(('passage_embeddings','.encoding.lock'),('query_embeddings','.query_encoding.lock'))) as base:
        inputs=load_inputs(dataset,args); texts,queries,pc,upstream=inputs; n=len(queries)
        settings=settings_for(pc,args.batch_size); out=base/'query_embeddings'
        identity={'schema_version':SCHEMA,'dataset':dataset,'input':upstream,'settings':settings,'embedding_shape':[n,ep.DIM]}
        mp,final,partial=out/MANIFEST,out/VECTOR,out/PARTIAL
        if args.overwrite:
            for name in (MANIFEST,PARTIAL,*OUTPUTS): (out/name).unlink(missing_ok=True)
            ep.sync_dir(out)
        state=ep.read_json(mp) if mp.exists() else None
        if state is not None:
            va.require(all(state.get(k)==v for k,v in identity.items()) and state.get('status') in ('complete','in_progress'), 'Query encoding input/settings changed; explicit overwrite required')
            if state['status']=='complete':
                verify_encoding(dataset,args,inputs); LOG.info('%s: reused %d query vectors',dataset,n); return
        else: va.require(not any((out/name).exists() for name in (PARTIAL,*OUTPUTS)), 'Orphaned query encoding files; explicit overwrite required')
        va.require(not args.verify_only,'No complete query encoding to verify')
        encoder=None
        if state is None:
            if n: encoder=encoder_factory(args,settings)
            cfg={'schema_version':SCHEMA,'settings':settings,'native_encoder_runtime':runtime(encoder,settings) if n else None,
                 'note':'Query instruction is a reproduction choice. Token-level ACS states are not stored here.'}
            state={**identity,'encoding_config':cfg,'status':'in_progress','completed_rows':0,
                   'committed_vector_sha256':hashlib.sha256().hexdigest()}
            ep.atomic_json(mp,state)
        else:
            cfg=state.get('encoding_config',{}); verify_config(cfg,pc,n)
        done=state.get('completed_rows'); va.require(type(done) is int and 0<=done<=n,'Invalid committed row count')
        if done==0 and not final.exists():
            ep.atomic_json(out/IDS,[q['query_id'] for q in queries]); ep.atomic_json(out/CONFIG,cfg)
            ep.initialize_vectors(partial,n)
        else:
            va.require(ep.read_json(out/IDS)==[q['query_id'] for q in queries] and ep.read_json(out/CONFIG)==cfg,'Query ID mapping/config changed')
        va.require(not (final.exists() and partial.exists()) and (not final.exists() or done==n),'Unexpected final/partial matrix state')
        current=final if final.exists() else partial
        h,_=ep.check_prefix(current,n,done)
        va.require(h.hexdigest()==state.get('committed_vector_sha256'),'Committed query vector checksum mismatch')
        if done<n:
            if encoder is None: encoder=encoder_factory(args,settings)
            va.require(runtime(encoder,settings)==cfg['native_encoder_runtime'],'Resume encoder runtime changed; explicit overwrite required')
            arr=ep.open_vectors(partial,n,'r+')
            try:
                for start in range(done,n,args.batch_size):
                    stop=min(n,start+args.batch_size)
                    block=ep.normalize_batch(encoder([q['question'] for q in queries[start:stop]]),stop-start)
                    arr[start:stop]=block; arr.flush(); ep.sync_file(partial)
                    h.update(block.tobytes(order='C')); state.update(completed_rows=stop,committed_vector_sha256=h.hexdigest())
                    ep.atomic_json(mp,state)
                    if stop==n or start//args.batch_size%50==0: LOG.info('%s: %d/%d query vectors committed',dataset,stop,n)
            finally: del arr
        current=final if final.exists() else partial
        h,error=ep.check_prefix(current,n,n)
        va.require(h.hexdigest()==state['committed_vector_sha256'],'Final query matrix checksum mismatch')
        va.require(load_inputs(dataset,args)[3]==upstream,'Upstream changed during encoding')
        if current==partial: os.replace(partial,final); ep.sync_dir(out)
        state.update(status='complete',output_sha256=ne.file_hashes(out,OUTPUTS),validation={
            'unique_query_ids':True,'all_semantically_valid_queries_encoded':True,'l2_normalized':True,
            'max_absolute_norm_error':error,'benchmark_queries_read':False,'token_level_representation_saved':False})
        ep.atomic_json(mp,state); LOG.info('%s: complete query matrix (%d,%d)',dataset,n,ep.DIM)


def parse_args(argv=None): return ne.parse_args(argv)


def main():
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s'); args=parse_args(); ok=True
    try:
        for dataset in (ep.DATASETS if args.dataset=='all' else [args.dataset]):
            try: run_dataset(dataset,args)
            except (ValueError,OSError,Timeout,ep.EncodingError) as e: LOG.error('%s: %s',dataset,e); ok=False
    except KeyboardInterrupt: return 130
    return 0 if ok else 1

if __name__=='__main__': sys.exit(main())
