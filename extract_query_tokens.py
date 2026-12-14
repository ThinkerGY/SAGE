#!/usr/bin/env python3
"""Step 9.1: cache final pre-pooling token states for selected ACS queries.
One file per unique query index; restart-safe, no new LLM calls or labels.
The paper specifies token-level representations but not exact layer/token policy.
"""
import logging
import numpy as np
from filelock import FileLock
import sage_runtime as rt

MANIFEST='token_manifest.json'
SCHEMA='sage-acs-query-tokens-1.0'

def identity(dataset,u):
    indices=sorted({p['query_index'] for p in u.pairs})
    return {'schema_version':SCHEMA,'dataset':dataset,'input':u.identity,
            'settings':{**rt.query_settings(u.pc),'layer':'embedding_model.last_hidden_state_before_pooling',
                        'token_policy':'native_single_query_attended_tokens_including_instruction_and_special_tokens',
                        'storage_dtype':'float32','benchmark_queries_read':False},
            'query_indices':indices}

def token_path(folder,qi): return folder/'tokens'/f'{qi:08d}.npy'

def validate_token(folder,qi,entry,u):
    p=token_path(folder,qi)
    rt.require(entry['query_id']==u.queries[qi]['query_id'] and rt.sha(p)==entry['sha256'],'Token cache mismatch')
    x=np.load(p,allow_pickle=False,mmap_mode='r')
    rt.require(x.dtype==np.float32 and x.ndim==2 and x.shape[1]==rt.ep.DIM and x.shape[0]>0
               and list(x.shape)==entry['shape'] and np.isfinite(x).all(),'Invalid token array')
    return x

def load_cache(dataset,u):
    folder=u.base/'acs_query_tokens'; m=rt.read(folder/MANIFEST); ident=identity(dataset,u)
    rt.require(m.get('status')=='complete' and all(m.get(k)==v for k,v in ident.items()),'Token cache stale or incomplete')
    rt.require(set(m['entries'])=={str(i) for i in ident['query_indices']},'Token cache coverage mismatch')
    for i in ident['query_indices']: validate_token(folder,i,m['entries'][str(i)],u)
    return folder,m

def run(dataset,a):
    with rt.offline(dataset,a) as u:
        folder=u.base/'acs_query_tokens'; folder.mkdir(parents=True,exist_ok=True)
        with FileLock(str(folder/'.tokens.lock'),timeout=0):
            ident=identity(dataset,u); mp=folder/MANIFEST
            if mp.exists() and not a.overwrite:
                m=rt.read(mp); rt.require(all(m.get(k)==v for k,v in ident.items()),'Token settings changed; overwrite required')
                if m['status']=='complete': load_cache(dataset,u); return
                entries=m['entries']
            else: entries={}
            rt.require(not a.verify_only,'Token cache not complete')
            rt.require(set(entries)<={str(i) for i in ident['query_indices']},'Unexpected cached query')
            for i,e in entries.items(): validate_token(folder,int(i),e,u)
            rt.write(mp,{**ident,'status':'in_progress','entries':entries})
            encoder=None
            for i in ident['query_indices']:
                if str(i) in entries: continue
                if encoder is None: encoder=rt.FrozenQueryEncoder(a,u.pc)
                pooled,x=encoder.encode(u.queries[i]['question'],True)
                similarity=float(pooled@u.qvec[i]); rt.require(similarity>=.995,'Native pooled encoding differs from Step 6; check encoder')
                p=token_path(folder,i); rt.atomic_binary(p,lambda f:np.save(f,x,allow_pickle=False))
                entries[str(i)]={'query_id':u.queries[i]['query_id'],'shape':list(x.shape),'sha256':rt.sha(p),'pooled_consistency_cosine':similarity}
                rt.write(mp,{**ident,'status':'in_progress','entries':entries})
                if len(entries)%100==0: logging.info('%s: %d/%d queries cached',dataset,len(entries),len(ident['query_indices']))
            rt.write(mp,{**ident,'status':'complete','entries':entries})
            load_cache(dataset,u)

def main():
    logging.basicConfig(level=logging.INFO); a=rt.parser(__doc__,gpu=True).parse_args()
    for d in rt.datasets(a): run(d,a)
if __name__=='__main__': main()
