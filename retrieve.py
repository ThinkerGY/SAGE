#!/usr/bin/env python3
"""Step 10: online SAGE retrieval, Algorithm 2 and Eq. 7.
Methods: sage (full), two_layer_cosine (no ACS), nv_embed_v2 (flat baseline).
Default B=5, k=5, epsilon=1e-8 (paper only says small constant).
Benchmark question text is used only here, after offline calibration.
"""
import logging
import math
import time
from contextlib import ExitStack, contextmanager
import numpy as np
from filelock import FileLock
import sage_runtime as rt

METHODS=('sage','two_layer_cosine','nv_embed_v2')
OUTPUTS=('retrieved_passages.jsonl','retrieval_stats.json')
MANIFEST='retrieval_manifest.json'


def order(scores,indices,k):
    scores=np.asarray(scores); indices=np.asarray(indices,dtype=np.int64)
    rt.require(scores.ndim==1 and scores.shape==indices.shape and np.isfinite(scores).all(),'Invalid scores')
    return np.lexsort((indices,-scores))[:k]


def minmax(scores,eps):
    s=np.asarray(scores,dtype=np.float64)
    rt.require(s.ndim==1 and s.size>0 and np.isfinite(s).all(),'Invalid local scores')
    return (s-s.min())/(s.max()-s.min()+eps)


def rank_query(q,pvec,nvec,nodes,selected,acs_score,method,b,k,eps):
    if method=='nv_embed_v2':
        s=pvec@q; ii=np.arange(len(pvec)); rank=order(s,ii,k)
        return [],[(int(i),float(s[i])) for i in rank],0
    nscores=nvec@q; chosen=order(nscores,np.arange(len(nodes)),b); merged={}; activated=0
    for ci in chosen:
        node=nodes[int(ci)]; ii=np.asarray(node['passage_indices'],dtype=np.int64)
        if method=='sage' and node['node_id'] in selected:
            s=acs_score(int(ci),pvec[ii]); activated+=1
        else: s=pvec[ii]@q
        for pi,score in zip(ii,minmax(s,eps),strict=True):
            pi=int(pi); merged[pi]=max(merged.get(pi,-math.inf),float(score))
    ii=np.asarray(list(merged),dtype=np.int64); s=np.asarray([merged[i] for i in ii]); rank=order(s,ii,k)
    return [nodes[int(i)]['node_id'] for i in chosen],[(int(ii[i]),float(s[i])) for i in rank],activated


@contextmanager
def load_context(dataset,a):
    if a.method=='sage':
        with rt.offline(dataset,a) as u:
            out=u.base/'acs'; rt.require(out.is_dir(),'Missing ACS checkpoint')
            with FileLock(str(out/'.acs.lock'),timeout=0):
                import train_acs as train
                import extract_query_tokens as tok
                m=rt.read(out/train.MANIFEST)
                rt.require(m.get('status')=='complete' and m.get('schema_version')==train.SCHEMA and m.get('dataset')==dataset
                           and all(m.get('input',{}).get(k)==v for k,v in u.identity.items())
                           and m.get('selected_node_ids')==u.selection['selected_node_ids']
                           and m.get('num_triplets')==u.selection['selected_training_triplets']
                           and m.get('output_sha256')==rt.hashes(out,train.OUTPUTS)
                           and m.get('settings')==rt.read(out/'acs_config.json'),'ACS checkpoint stale or corrupt')
                yield u.index,u.idx,u.pc,set(u.selection['selected_node_ids']),out/'acs_model.pt', {**u.identity,'acs_manifest_sha256':rt.sha(out/train.MANIFEST)}
    else:
        with rt.ne.locked_dataset(dataset,a) as idx:
            index,ident=rt.fq.load_index(dataset,a,idx)
            yield index,idx,index.passage_config,set(),None,ident


def run(dataset,a):
    with load_context(dataset,a) as (index,idx,pc,selected,checkpoint,upstream):
        base=a.artifacts_dir/dataset; out=base/'retrieval'/a.method; out.mkdir(parents=True,exist_ok=True)
        with FileLock(str(out/'.retrieval.lock'),timeout=0):
            corpus_sha=index.identity['file_sha256']['corpus']; benchmark,qhash=rt.questions(dataset,a,corpus_sha)
            # Discard answer and supporting-passage labels before any scoring.
            questions=[{'question_id':q['question_id'],'question':q['question']} for q in benchmark]; del benchmark
            cfg={'method':a.method,'node_budget':a.node_budget,'top_k':a.top_k,'minmax_epsilon':a.epsilon,
                 'encoder':rt.query_settings(pc),'score_fusion':'per_node_minmax_then_passage_id_max' if a.method!='nv_embed_v2' else 'raw_cosine',
                 'tie_break':'ascending_index','uses_gold_labels':False,'retrieval_only_latency_includes_query_encoding':True}
            ident={'schema_version':'sage-online-retrieval-1.0','dataset':dataset,'method':a.method,'input':upstream,
                   'corpus_sha256':corpus_sha,'questions_sha256':qhash,'settings':cfg,'num_questions':len(questions)}
            if rt.completed(out,MANIFEST,ident,OUTPUTS,a): return
            mp=out/MANIFEST; journal=out/'retrieved_passages.jsonl'
            if a.overwrite or not mp.exists():
                rt.write_rows(journal,[]); rt.write(mp,{**ident,'status':'in_progress'})
            # Atomic per-query publication; an interrupted query is rerun.
            done=rt.rows(journal); rt.require(len(done)<=len(questions),'Extra retrieval records')
            for x,y in zip(questions,done): rt.require(all(y.get(k)==v for k,v in x.items()),'Stale retrieval journal')
            encoder=rt.FrozenQueryEncoder(a,pc) if len(done)<len(questions) else None
            pvec=rt.ep.open_vectors(index.files['passage_embeddings'],len(index.passage_ids),'r')
            nvec=rt.ep.open_vectors(idx/rt.ne.VECTOR,len(index.nodes),'r')
            model=None
            if checkpoint is not None and encoder is not None:
                import torch
                from acs_model import ACS,ARCHITECTURE
                c=torch.load(checkpoint,map_location='cpu',weights_only=True)
                rt.require(c['architecture']==ARCHITECTURE and c['config']==rt.read(checkpoint.parent/'acs_config.json'),'ACS architecture/config mismatch')
                model=ACS(rt.ep.DIM,c['config']['layer_norm_eps']).to(a.device); model.load_state_dict(c['state_dict']); del c
                model.eval().requires_grad_(False)
            # Warm up the frozen encoder outside measured latency. The warmup
            # text is fixed, not a benchmark question, and never used to train.
            if encoder is not None: encoder.encode('What is a semantic index?',a.method=='sage')
            for x in questions[len(done):]:
                t=time.perf_counter(); q,tokens=encoder.encode(x['question'],a.method=='sage')
                def score(ci,docs):
                    import torch
                    with torch.inference_mode():
                        qt=torch.tensor(tokens,device=a.device,dtype=torch.float32)
                        node=torch.tensor(nvec[ci],device=a.device,dtype=torch.float32)
                        d=torch.tensor(docs,device=a.device,dtype=torch.float32)
                        return model(qt,node,d).float().cpu().numpy()
                routed,rank,activated=rank_query(q,pvec,nvec,index.nodes,selected,score,a.method,a.node_budget,a.top_k,a.epsilon)
                r={**x,'routed_node_ids':routed,'num_acs_nodes':activated,'passages':[{'passage_id':index.passage_ids[i],'passage_index':i,'score':s} for i,s in rank],
                   'retrieval_seconds':time.perf_counter()-t}
                done.append(r); rt.write_rows(journal,done)
            rt.require(rt.sha(a.data_dir/dataset/'questions.jsonl')==qhash,'Questions changed during retrieval')
            times=[r['retrieval_seconds'] for r in done]
            rt.write(out/'retrieval_stats.json',{'dataset':dataset,'method':a.method,'num_questions':len(done),
                      'mean_retrieval_seconds':float(np.mean(times)) if times else None,'median_retrieval_seconds':float(np.median(times)) if times else None,
                      'mean_acs_nodes':float(np.mean([r['num_acs_nodes'] for r in done])) if done else None,
                      'latency_excludes_model_loading_warmup_and_file_writes':True})
            rt.write(mp,{**ident,'status':'complete','output_sha256':rt.hashes(out,OUTPUTS)})

def main():
    logging.basicConfig(level=logging.INFO); p=rt.parser(__doc__,gpu=True)
    p.add_argument('--method',choices=METHODS,default='sage'); p.add_argument('--node-budget',type=int,default=5)
    p.add_argument('--top-k',type=int,default=5); p.add_argument('--epsilon',type=float,default=1e-8)
    a=p.parse_args(); rt.require(a.node_budget>0 and a.top_k>=5 and math.isfinite(a.epsilon) and a.epsilon>0,'Invalid retrieval parameters')
    for d in rt.datasets(a): run(d,a)
if __name__=='__main__': main()
