#!/usr/bin/env python3
"""SAGE Step 6.3: exact local source recoverability, CPU only.

Appendix E.2 requires local recoverability but does not give a rank cutoff.
The approved reproduction uses local Src@5 independently for each query-node
pair. It does not mine negatives, compute LSD, or read benchmark queries.
"""
from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
from filelock import FileLock, Timeout
from threadpoolctl import threadpool_limits
import encode_passages as ep
import encode_node_summaries as ne
import build_semantic_index as si
import generate_node_summaries as ns
import validate_atomic_queries as va
import encode_atomic_queries as eq

LOG=logging.getLogger(__name__)
SCHEMA='sage-local-query-filtering-1.0'
RANKS='local_query_ranks.jsonl'
FILTERED='filtered_queries.jsonl'
NODE_QUERIES='node_queries.jsonl'
CONFIG='filtering_config.json'
STATS='filtering_stats.json'
MANIFEST='filtering_manifest.json'
OUTPUTS=(RANKS,FILTERED,NODE_QUERIES,CONFIG,STATS)


def load_index(dataset,args,out):
    """Validate the exact Step 4 manifest, upstream identity and vector files."""
    upstream=ne.load_upstream(dataset,args)
    _,config,node_hashes,_=ne.verify_node_encoding(upstream,out)
    state=ep.read_json(out/ne.INDEX_MANIFEST); stats=si.make_stats(upstream)
    n,k=len(upstream.passage_ids),len(upstream.nodes)
    refs={key:si.relative_ref(path,out,upstream.identity['file_sha256'][key]) for key,path in upstream.files.items()}
    for key,name in (('node_embeddings',ne.VECTOR),('node_ids',ne.IDS),('node_encoding_config',ne.CONFIG)):
        refs[key]=si.relative_ref(out/name,out,node_hashes[name])
    refs['node_encoding_manifest']=si.relative_ref(out/ne.MANIFEST,out,ep.sha256_file(out/ne.MANIFEST))
    va.require(state.get('schema_version')==si.SCHEMA and state.get('dataset')==dataset and state.get('status')=='complete'
        and state.get('index_depth')==2 and state.get('num_passages')==n and state.get('num_nodes')==k
        and state.get('embedding_dimension')==ep.DIM and state.get('total_indexed_vectors')==n+k
        and state.get('total_memberships')==stats['total_memberships'] and state.get('files')==refs
        and state.get('encoder',{}).get('model_revision')==config['settings']['model_revision']
        and state.get('membership',{}).get('posterior_used_as_retrieval_weight') is False
        and state.get('index_stats')==si.relative_ref(out/ne.INDEX_STATS,out,ep.sha256_file(out/ne.INDEX_STATS))
        and ep.read_json(out/ne.INDEX_STATS)==stats,'Step 4 index incomplete, stale or corrupt')
    return upstream,{'index_manifest_sha256':ep.sha256_file(out/ne.INDEX_MANIFEST),
                     'index_file_references':refs,'index_stats_sha256':ep.sha256_file(out/ne.INDEX_STATS)}


def settings(args):
    return {'local_recoverability_top_k':args.local_top_k,'scope':'query_node_pair',
            'score':'cosine_of_l2_normalized_pooled_vectors','tie_break':'ascending_passage_index',
            'rank_cutoff':'min(local_top_k,node_size)','query_instruction':eq.INSTRUCTION,
            'hard_negative_mining':False,'lsd_computed':False,'benchmark_queries_read':False,
            'score_dtype':'float32','rank_batch_size':args.rank_batch_size,'cpu_threads':args.cpu_threads,
            'numpy_version':np.__version__,'note':'Local Src@5 and pair-level filtering are approved reproduction choices, not explicit paper thresholds.'}


def rank_local(queries,qvec,pvec,passage_ids,nodes,top_k,batch_size=256):
    """Compute all query-node ranks, retaining source ranks even when rejected.

    The source is ranked against *all* node members including itself. No
    duplicate/answerability negative filtering is applied at this stage.
    Ties in FP32 scores are resolved by ascending global passage row index.
    """
    pindex={pid:i for i,pid in enumerate(passage_ids)}
    by_source=defaultdict(list)
    for qi,q in enumerate(queries): by_source[pindex[q['source_passage_id']]].append(qi)
    ranks=[]; node_rows=[]; kept_nodes=defaultdict(list); covered=set()
    for node in nodes:
        nid=node['node_id']; indices=np.asarray(node['passage_indices'],dtype=np.int64)
        va.require(len(indices)>0 and len(set(indices.tolist()))==len(indices),'Empty or duplicate node members')
        va.require([passage_ids[i] for i in indices]==node['passage_ids'],'Node member row mismatch')
        qindices=sorted(qi for pi in indices for qi in by_source[int(pi)])
        local_pos={int(pi):i for i,pi in enumerate(indices)}
        cutoff=min(top_k,len(indices)); accepted=[]
        # Matrix access is bounded by node size, and query scoring is batched.
        # These are transient arrays; no duplicate passage vectors are saved.
        docs=np.ascontiguousarray(pvec[indices],dtype=np.float32)
        for start in range(0,len(qindices),batch_size):
            batch=qindices[start:start+batch_size]
            scores=np.asarray(qvec[batch]@docs.T,dtype=np.float32)
            va.require(np.isfinite(scores).all(),'Nonfinite local similarity')
            for row,qi in enumerate(batch):
                q=queries[qi]; pi=pindex[q['source_passage_id']]; pos=local_pos[pi]; s=scores[row,pos]
                rank=1+int(np.count_nonzero((scores[row]>s)|((scores[row]==s)&(indices<pi))))
                keep=rank<=cutoff; covered.add(qi)
                record={'node_id':nid,'query_id':q['query_id'],'source_passage_id':q['source_passage_id'],
                        'query_index':qi,'source_passage_index':pi,'source_rank':rank,'source_score':float(s),
                        'node_size':len(indices),'rank_cutoff':cutoff,'recoverable':bool(keep)}
                ranks.append(record)
                if keep:
                    accepted.append({key:record[key] for key in ('query_id','source_passage_id','query_index',
                                      'source_passage_index','source_rank','source_score')})
                    kept_nodes[qi].append(nid)
        node_rows.append({'node_id':nid,'component_index':node['component_index'],'num_candidate_queries':len(qindices),
                          'num_queries':len(accepted),'queries':accepted})
    va.require(covered==set(range(len(queries))),'A validated query source has no semantic node')
    filtered=[{'query_id':q['query_id'],'question':q['question'],'source_passage_id':q['source_passage_id'],
               'source_passage_index':pindex[q['source_passage_id']],'query_index':i,
               'retained_node_ids':kept_nodes[i],'num_retained_nodes':len(kept_nodes[i])}
              for i,q in enumerate(queries) if kept_nodes.get(i)]
    return ranks,filtered,node_rows


def make_stats(dataset,n,queries,ranks,filtered,nodes,validation_stats):
    def rank_stats(rows):
        return {'num_query_node_pairs':len(rows),**{f'src_at_{k}':va.ratio(sum(r['source_rank']<=k for r in rows),len(rows)) for k in (1,2,5)}}
    kept=[r for r in ranks if r['recoverable']]
    by_passage=defaultdict(int)
    for r in filtered: by_passage[r['source_passage_id']]+=1
    return {'dataset':dataset,'num_passages':n,'num_nodes':len(nodes),'num_semantically_valid_queries':len(queries),
        'num_retained_unique_queries':len(filtered),'num_removed_unique_queries':len(queries)-len(filtered),
        'num_query_node_pairs':len(ranks),'num_retained_query_node_pairs':len(kept),
        'num_removed_query_node_pairs':len(ranks)-len(kept),
        'local_recoverability_pair_rate':va.ratio(len(kept),len(ranks)),
        'local_recoverability_unique_query_rate':va.ratio(len(filtered),len(queries)),
        'rank_statistics_before_local_filter':rank_stats(ranks),'rank_statistics_after_local_filter':rank_stats(kept),
        'rank_statistics_denominator':'query-node pairs, not benchmark questions; ties broken by passage row index',
        'kept_queries_per_passage':len(filtered)/n,'zero_retained_query_passages':n-len(by_passage),
        'nodes_with_zero_retained_queries':sum(not r['queries'] for r in nodes),
        'query_count_per_node':{'min':min((r['num_queries'] for r in nodes),default=0),
            'max':max((r['num_queries'] for r in nodes),default=0),
            'mean':va.ratio(len(kept),len(nodes))},
        'semantic_validation':{key:validation_stats[key] for key in ('num_candidates','llm_judged_candidates',
            'valid_rate_among_llm_judged','valid_rate_all_candidates_lower_bound','valid_unknown_candidates',
            'flag_pass_counts_among_llm_judged')},
        'paper_table9_reference_five_dataset_average':{'valid':0.935,'src_at_1':0.784,'kept_queries_per_passage':2.61,'deficit_rate':0.368},
        'paper_comparison_note':'Judge coverage and rank aggregation may differ from paper; no target matching. Deficit rate is computed in Step 8.',
        'deficit_rate':None,'benchmark_queries_read':False,'hard_negative_mining':False,'lsd_computed':False}


def run_dataset(dataset,args):
    # Lock ordering is shared with Steps 4, 6.1 and 6.2: atomic queries,
    # validation, passage encoding, GMM, summaries, index, query encoding.
    with va.locked(dataset,args) as base, ne.locked_dataset(dataset,args) as idx:
        qfolder=base/'query_embeddings'; va.require(qfolder.is_dir(),'Missing Step 6.2 directory')
        out=base/'query_filtering'; out.mkdir(parents=True,exist_ok=True)
        with FileLock(str(qfolder/'.query_encoding.lock'),timeout=0), FileLock(str(out/'.filtering.lock'),timeout=0):
            inputs=eq.load_inputs(dataset,args); texts,_,_,_=inputs
            queries,qvec,qidentity=eq.verify_encoding(dataset,args,inputs)
            index,iidentity=load_index(dataset,args,idx)
            va.require(list(texts)==index.passage_ids and qidentity['corpus_sha256']==index.identity['file_sha256']['corpus'], 'Query corpus and index differ')
            va.require(qidentity['passage_encoding_manifest_sha256']==index.identity['file_sha256']['passage_encoding_manifest'], 'Query and index passage encoder provenance differ')
            cfg=settings(args); identity={'schema_version':SCHEMA,'dataset':dataset,'input':{**qidentity,**iidentity},'settings':cfg}
            mp=out/MANIFEST
            if mp.exists() and not args.overwrite:
                state=ep.read_json(mp)
                va.require(all(state.get(k)==v for k,v in identity.items()) and state.get('status')=='complete', 'Filtering inputs/settings changed; explicit overwrite required')
                va.require(state.get('output_sha256')==ne.file_hashes(out,OUTPUTS),'Filtering output checksum mismatch')
                LOG.info('%s: verified and reused local filtering',dataset); return
            va.require(not args.verify_only,'No complete filtering manifest to verify')
            pvec=ep.open_vectors(index.files['passage_embeddings'],len(index.passage_ids),'r')
            with threadpool_limits(limits=args.cpu_threads):
                ranks,filtered,nodes=rank_local(queries,qvec,pvec,index.passage_ids,index.nodes,args.local_top_k,args.rank_batch_size)
            validation_stats=ns.read_json(base/'query_validation'/va.STATS)
            stats=make_stats(dataset,len(texts),queries,ranks,filtered,nodes,validation_stats)
            # Check the exact consumed artifacts again before publishing.
            ne.verify_unchanged(index)
            va.require(ep.sha256_file(idx/ne.INDEX_MANIFEST)==iidentity['index_manifest_sha256']
                and ep.sha256_file(qfolder/eq.MANIFEST)==qidentity['query_encoding_manifest_sha256']
                and ne.file_hashes(qfolder,eq.OUTPUTS)==qidentity['query_encoding_output_sha256']
                and ep.sha256_file(base/'query_validation'/va.MANIFEST)==qidentity['validation_manifest_sha256']
                and ep.sha256_file(base/'atomic_queries'/'atomic_query_manifest.json')==qidentity['atomic_query_manifest_sha256'], 'Upstream changed during filtering')
            mp.unlink(missing_ok=True); ep.sync_dir(out)
            ns.atomic_jsonl(out/RANKS,ranks); ns.atomic_jsonl(out/FILTERED,filtered); ns.atomic_jsonl(out/NODE_QUERIES,nodes)
            ep.atomic_json(out/CONFIG,cfg); ep.atomic_json(out/STATS,stats)
            ep.atomic_json(mp,{**identity,'status':'complete','num_passages':len(texts),'num_nodes':len(nodes),
                'num_semantically_valid_queries':len(queries),'num_retained_unique_queries':len(filtered),
                'num_retained_query_node_pairs':stats['num_retained_query_node_pairs'],
                'output_sha256':ne.file_hashes(out,OUTPUTS),'validation':{'all_query_node_ranks_recorded':True,
                    'source_passage_in_node':True,'query_indices_match_embedding_rows':True,
                    'benchmark_queries_read':False,'hard_negative_mining':False,'lsd_computed':False}})
            LOG.info('%s: retained %d/%d unique queries, %d/%d query-node pairs',dataset,len(filtered),len(queries),len([r for r in ranks if r['recoverable']]),len(ranks))


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=[*ep.DATASETS,'all'],default='all')
    p.add_argument('--data-dir',type=Path,default=ep.PROJECT_ROOT/'datasets')
    p.add_argument('--artifacts-dir',type=Path,default=ep.PROJECT_ROOT/'artifacts')
    p.add_argument('--local-top-k',type=int,default=5)
    p.add_argument('--rank-batch-size',type=int,default=256)
    p.add_argument('--cpu-threads',type=int,default=8)
    p.add_argument('--allow-count-mismatch',action='store_true')
    p.add_argument('--overwrite',action='store_true'); p.add_argument('--verify-only',action='store_true')
    a=p.parse_args(argv)
    if min(a.local_top_k,a.rank_batch_size,a.cpu_threads)<1 or (a.overwrite and a.verify_only): p.error('Invalid rank settings or mutually exclusive flags')
    return a


def main():
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s'); args=parse_args(); ok=True
    try:
        for dataset in (ep.DATASETS if args.dataset=='all' else [args.dataset]):
            try: run_dataset(dataset,args)
            except (ValueError,OSError,Timeout,ep.EncodingError) as e: LOG.error('%s: %s',dataset,e); ok=False
    except KeyboardInterrupt: return 130
    return 0 if ok else 1

if __name__=='__main__': sys.exit(main())
