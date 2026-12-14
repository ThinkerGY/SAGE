#!/usr/bin/env python3
"""Step 11: strict macro passage Recall@2/5 (Appendix B.3).
NarrativeQA has no supporting-passage annotations and is not scored here.
"""
import logging
import math
from filelock import FileLock
import sage_runtime as rt
from retrieve import METHODS

PAPER={'nq':{'nv_embed_v2':[44.6,74.4],'sage':[46.2,77.2]},
       'popqa':{'nv_embed_v2':[44.5,50.0],'sage':[44.8,52.1]},
       'musique':{'nv_embed_v2':[51.8,68.7],'sage':[55.6,70.8]},
       '2wiki':{'nv_embed_v2':[66.1,75.5],'sage':[76.1,89.4]},
       'hotpotqa':{'nv_embed_v2':[83.1,93.0],'sage':[83.5,94.1]}}

def recall(ids,gold,k):
    g=set(gold); rt.require(bool(g),'Empty gold passage set')
    return len(set(ids[:k])&g)/len(g)

def run(dataset,a):
    if dataset=='narrativeqa': logging.info('NarrativeQA: no passage-level gold; skipped'); return None
    base=a.artifacts_dir/dataset; inp=base/'retrieval'/a.method
    rt.require(inp.is_dir(),'Missing retrieval outputs')
    out=base/'retrieval_evaluation'/a.method; out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(inp/'.retrieval.lock'),timeout=0),FileLock(str(out/'.evaluation.lock'),timeout=0):
        q,r,m,h=rt.evaluation_rows(dataset,a,a.method)
        ident={'schema_version':'sage-retrieval-evaluation-1.0','dataset':dataset,'method':a.method,'retrieval_manifest_sha256':h,
               'questions_sha256':m['questions_sha256'],'metric':'strict_macro_passage_recall','cutoffs':[2,5]}
        outputs=('per_question.jsonl','retrieval_metrics.json')
        if rt.completed(out,'evaluation_manifest.json',ident,outputs,a): return rt.read(out/'retrieval_metrics.json')
        corpus_ids={p['passage_id'] for p in rt.rows(a.data_dir/dataset/'corpus.jsonl')}; records=[]
        for x,y in zip(q,r,strict=True):
            gold=x.get('gold_passage_ids'); rt.require(isinstance(gold,list) and bool(gold) and set(gold)<=corpus_ids,'Invalid gold passages')
            ids=[p['passage_id'] for p in y['passages']]
            records.append({'question_id':x['question_id'],'gold_passage_ids':gold,'retrieved_passage_ids':ids,
                            'recall_at_2':recall(ids,gold,2),'recall_at_5':recall(ids,gold,5)})
        rt.require(bool(records),'No evaluation questions')
        vals=[100*math.fsum(x[f'recall_at_{k}'] for x in records)/len(records) for k in (2,5)]
        paper=PAPER[dataset].get(a.method)
        metrics={'dataset':dataset,'method':a.method,'num_questions':len(records),'recall_at_2_percent':vals[0],'recall_at_5_percent':vals[1],
                 'paper_table1_percent':paper,'difference_percentage_points':[v-p for v,p in zip(vals,paper)] if paper else None,
                 'paper_comparison_is_reference_not_reproduction_claim':True}
        rt.write_rows(out/outputs[0],records); rt.write(out/outputs[1],metrics)
        rt.write(out/'evaluation_manifest.json',{**ident,'status':'complete','output_sha256':rt.hashes(out,outputs)})
        logging.info('%s %s: Recall@2 %.2f, Recall@5 %.2f',dataset,a.method,*vals); return metrics

def main():
    logging.basicConfig(level=logging.INFO); p=rt.parser(__doc__); p.add_argument('--method',choices=METHODS,default='sage'); a=p.parse_args()
    results=[r for d in rt.datasets(a) if (r:=run(d,a)) is not None]
    if a.dataset=='all' and results:
        rt.write(a.artifacts_dir/f'retrieval_metrics_{a.method}.json',{'method':a.method,'datasets':results,
            'macro_dataset_average_recall_at_2_percent':math.fsum(r['recall_at_2_percent'] for r in results)/len(results),
            'macro_dataset_average_recall_at_5_percent':math.fsum(r['recall_at_5_percent'] for r in results)/len(results)})
if __name__=='__main__': main()
