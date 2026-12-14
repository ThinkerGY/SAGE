#!/usr/bin/env python3
"""Step 12.2: standard SQuAD-style normalized token F1, max over gold answers.
Appendix B.3 does not specify exact normalization; this conventional choice
is recorded. Scores are macro-averaged over questions, reported as percent.
"""
from collections import Counter
import logging
import math
import re
import string
from filelock import FileLock
import sage_runtime as rt
from retrieve import METHODS
import generate_qa_answers as qa

PAPER={'nq':(61.9,64.5),'popqa':(55.7,57.1),'musique':(45.7,46.9),'2wiki':(61.5,69.8),'hotpotqa':(75.3,75.8),'narrativeqa':(25.7,25.9)}

def normalize(text):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',''.join(c for c in text.lower() if c not in string.punctuation)).split())

def f1(pred,gold):
    p=normalize(pred).split(); g=normalize(gold).split()
    if not p or not g: return float(p==g)
    common=sum((Counter(p)&Counter(g)).values())
    return 2*common/(len(p)+len(g))

def run(dataset,a):
    base=a.artifacts_dir/dataset; inp=base/'retrieval'/a.method; gen=base/'qa_generation'/a.method
    rt.require(inp.is_dir() and gen.is_dir(),'Missing retrieval or QA generation')
    out=base/'qa_evaluation'/a.method; out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(inp/'.retrieval.lock'),timeout=0),FileLock(str(gen/'.qa.lock'),timeout=0),FileLock(str(out/'.evaluation.lock'),timeout=0):
        q,r,m,h=rt.evaluation_rows(dataset,a,a.method); gm=rt.read(gen/qa.MANIFEST)
        rt.require(gm.get('status')=='complete' and gm.get('dataset')==dataset and gm.get('method')==a.method
                   and gm.get('retrieval_manifest_sha256')==h and gm.get('questions_sha256')==m['questions_sha256']
                   and gm.get('output_sha256')==rt.hashes(gen,qa.OUTPUTS) and gm.get('completed')==len(q),'Stale or incomplete QA generation')
        ident={'schema_version':'sage-qa-evaluation-1.0','dataset':dataset,'method':a.method,'qa_generation_manifest_sha256':rt.sha(gen/qa.MANIFEST),
               'questions_sha256':m['questions_sha256'],'metric':'squad_normalized_token_f1_max_over_gold_macro_mean'}
        outputs=('per_question.jsonl','qa_metrics.json')
        if rt.completed(out,'evaluation_manifest.json',ident,outputs,a): return rt.read(out/outputs[1])
        ans=rt.rows(gen/qa.OUTPUTS[0]); rt.require(len(ans)==len(q) and bool(q),'QA coverage mismatch'); records=[]
        for x,y,z in zip(q,r,ans,strict=True):
            rt.require(z['question_id']==x['question_id'] and z['passage_ids']==[p['passage_id'] for p in y['passages'][:5]] and z['finish_reason']=='stop','QA alignment mismatch')
            gold=x['answers']; rt.require(isinstance(gold,list) and bool(gold) and all(isinstance(g,str) for g in gold),'Invalid gold answers')
            score=max(f1(z['answer'],g) for g in gold)
            records.append({'question_id':x['question_id'],'prediction':z['answer'],'gold_answers':gold,'f1':score})
        value=100*math.fsum(r['f1'] for r in records)/len(records); paper=PAPER[dataset][0 if a.method=='nv_embed_v2' else 1] if a.method in ('nv_embed_v2','sage') else None
        metrics={'dataset':dataset,'method':a.method,'num_questions':len(records),'qa_f1_percent':value,'paper_table2_percent':paper,
                 'difference_percentage_points':value-paper if paper is not None else None,'paper_comparison_is_reference_not_reproduction_claim':True}
        rt.write_rows(out/outputs[0],records); rt.write(out/outputs[1],metrics)
        rt.write(out/'evaluation_manifest.json',{**ident,'status':'complete','output_sha256':rt.hashes(out,outputs)})
        logging.info('%s %s: QA F1 %.2f',dataset,a.method,value); return metrics

def main():
    logging.basicConfig(level=logging.INFO); p=rt.parser(__doc__); p.add_argument('--method',choices=METHODS,default='sage'); a=p.parse_args()
    results=[run(d,a) for d in rt.datasets(a)]
    if a.dataset=='all': rt.write(a.artifacts_dir/f'qa_metrics_{a.method}.json',{'method':a.method,'datasets':results,'macro_dataset_average_qa_f1_percent':math.fsum(r['qa_f1_percent'] for r in results)/len(results)})
if __name__=='__main__': main()
