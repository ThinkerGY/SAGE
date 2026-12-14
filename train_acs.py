#!/usr/bin/env python3
"""Step 9.2: calibrate one shared ACS hypernetwork per dataset (Eq. 5–6).
All selected-node triplets are used, including zero-deficit queries. Defaults
from G.1: AdamW 1e-4, batch 8 triplets, 60 epochs, warmup .1, wd .01.
Engineering choices: FP32, Xavier initialization, seed 42, linear decay after
warmup, no gradient clipping, epoch/step checkpointing, parameter-free LN.
No benchmark labels, no training of encoder or embeddings.
"""
import logging
import math
import random
import numpy as np
import torch
from filelock import FileLock
import sage_runtime as rt
import extract_query_tokens as tok
from acs_model import ACS, ARCHITECTURE, parameter_count

SCHEMA='sage-acs-calibration-1.0'
MANIFEST='acs_manifest.json'
OUTPUTS=('acs_model.pt','training_history.json','acs_config.json')

def config(a,u):
    return {'architecture':ARCHITECTURE,'dimension':rt.ep.DIM,'layer_norm_eps':1e-5,
            'margin':u.selection['target_margin'],'selected_ratio':u.selection['selected_ratio'],
            'epochs':a.epochs,'batch_size':a.batch_size,'learning_rate':a.lr,'weight_decay':a.weight_decay,
            'warmup_ratio':a.warmup_ratio,'seed':a.seed,'optimizer':'AdamW','schedule':'linear_warmup_linear_decay',
            'dtype':'float32','initialization':'xavier_uniform_and_normal_base','gradient_clipping':None,
            'training_unit':'triplet','one_shared_hypernetwork_per_dataset':True,'encoder_frozen':True,
            'benchmark_queries_read':False,'torch_version':str(torch.__version__)}

def make_triplets(pairs):
    return [(j,n['passage_index']) for j,p in enumerate(pairs) for n in p['negatives']]

def batch_loss(model,pairs,triplets,indices,token_loader,pvec,nvec,node_indices,device,margin):
    """Exact batch mean; backprop group-by-group to bound generated W1 memory."""
    grouped={}
    for i in indices:
        j,neg=triplets[int(i)]; grouped.setdefault(j,[]).append(neg)
    total=0.
    for j,negatives in grouped.items():
        p=pairs[j]; qt=token_loader(p['query_index'])
        node=torch.tensor(nvec[node_indices[p['node_id']]],device=device,dtype=torch.float32)
        docs=torch.tensor(pvec[[p['source_passage_index'],*negatives]],device=device,dtype=torch.float32)
        s=model(qt,node,docs); loss=torch.relu(margin-s[0]+s[1:]).sum()/len(indices)
        rt.require(torch.isfinite(loss).item(),'Non-finite ACS loss')
        loss.backward(); total+=float(loss.detach().cpu())
    return total

def run(dataset,a):
    with rt.offline(dataset,a) as u:
        tf=u.base/'acs_query_tokens'; rt.require(tf.is_dir(),'Run token extraction first')
        out=u.base/'acs'; out.mkdir(parents=True,exist_ok=True)
        with FileLock(str(tf/'.tokens.lock'),timeout=0),FileLock(str(out/'.acs.lock'),timeout=0):
            folder,tm=tok.load_cache(dataset,u); cfg=config(a,u)
            ident={'schema_version':SCHEMA,'dataset':dataset,'input':{**u.identity,'token_manifest_sha256':rt.sha(folder/tok.MANIFEST)},
                   'settings':cfg,'selected_node_ids':u.selection['selected_node_ids'],'num_triplets':u.selection['selected_training_triplets']}
            if rt.completed(out,MANIFEST,ident,OUTPUTS,a): return
            triplets=make_triplets(u.pairs); rt.require(len(triplets)==ident['num_triplets'] and len(triplets)>0,'No ACS training triplets (rho=0: use two_layer_cosine)')
            device=torch.device(a.device); rt.require(device.type=='cuda' and torch.cuda.is_available(),'ACS training requires CUDA')
            torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
            torch.backends.cuda.matmul.allow_tf32=False
            model=ACS(rt.ep.DIM,cfg['layer_norm_eps']).to(device)
            rt.require(sum(p.numel() for p in model.parameters())==parameter_count(rt.ep.DIM),'ACS parameter count mismatch')
            opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
            batches=math.ceil(len(triplets)/a.batch_size); total_steps=batches*a.epochs; warm=int(total_steps*a.warmup_ratio)
            ck=out/'training_checkpoint.pt'; mp=out/MANIFEST
            epoch=offset=step=0; history=[]; epoch_sum=0.; epoch_count=0
            if a.overwrite: ck.unlink(missing_ok=True)
            if ck.exists():
                c=torch.load(ck,map_location='cpu',weights_only=True); rt.require(c['identity']==ident,'Checkpoint settings mismatch')
                model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); epoch,offset,step=c['epoch'],c['offset'],c['step']
                history=c['history']; epoch_sum=c['epoch_sum']; epoch_count=c['epoch_count']
            rt.write(mp,{**ident,'status':'in_progress'})
            pvec=rt.ep.open_vectors(u.index.files['passage_embeddings'],len(u.index.passage_ids),'r')
            nvec=rt.ep.open_vectors(u.idx/rt.ne.VECTOR,len(u.index.nodes),'r')
            ni={n['node_id']:n['component_index'] for n in u.index.nodes}
            def load(qi): return torch.tensor(np.load(tok.token_path(folder,qi),allow_pickle=False),device=device,dtype=torch.float32)
            def save():
                c={'identity':ident,'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'offset':offset,'step':step,
                   'history':history,'epoch_sum':epoch_sum,'epoch_count':epoch_count}
                rt.atomic_binary(ck,lambda f:torch.save(c,f))
            while epoch<a.epochs:
                order=np.random.default_rng(a.seed+epoch).permutation(len(triplets))
                while offset<len(order):
                    ix=order[offset:offset+a.batch_size]
                    factor=(step+1)/warm if warm and step<warm else max(0.,(total_steps-step)/max(1,total_steps-warm))
                    for g in opt.param_groups: g['lr']=a.lr*factor
                    opt.zero_grad(set_to_none=True)
                    loss=batch_loss(model,u.pairs,triplets,ix,load,pvec,nvec,ni,device,cfg['margin'])
                    rt.require(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()),'Non-finite ACS gradient')
                    opt.step(); step+=1; offset+=len(ix); epoch_sum+=loss*len(ix); epoch_count+=len(ix)
                    if a.checkpoint_steps and step%a.checkpoint_steps==0: save()
                history.append({'epoch':epoch+1,'mean_triplet_loss':epoch_sum/epoch_count,'optimizer_steps':step,'num_triplets':epoch_count})
                logging.info('%s: epoch %d/%d loss %.6f',dataset,epoch+1,a.epochs,history[-1]['mean_triplet_loss'])
                epoch+=1; offset=0; epoch_sum=0.; epoch_count=0; save()
            rt.require(all(torch.isfinite(p).all().item() for p in model.parameters()),'Non-finite trained ACS weights')
            rt.atomic_binary(out/'acs_model.pt',lambda f:torch.save({'architecture':ARCHITECTURE,'config':cfg,'state_dict':model.state_dict()},f))
            rt.write(out/'training_history.json',history); rt.write(out/'acs_config.json',cfg)
            rt.write(mp,{**ident,'status':'complete','parameter_count':parameter_count(rt.ep.DIM),'optimizer_steps':step,
                         'output_sha256':rt.hashes(out,OUTPUTS)})
            ck.unlink(missing_ok=True)

def main():
    logging.basicConfig(level=logging.INFO); p=rt.parser(__doc__,gpu=True)
    p.add_argument('--epochs',type=int,default=60); p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--warmup-ratio',type=float,default=.1); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--checkpoint-steps',type=int,default=1000,help='0: epoch-only checkpoints')
    a=p.parse_args(); rt.require(a.epochs>0 and a.batch_size>0 and a.lr>0 and math.isfinite(a.lr) and a.weight_decay>=0 and math.isfinite(a.weight_decay) and 0<=a.warmup_ratio<1 and a.checkpoint_steps>=0 and a.seed>=0,'Invalid training settings')
    for d in rt.datasets(a): run(d,a)
if __name__=='__main__': main()
