#!/usr/bin/env python3
"""Appendix C.1: global conditional hypernetwork and two-layer ACS.
No residual cosine score, per-node trainable model, or pooled-query substitute.
Layer norms are parameter-free (C.2). Initialization is a reproduction choice.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE='sage-acs-c1-v1'

class HyperHead(nn.Module):
    def __init__(self,d,r,t,eps=1e-5):
        super().__init__(); self.r=r; self.t=t; self.eps=eps
        self.key=nn.Parameter(torch.empty(d+1,t)); self.value=nn.Parameter(torch.empty(d+1,t))
        self.query=nn.Parameter(torch.empty(r,t)); self.weight=nn.Parameter(torch.empty(t,t))
        self.bias=nn.Parameter(torch.zeros(t)); self.base=nn.Parameter(torch.empty(r,t))
        for p in (self.key,self.value,self.query,self.weight): nn.init.xavier_uniform_(p)
        nn.init.normal_(self.base,std=1/math.sqrt(t))
    def forward(self,e):
        k=e@self.key; v=e@self.value
        h=torch.softmax((self.query@k.T)/math.sqrt(self.t),dim=-1)@v
        return F.layer_norm(F.relu(h),(self.t,),eps=self.eps)@self.weight+self.bias+self.base

class ACS(nn.Module):
    def __init__(self,d=4096,eps=1e-5):
        super().__init__(); self.d=d; self.eps=eps
        self.w1=HyperHead(d,d,d,eps); self.b1=HyperHead(d,1,d,eps)
        self.w2=HyperHead(d,1,d,eps); self.b2=HyperHead(d,1,1,eps)
    def parameters_for(self,query_tokens,node):
        if query_tokens.ndim!=2 or query_tokens.shape[1]!=self.d or query_tokens.shape[0]==0 or node.shape!=(self.d,):
            raise ValueError('ACS requires token matrix [nq,d] and node vector [d]')
        e=torch.cat((query_tokens,node[None,:]),dim=0)
        e=torch.cat((e,torch.ones_like(e[:,:1])),dim=1)
        return self.w1(e),self.b1(e).squeeze(0),self.w2(e),self.b2(e).reshape(1)
    def score(self,docs,params):
        w1,b1,w2,b2=params
        x=docs+F.layer_norm(F.relu(F.linear(docs,w1,b1)),(self.d,),eps=self.eps)
        return F.linear(x,w2,b2).squeeze(-1)
    def forward(self,query_tokens,node,docs):
        return self.score(docs,self.parameters_for(query_tokens,node))

def parameter_count(d):
    return sum(2*(d+1)*t+2*r*t+t*t+t for r,t in [(d,d),(1,d),(1,d),(1,1)])
