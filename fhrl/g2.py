import numpy as np, json
import g1
from g1 import *
K=8; SEEDS=10
pairs=[(a,b) for a in range(L) for b in range(L) if a!=b]
def fedround(cl,eps,hier):
    for c in cl: c.Nv[:]=0; c.train(E,eps)
    if hier:
        g=wavg([c.Ql for c in cl],[c.Nv for c in cl],cl[0].Ql,lambda c:np.repeat(c[:,None,:],L,1))
        for c in cl: c.Ql=g.copy()
# ---- A: a new client with a new task joins a trained federation
T1=4000; T2=2000
J={'join':[], 'hier_scratch':[], 'flat_scratch':[], 'old_before':[], 'old_after':[], 'old_after_nojoin':[]}
for sd in range(SEEDS):
    r=np.random.default_rng(500+sd); pick=[pairs[i] for i in r.choice(len(pairs),8,replace=False)]
    def base():
        cl=[Hier(pick[k],np.random.default_rng(sd*1000+k)) for k in range(7)]
        for rd in range(T1//E): fedround(cl,eps_at(rd*E,T1),True)
        return cl
    cl=base(); before=[c.evaluate(c.Ql,40) for c in cl]
    new=Hier(pick[7],np.random.default_rng(sd*1000+99)); new.Ql=cl[0].Ql.copy()
    allc=cl+[new]; curve=[]
    for rd in range(T2//E):
        for c in cl: c.Nv[:]=0; c.train(E,0.05)
        new.Nv[:]=0; new.train(E,eps_at(rd*E,T2))
        g=wavg([c.Ql for c in allc],[c.Nv for c in allc],cl[0].Ql,lambda c:np.repeat(c[:,None,:],L,1))
        for c in allc: c.Ql=g.copy()
        curve.append(new.evaluate(new.Ql,40))
    after=[c.evaluate(c.Ql,40) for c in cl]
    cl2=base()
    for rd in range(T2//E): fedround(cl2,0.05,True)
    after_nj=[c.evaluate(c.Ql,40) for c in cl2]
    hs=Hier(pick[7],np.random.default_rng(sd*1000+98)); fs=Flat(pick[7],np.random.default_rng(sd*1000+97)); hc=[];fc=[]
    for rd in range(T2//E):
        hs.train(E,eps_at(rd*E,T2)); fs.train(E,eps_at(rd*E,T2)); hc.append(hs.evaluate(hs.Ql,40)); fc.append(fs.evaluate(fs.Q,40))
    J['join'].append(curve); J['hier_scratch'].append(hc); J['flat_scratch'].append(fc)
    J['old_before'].append(before); J['old_after'].append(after); J['old_after_nojoin'].append(after_nj)
print('A. new client, success after 500/1000/1500/2000 own steps')
for k in ['join','hier_scratch','flat_scratch']: print(f'  {k:13s}',np.round(np.mean(J[k],0),2))
b=np.array(J['old_before']);a=np.array(J['old_after']);n=np.array(J['old_after_nojoin'])
print('  existing 7 clients: before %.3f  after join %.3f  after no-join %.3f'%(b.mean(),a.mean(),n.mean()))
print('  per-client change join-vs-nojoin: mean %.3f  min %.3f  share worse by >0.1: %.2f'%((a-n).mean(),(a-n).min(),((a-n)<-0.1).mean()))
# ---- B: clients whose dynamics differ (actions rotated) - stress test
class HierP(Hier):
    perm=[0,1,2,3]
    def step_env(s,a): 
        a2,p2,ph2,r,d=Hier.step_env(s,s.perm[a]); return a,p2,ph2,r,d
    def low_act(s,Ql,l,eps): return Hier.low_act(s,Ql,l,eps)
T=8000; B={}
for nrot in [0,2,4]:
    for fed in [False,True]:
        rs=[]
        for sd in range(SEEDS):
            r=np.random.default_rng(700+sd); pick=[pairs[i] for i in r.choice(len(pairs),8,replace=False)]
            cl=[]
            for k in range(K):
                c=HierP(pick[k],np.random.default_rng(sd*1000+k)); c.perm=[2,3,1,0] if k<nrot else [0,1,2,3]; cl.append(c)
            for rd in range(T//E):
                eps=eps_at(rd*E,T)
                if fed: fedround(cl,eps,True)
                else:
                    for c in cl: c.train(E,eps)
            rs.append([c.evaluate(c.Ql,40) for c in cl])
        rs=np.array(rs); B[f'{nrot}|{fed}']=rs.tolist()
        print(f'B. rotated clients={nrot} fed={fed}: rotated {rs[:,:nrot].mean() if nrot else float("nan"):.2f}  normal {rs[:,nrot:].mean():.2f}  worst {rs.min(1).mean():.2f}')
json.dump({'J':J,'B':B},open('g2.json','w'))
