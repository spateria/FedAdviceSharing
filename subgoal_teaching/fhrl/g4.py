import numpy as np, json, time
from collections import Counter, defaultdict
from g1 import *
K=8; SEEDS=10; T=8000; CK=[1000,2000,4000,8000]
pairs=[(a,b) for a in range(L) for b in range(L) if a!=b]
EXP=S
def room_of(p):
    r,c=p
    if (r,c)==(5,2): return 0
    if (r,c)==(5,8): return 1
    if (r,c)==(2,5): return 0
    if (r,c)==(8,5): return 2
    return (0 if r<5 else 2)+(0 if c<5 else 1)
ROOM=[room_of(p) for p in free]
class HT(Flat):
    """High level indexed by (situation=room, goal label). Low level private."""
    def __init__(s,task,rng,perm):
        s.Ql=np.zeros((S,S,4)); s.Qh=np.zeros((4,L,S+1)); s.task=task; s.rng=rng; s.perm=perm
        s.Nv=np.zeros((S,4)); s.own=set(); s.allowed=[EXP]; s.applied=set(); s.reset(); s.opt=None
    def step_env(s,a):
        a2,p2,ph2,r,d=Flat.step_env(s,s.perm[a]); return a,p2,ph2,r,d
    def ctx(s): return ROOM[s.pos], s.task[s.ph]
    def add(s,cells):
        new=set(cells)-set(s.allowed)
        if new: s.allowed=sorted((set(s.allowed)-{EXP})|new)+[EXP]
    def pick(s,eps,greedy=False):
        al=s.allowed
        if (not greedy) and s.rng.random()<eps: return al[int(s.rng.integers(len(al)))]
        R,Lb=s.ctx(); return al[amax(s.Qh[R,Lb,al],s.rng)]
    def low(s,g,eps):
        if g==EXP or s.rng.random()<eps: return int(s.rng.integers(4))
        return amax(s.Ql[s.pos,g],s.rng)
    def train(s,n,eps):
        ar=np.arange(S)
        for _ in range(n):
            if s.opt is None: s.opt=[s.pick(eps),s.ctx(),0.0,0]
            g=s.opt[0]; a=s.low(g,0.15); p0=s.pos
            a,p2,ph2,r,done=s.step_env(a)
            reach=(ar==p2).astype(float)
            s.Ql[p0,:,a]+=AL*(reach+(1-reach)*G*s.Ql[p2].max(1)-s.Ql[p0,:,a]); s.Nv[p0,a]+=1
            ch=ph2!=s.ph
            if ch or done: s.own.add(p2); s.add([p2])
            # progress on the current goal counts as high-level reward (goal achieved)
            rr=1.0 if (ch or done) else 0.0
            s.opt[2]+=(G**s.opt[3])*rr; s.opt[3]+=1
            s.pos,s.ph=p2,ph2; s.t+=1
            end=done or s.t>=CAP
            if end or p2==g or s.opt[3]>=H or ch:
                g0,(R,Lb),Rw,k=s.opt
                if ch or done: boot=0.0
                else:
                    R2,L2=s.ctx(); boot=(G**k)*s.Qh[R2,L2,s.allowed].max()
                s.Qh[R,Lb,g0]+=AL*(Rw+boot-s.Qh[R,Lb,g0]); s.opt=None
            if end: s.reset()
    def teachings(s,thr=0.3):
        out=[]
        for R in range(4):
            for Lb in set(s.task):
                q=s.Qh[R,Lb,s.allowed]; i=int(q.argmax())
                if q[i]>thr and s.allowed[i]!=EXP: out.append((R,Lb,s.allowed[i]))
        return out
    def receive(s,teach):
        for (R,Lb,g) in teach:
            if Lb in s.task and (R,Lb,g) not in s.applied:
                s.applied.add((R,Lb,g)); s.add([g])
                if s.Qh[R,Lb,g]<0.3: s.Qh[R,Lb,g]=0.3   # a hint; own experience overrides it
    def evaluate(s,n=30):
        ok=0
        for _ in range(n):
            s.reset(); g=None;k=0
            for _ in range(CAP):
                if g is None: g=s.pick(0,True);k=0
                a=s.low(g,0.05); a,p2,ph2,r,done=s.step_env(a); ch=ph2!=s.ph; s.pos,s.ph=p2,ph2;k+=1
                if done: ok+=1;break
                if p2==g or k>=H or ch: g=None
        s.opt=None; s.reset(); return ok/n
ROT=[2,3,1,0]; ID=[0,1,2,3]
def run(mode,nrot,sd,bad=0.0):
    r=np.random.default_rng(900+sd); pick=[pairs[i] for i in r.choice(len(pairs),K,replace=False)]
    cl=[HT(pick[k],np.random.default_rng(sd*1000+k),ROT if k<nrot else ID) for k in range(K)]
    out={}; nmsg=0
    for rd in range(T//E):
        eps=eps_at(rd*E,T)
        for c in cl: c.Nv[:]=0; c.train(E,eps)
        if mode=='subgoals':
            pool=set()
            for c in cl: pool|=c.own
            for c in cl: c.add(pool)
        if mode=='teach':
            votes=defaultdict(Counter)
            for c in cl:
                for (R,Lb,g) in c.teachings(): votes[(R,Lb)][g]+=1; nmsg+=1
            teach=[(R,Lb,cnt.most_common(1)[0][0]) for (R,Lb),cnt in votes.items()]
            if bad>0:
                for R in range(4):
                    for Lb in range(L):
                        if r.random()<bad: teach.append((R,Lb,int(r.integers(S))))
            for c in cl: c.receive(teach)
        if mode=='policy':
            g=wavg([c.Ql for c in cl],[c.Nv for c in cl],cl[0].Ql,lambda c:np.repeat(c[:,None,:],S,1))
            for c in cl: c.Ql=g.copy()
        t=(rd+1)*E
        if t in CK: out[t]=[c.evaluate() for c in cl]
    out['nmsg']=nmsg
    return out
res={}; t0=time.time()
for nrot in [0,2]:
    for mode in ['alone','subgoals','teach','policy']:
        rs=[run(mode,nrot,sd) for sd in range(SEEDS)]; res[f'{nrot}|{mode}']=rs
        def f(t,sl):
            a=np.array([x[t] for x in rs])[:,sl]; return a.mean() if a.size else float('nan')
        print(f'rot={nrot} {mode:9s} all: '+' '.join(f'{f(t,slice(None)):.2f}' for t in CK)+
              f' | rotated@8k {f(8000,slice(0,nrot)):.2f} worst@8k {np.mean([min(x[8000]) for x in rs]):.2f} msgs {np.mean([x["nmsg"] for x in rs]):.0f} [{time.time()-t0:.0f}s]',flush=True)
for bad in [0.5,1.0]:
    rs=[run('teach',0,sd,bad) for sd in range(SEEDS)]; res[f'bad{bad}']=rs
    print(f'teach + wrong teachings injected each round for {int(bad*100)}% of contexts: '+' '.join(f'{np.mean([x[t] for x in rs]):.2f}' for t in CK),flush=True)
json.dump(res,open('g4.json','w'))
