import numpy as np, json, sys, time
# four-rooms 11x11
N=11
free=[(r,c) for r in range(N) for c in range(N) if not (r==5 or c==5) or (r,c) in [(5,2),(5,8),(2,5),(8,5)]]
cid={p:i for i,p in enumerate(free)}; S=len(free)
mv=[(-1,0),(1,0),(0,-1),(0,1)]
nxt=np.zeros((S,4),int)
for p,i in cid.items():
    for a,(dr,dc) in enumerate(mv):
        q=(p[0]+dr,p[1]+dc); nxt[i,a]=cid.get(q,i)
nxt=nxt.tolist()
LM=[cid[p] for p in [(5,2),(5,8),(2,5),(8,5),(2,2),(2,8),(8,2),(8,8)]]; L=len(LM)
LMarr=np.array(LM)
G=0.95; AL=0.2; SLIP=0.1; CAP=80; E=500; H=12

def eps_at(t,T): return max(0.05,0.5*(1-t/(0.6*T)))
def amax(q,rng):
    m=q.max(); idx=np.flatnonzero(q>=m-1e-12); return int(idx[rng.integers(len(idx))])

class Flat:
    def __init__(s,task,rng): s.Q=np.zeros((S*2,4)); s.task=task; s.rng=rng; s.reset(); s.Nv=np.zeros((S*2,4))
    def reset(s): s.pos=int(s.rng.integers(S)); s.ph=0; s.t=0
    def step_env(s,a):
        if s.rng.random()<SLIP: a=int(s.rng.integers(4))
        p2=nxt[s.pos][a]; ph2=s.ph; r=0.0; done=False
        if s.ph==0 and p2==LM[s.task[0]]: ph2=1
        elif s.ph==1 and p2==LM[s.task[1]]: r=1.0; done=True
        return a,p2,ph2,r,done
    def train(s,n,eps):
        suc=0;ep=0
        for _ in range(n):
            st=s.pos*2+s.ph
            a=int(s.rng.integers(4)) if s.rng.random()<eps else amax(s.Q[st],s.rng)
            a,p2,ph2,r,done=s.step_env(a); st2=p2*2+ph2
            s.Q[st,a]+=AL*(r+(0 if done else G*s.Q[st2].max())-s.Q[st,a]); s.Nv[st,a]+=1
            s.pos,s.ph=p2,ph2; s.t+=1
            if done or s.t>=CAP: suc+=done; ep+=1; s.reset()
        return suc,ep
    def evaluate(s,Q,n=20):
        ok=0
        for _ in range(n):
            s.reset()
            for _ in range(CAP):
                a=amax(Q[s.pos*2+s.ph],s.rng); a,p2,ph2,r,done=s.step_env(a); s.pos,s.ph=p2,ph2
                if done: ok+=1; break
        s.reset(); return ok/n

class Hier(Flat):
    def __init__(s,task,rng):
        s.Ql=np.zeros((S,L,4)); s.Qh=np.zeros((S,2,L)); s.task=task; s.rng=rng; s.Nv=np.zeros((S,4)); s.reset(); s.opt=None
    def low_act(s,Ql,l,eps):
        return int(s.rng.integers(4)) if s.rng.random()<eps else amax(Ql[s.pos,l],s.rng)
    def train(s,n,eps):
        suc=0;ep=0
        for _ in range(n):
            if s.opt is None:
                l=int(s.rng.integers(L)) if s.rng.random()<eps else amax(s.Qh[s.pos,s.ph],s.rng)
                s.opt=[l,s.pos,s.ph,0.0,0]
            l=s.opt[0]
            a=s.low_act(s.Ql,l,0.15)
            p0=s.pos
            a,p2,ph2,r,done=s.step_env(a)
            # all-goals low-level update, reward-free
            reach=(LMarr==p2).astype(float)
            tgt=reach+(1-reach)*G*s.Ql[p2].max(1)
            s.Ql[p0,:,a]+=AL*(tgt-s.Ql[p0,:,a]); s.Nv[p0,a]+=1
            s.opt[3]+=(G**s.opt[4])*r; s.opt[4]+=1
            phase_changed=ph2!=s.ph
            s.pos,s.ph=p2,ph2; s.t+=1
            end_ep=done or s.t>=CAP
            if done or end_ep or p2==LM[l] or s.opt[4]>=H or phase_changed:
                l0,sp,sph,R,k=s.opt
                boot=0 if done else (G**k)*s.Qh[s.pos,s.ph].max()
                s.Qh[sp,sph,l0]+=AL*(R+boot-s.Qh[sp,sph,l0]); s.opt=None
            if end_ep: suc+=done; ep+=1; s.reset()
        return suc,ep
    def evaluate(s,Ql,n=20):
        ok=0
        for _ in range(n):
            s.reset(); l=None;k=0
            for _ in range(CAP):
                if l is None: l=amax(s.Qh[s.pos,s.ph],s.rng);k=0
                a=s.low_act(Ql,l,0.05); a,p2,ph2,r,done=s.step_env(a)
                ch=ph2!=s.ph; s.pos,s.ph=p2,ph2;k+=1
                if done: ok+=1; break
                if p2==LM[l] or k>=H or ch: l=None
            s.opt=None
        s.reset(); return ok/n

def wavg(tabs,cnts,glob,expand):
    C=sum(cnts); num=sum(expand(c)*t for c,t in zip(cnts,tabs))
    Cx=expand(C); out=glob.copy(); m=Cx>0; out[m]=num[m]/Cx[m]; return out

def run(method,tasks,T,seed,ckpt):
    rng=np.random.default_rng(seed); K=len(tasks)
    hier=method.startswith('hier'); fed=method.endswith('fed')
    cl=[(Hier if hier else Flat)(tasks[k],np.random.default_rng(seed*1000+k)) for k in range(K)]
    res={}; 
    for rd in range(T//E):
        eps=eps_at(rd*E,T)
        for c in cl: c.Nv[:]=0; c.train(E,eps)
        t=(rd+1)*E
        if t in ckpt:
            if hier: loc=[c.evaluate(c.Ql) for c in cl]
            else: loc=[c.evaluate(c.Q) for c in cl]
            res.setdefault('local_eval',{})[t]=loc
        if fed:
            if hier:
                g=wavg([c.Ql for c in cl],[c.Nv for c in cl],cl[0].Ql,lambda c:np.repeat(c[:,None,:],L,1))
                for c in cl: c.Ql=g.copy()
            else:
                g=wavg([c.Q for c in cl],[c.Nv for c in cl],cl[0].Q,lambda c:c)
                for c in cl: c.Q=g.copy()
            if t in ckpt:
                res.setdefault('global_eval',{})[t]=[c.evaluate(c.Ql if hier else c.Q) for c in cl]
    return res,cl

if __name__=='__main__':
    T=int(sys.argv[1]); seeds=int(sys.argv[2]); K=8
    ck=[T//4,T//2,3*T//4,T]
    out={}
    t0=time.time()
    for nd in [1,2,4,8]:
        for m in ['flat-local','flat-fed','hier-local','hier-fed']:
            rs=[]
            for sd in range(seeds):
                r=np.random.default_rng(100+sd)
                pairs=[(int(a),int(b)) for a in range(L) for b in range(L) if a!=b]
                pick=[pairs[i] for i in r.choice(len(pairs),nd,replace=False)]
                tasks=[pick[k%nd] for k in range(K)]
                res,_=run(m,tasks,T,sd,ck); rs.append(res)
            out[f'{nd}|{m}']=rs
            def mean(key,t): return float(np.mean([np.mean(x[key][t]) for x in rs]))
            def worst(key,t): return float(np.mean([np.min(x[key][t]) for x in rs]))
            line=f'nd={nd} {m:11s} '+' '.join(f'{mean("local_eval",t):.2f}' for t in ck)+f' | worst {worst("local_eval",T):.2f}'
            if 'global_eval' in rs[0]: line+=' || global '+' '.join(f'{mean("global_eval",t):.2f}' for t in ck)+f' | worst {worst("global_eval",T):.2f}'
            print(line,f'[{time.time()-t0:.0f}s]',flush=True)
    json.dump(out,open(f'g1_T{T}.json','w'))
