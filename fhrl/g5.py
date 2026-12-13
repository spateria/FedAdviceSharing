# Agents see the world through private scrambled observations. Can they agree on one abstract space
# through a shared abstract model alone (no data, no encoder exchanged), and does teaching then work?
import numpy as np, json, time, itertools, sys
N=11; G=0.95; AL=0.2; SLIP=0.1; CAP=120; E=250; T0=4000; T=2000; CK=[250,500,1000,2000]; K=8; SEEDS=10; NL=8
MV=[(-1,0),(1,0),(0,-1),(0,1)]; ROT=[2,3,1,0]; ID=[0,1,2,3]; PERMS=list(itertools.permutations(range(4)))
def world(kind):
    wr,wc,doors=(5,5,[(5,2),(5,8),(2,5),(8,5)]) if kind=='sym' else (7,4,[(7,2),(7,7),(3,4),(9,4)])
    free=[(r,c) for r in range(N) for c in range(N) if not (r==wr or c==wc) or (r,c) in doors]; cid={p:i for i,p in enumerate(free)}
    nxt=[[cid.get((p[0]+d[0],p[1]+d[1]),i) for d in MV] for i,p in enumerate(free)]
    room=[-1 if p in doors else (0 if p[0]<wr else 2)+(0 if p[1]<wc else 1) for p in free]
    return free,nxt,np.array(room)
def spectral(C,rng):
    W=C+C.T; seen=W.sum(1)>0; idx=np.flatnonzero(seen); W=W[np.ix_(idx,idx)]; d=W.sum(1); Ln=W/np.sqrt(np.outer(d,d))
    w,v=np.linalg.eigh(Ln); X=v[:,-4:]; X=X/np.linalg.norm(X,axis=1,keepdims=True); best=None
    for _ in range(20):
        c=X[rng.choice(len(X),4,replace=False)]
        for _ in range(30):
            lab=((X[:,None,:]-c[None])**2).sum(2).argmin(1)
            for j in range(4):
                if (lab==j).any(): c[j]=X[lab==j].mean(0)
        inert=((X-c[lab])**2).sum()
        if best is None or inert<best[0]: best=(inert,lab.copy())
    out=-np.ones(len(C),int); out[idx]=best[1]; return out
class Agent:
    def __init__(s,k,task,W,rng,perm):
        s.free,s.nxt,s.room=W; s.S=len(s.free); s.k=k; s.task=task; s.rng=rng; s.perm=perm
        s.obs=rng.permutation(s.S)                      # private scrambling of what this agent sees
        s.Ql=np.zeros((s.S,6,4)); s.cellof={}; s.pi=None; s.table={}; s.tried={}; s.accept=True; s.reset()
    def o(s,cell=None): return int(s.obs[s.pos if cell is None else cell])
    def reset(s): s.pos=int(s.rng.integers(s.S)); s.ph=0; s.t=0
    def step(s,a,lm):
        a2=s.perm[a]
        if s.rng.random()<SLIP: a2=int(s.rng.integers(4))
        p2=s.nxt[s.pos][a2]; ph2=s.ph; ev=False; done=False
        if p2==lm[s.task[s.ph]]:
            ev=True
            if s.ph==0: ph2=1
            else: done=True
        return p2,ph2,ev,done
    def learn_low(s,o0,a,o1):
        r=np.zeros(6); r[:4]=(np.arange(4)==s.cl[o1])
        for j in (0,1):
            c=s.cellof.get(s.task[j]); r[4+j]=1.0 if (c is not None and c==o1) else 0.0
        s.Ql[o0,:,a]+=AL*(r+(1-r)*G*s.Ql[o1].max(1)-s.Ql[o0,:,a])
    def explore(s,lm):
        C=np.zeros((s.S,s.S)); tr=[]; s.reset()
        for _ in range(T0):
            a=int(s.rng.integers(4)); o0=s.o(); p2,_,_,_=s.step(a,[-1]*NL); s.pos=p2; o1=s.o(); C[o0,o1]+=1; tr.append((o0,a,o1))
        s.cl=spectral(C,s.rng); A=np.zeros((4,4))
        for o0,a,o1 in tr:
            if s.cl[o0]>=0 and s.cl[o1]>=0: A[s.cl[o0],s.cl[o1]]+=1
        s.P=A/A.sum(1,keepdims=True); s.adj=(A+A.T)>0; s.size=np.array([(s.cl==c).sum() for c in range(4)],float)/max(1,(s.cl>=0).sum())
        for _ in range(3):
            for o0,a,o1 in tr:
                if s.cl[o0]>=0 and s.cl[o1]>=0: s.learn_low(o0,a,o1)
        s.reset()
    def target_cluster(s):
        L=s.task[s.ph]
        if L in s.cellof: return s.cl[s.cellof[L]],True
        if s.pi is not None and L in s.table and not (s.accept and s.tried.get(L,0)>150):
            inv=[c for c in range(4) if s.pi[c]==s.table[L]]
            if inv: return inv[0],False
        return None,False
    def choose(s,eps):
        """returns low-level goal index 0..5, or -1 for random exploration"""
        if s.rng.random()<eps: return -1
        tc,known=s.target_cluster(); cur=s.cl[s.o()]
        if tc is None or cur<0: return -1
        if cur==tc:
            if not known: s.tried[s.task[s.ph]]=s.tried.get(s.task[s.ph],0)+12
            return 4+s.ph if known else -1
        # shortest route over the agent's own abstract graph
        prev={cur:None}; q=[cur]
        while q:
            x=q.pop(0)
            if x==tc: break
            for y in range(4):
                if s.adj[x,y] and y not in prev and y!=x: prev[y]=x; q.append(y)
        if tc not in prev: return -1
        x=tc
        while prev[x]!=cur: x=prev[x]
        return x
    def run(s,n,eps,lm,train=True):
        ok=0; ep=0; g=None; k=0
        while n>0:
            if g is None: g=s.choose(eps); k=0
            o0=s.o(); a=int(s.rng.integers(4)) if (g<0 or s.rng.random()<(0.15 if train else 0.05)) else int(np.argmax(s.Ql[o0,g]+1e-6*s.rng.random(4)))
            p2,ph2,ev,done=s.step(a,lm); s.pos=p2; o1=s.o()
            if s.cl[o1]<0: s.cl[o1]=s.cl[o0]
            if ev and s.task[s.ph] not in s.cellof: s.cellof[s.task[s.ph]]=o1
            if train: s.learn_low(o0,a,o1)
            ch=ph2!=s.ph; s.ph=ph2; s.t+=1; k+=1; n-=1
            if done or s.t>=CAP: ok+=done; ep+=1; s.reset(); g=None
            elif ch or k>=12 or (0<=g<4 and s.cl[o1]==g): g=None
        return ok,ep
    def evaluate(s,lm,n=30):
        ok=0
        for _ in range(n):
            s.reset(); a,b=s.run(CAP,0.0,lm,train=False); ok+=(a>0)
        s.reset(); return ok/n
    def true_map(s):   # private cluster -> true room (majority), for scoring only
        inv=np.argsort(s.obs); m=[]
        for c in range(4):
            cells=[inv[o] for o in range(s.S) if s.cl[o]==c]; r=s.room[cells]; r=r[r>=0]; m.append(int(np.bincount(r,minlength=4).argmax()) if len(r) else -1)
        return m
def perm_apply(ag,pi):
    Pp=np.zeros((4,4)); sz=np.zeros(4)
    for i in range(4):
        sz[pi[i]]=ag.size[i]
        for j in range(4): Pp[pi[i],pi[j]]=ag.P[i,j]
    return Pp,sz
def align(ag,M,msz,table,use_struct,use_lab):
    best=None
    for pi in PERMS:
        cost=0.0
        if use_struct:
            Pp,sz=perm_apply(ag,pi); cost+=((Pp-M)**2).sum()+10*((sz-msz)**2).sum()
        if use_lab:
            for L,o in ag.cellof.items():
                if L in table and pi[ag.cl[o]]!=table[L]: cost+=1.0
        cost+=1e-9*ag.rng.random()
        if best is None or cost<best[0]: best=(cost,pi)
    return best[1]
def federate(ags,mode,tm):
    us=mode in('struct','both'); ul=mode in('labels','both')
    for a in ags: a.pi=None
    ags[0].pi=(0,1,2,3); anchored=[ags[0]]; table={}; M,msz=perm_apply(ags[0],ags[0].pi)
    def rebuild():
        votes={}
        for a in anchored:
            for L,o in a.cellof.items(): votes.setdefault(L,[]).append(a.pi[a.cl[o]])
        t={L:int(np.bincount(v,minlength=4).argmax()) for L,v in votes.items()}
        ps=[perm_apply(a,a.pi) for a in anchored]; return t,np.mean([p[0] for p in ps],0),np.mean([p[1] for p in ps],0)
    table,M,msz=rebuild()
    if mode=='oracle':
        for a in ags[1:]: a.pi=tuple(tm[0].index(x) if x in tm[0] else 0 for x in tm[a.k]); anchored.append(a)
    elif mode.startswith('scrambled'):
        for a in ags[1:]: a.pi=PERMS[(a.k*7+3)%24]; anchored.append(a)
    else:
        changed=True
        while changed:
            changed=False
            for a in ags[1:]:
                if a in anchored: continue
                if ul and not any(L in table for L in a.cellof): continue
                a.pi=align(a,M,msz,table,us,ul); anchored.append(a); table,M,msz=rebuild(); changed=True
        for a in anchored[1:]: a.pi=align(a,M,msz,table,us,ul)
    table,M,msz=rebuild()
    for a in ags: a.table=dict(table)
def run(kind,mode,sd):
    W=world(kind); free,nxt,room=W; r=np.random.default_rng(1000+sd); lm=[]
    for rm in range(4):
        cells=[i for i in range(len(free)) if room[i]==rm]; lm+=[int(x) for x in r.choice(cells,2,replace=False)]
    pairs=[(a,b) for a in range(NL) for b in range(NL) if a!=b]; pick=[pairs[i] for i in r.choice(len(pairs),K,replace=False)]
    ags=[Agent(k,pick[k],W,np.random.default_rng(sd*1000+k),ROT if k<2 else ID) for k in range(K)]
    for a in ags: a.explore(lm); a.accept=not mode.endswith('_na')
    tm=[a.true_map() for a in ags]; out={'purity':float(np.mean([len(set(m))==4 for m in tm]))}
    for rd in range(T//E):
        eps=max(0.05,0.3*(1-rd*E/(0.6*T)))
        for a in ags: a.run(E,eps,lm)
        if mode!='alone': federate(ags,mode,tm)
        t=(rd+1)*E
        if t in CK:
            out[t]=[a.evaluate(lm) for a in ags]
            if mode!='alone':
                ref=tm[0]; out[f'align{t}']=float(np.mean([a.pi is not None and all(ref[a.pi[c]]==tm[a.k][c] for c in range(4)) for a in ags[1:]]))
    return out
if __name__=='__main__':
    res={}; t0=time.time()
    for kind in ['sym','asym']:
        for mode in ['alone','scrambled_na','scrambled','struct','labels','both','oracle']:
            rs=[run(kind,mode,sd) for sd in range(SEEDS)]; res[f'{kind}|{mode}']=rs
            line=f'{kind:4s} {mode:9s} success '+' '.join(f'{np.mean([x[t] for x in rs]):.2f}' for t in CK)+f' | worst@2k {np.mean([min(x[2000]) for x in rs]):.2f}'
            if mode!='alone': line+=' | agents aligned '+' '.join(f'{np.mean([x[f"align{t}"] for x in rs]):.2f}' for t in CK)
            print(line+f' | clean rooms {np.mean([x["purity"] for x in rs]):.2f} [{time.time()-t0:.0f}s]',flush=True)
    json.dump(res,open('g5.json','w'))
