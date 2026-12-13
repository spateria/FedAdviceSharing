# Is agreement worth having as the world grows? R x R rooms, agents with private scrambled observations
# and private room numbering. Shared knowledge: where things are (label -> room) and the abstract map (room adjacency).
import numpy as np, json, time, sys
G=0.95; AL=0.2; SLIP=0.1; E=500; K_AG=8; NL=8; H=16
MV=[(-1,0),(1,0),(0,-1),(0,1)]; ROT=[2,3,1,0]; ID=[0,1,2,3]
def world(R,rng):
    n=R*4+R-1; wall=lambda x:(x%5)==4; free=[]; room={}
    for r in range(n):
        for c in range(n):
            if not wall(r) and not wall(c): free.append((r,c)); room[(r,c)]=(r//5)*R+(c//5)
    for i in range(R):
        for j in range(R):
            if j<R-1: p=(i*5+int(rng.integers(4)),j*5+4); free.append(p); room[p]=i*R+j
            if i<R-1: p=(i*5+4,j*5+int(rng.integers(4))); free.append(p); room[p]=i*R+j
    cid={p:i for i,p in enumerate(free)}; nxt=[[cid.get((p[0]+d[0],p[1]+d[1]),i) for d in MV] for i,p in enumerate(free)]
    return free,nxt,np.array([room[p] for p in free]),R*R
class Agent:
    def __init__(s,k,task,W,rng,perm):
        s.free,s.nxt,room,s.K=W; s.S=len(s.free); s.k=k; s.task=task; s.rng=rng; s.perm=perm
        s.obs=rng.permutation(s.S); rp=rng.permutation(s.K); s.pi=None; s.true_pi=np.argsort(rp)       # own room id -> canonical
        s.cl=np.zeros(s.S,int); s.cl[s.obs]=rp[room]                                                  # private room numbering, indexed by private observation
        s.Ql=np.zeros((s.S,s.K+2,4)); s.cellof={}; s.adj=np.zeros((s.K,s.K),bool); s.sadj=np.zeros((s.K,s.K),bool); s.table={}
        s.tried={}; s.fail={}; s.accept=True; s.reset(); s.ar=np.arange(s.K)
    def o(s): return int(s.obs[s.pos])
    def reset(s): s.pos=int(s.rng.integers(s.S)); s.ph=0; s.t=0
    def tcluster(s):
        L=s.task[s.ph]
        if L in s.cellof: return s.cl[s.cellof[L]],True
        if L in s.table and not (s.accept and s.tried.get(L,0)>150): return s.table[L],False
        return None,False
    def wander(s,cur):
        nb=np.flatnonzero(s.adj[cur])
        return int(nb[s.rng.integers(len(nb))]) if (len(nb) and s.rng.random()<0.5) else -1
    def choose(s,eps):
        cur=s.cl[s.o()]
        if s.rng.random()<eps: return s.wander(cur),False
        tc,known=s.tcluster()
        if tc is None: return s.wander(cur),False
        if cur==tc:
            if not known: s.tried[s.task[s.ph]]=s.tried.get(s.task[s.ph],0)+H
            return (s.K+s.ph if known else -1),False
        A=s.adj|s.sadj
        if s.accept:
            for (x,y),f in s.fail.items():
                if f>=5 and not s.adj[x,y]: A[x,y]=False
        prev={cur:None}; q=[cur]
        while q:
            x=q.pop(0)
            if x==tc: break
            for y in np.flatnonzero(A[x]):
                if y not in prev: prev[y]=x; q.append(y)
        if tc not in prev: return s.wander(cur),False
        x=tc
        while prev[x]!=cur: x=prev[x]
        return int(x),(not s.adj[cur,x])
    def run(s,n,eps,lm,cap):
        ok=0; ep=0; g=None
        for _ in range(n):
            if g is None: (g,via_shared)=s.choose(eps); k=0; c0=s.cl[s.o()]
            o0=s.o(); a=int(s.rng.integers(4)) if (g<0 or s.rng.random()<0.15) else int(np.argmax(s.Ql[o0,g]+1e-6*s.rng.random(4)))
            a2=s.perm[a]
            if s.rng.random()<SLIP: a2=int(s.rng.integers(4))
            p2=s.nxt[s.pos][a2]; ev=p2==lm[s.task[s.ph]]; done=ev and s.ph==1; s.pos=p2; o1=s.o()
            if s.cl[o0]!=s.cl[o1]: s.adj[s.cl[o0],s.cl[o1]]=True; s.adj[s.cl[o1],s.cl[o0]]=True
            if ev and s.task[s.ph] not in s.cellof: s.cellof[s.task[s.ph]]=o1
            r=np.zeros(s.K+2); r[:s.K]=(s.ar==s.cl[o1])
            for j in (0,1):
                c=s.cellof.get(s.task[j]); r[s.K+j]=1.0 if (c is not None and c==o1) else 0.0
            s.Ql[o0,:,a]+=AL*(r+(1-r)*G*s.Ql[o1].max(1)-s.Ql[o0,:,a])
            ch=ev and s.ph==0
            if ch: s.ph=1
            s.t+=1; k+=1
            if done or s.t>=cap: ok+=done; ep+=1; s.reset(); g=None
            elif ch or (0<=g<s.K and s.cl[o1]==g): g=None
            elif k>=H:
                if 0<=g<s.K and via_shared: s.fail[(c0,g)]=s.fail.get((c0,g),0)+1
                g=None
        return ok,ep
def federate(ags,mode):
    Kc=ags[0].K; votes={}; M=np.zeros((Kc,Kc),bool)
    for a in ags:
        for L,o in a.cellof.items(): votes.setdefault(L,[]).append(int(a.pi[a.cl[o]]))
        ii,jj=np.nonzero(a.adj); M[a.pi[ii],a.pi[jj]]=True
    table={L:int(np.bincount(v,minlength=Kc).argmax()) for L,v in votes.items()}
    for a in ags:
        inv=np.argsort(a.pi)
        a.table={L:int(inv[r]) for L,r in table.items()} if mode!='map_only' else {}
        if mode!='table_only':
            ii,jj=np.nonzero(M); a.sadj=np.zeros((Kc,Kc),bool); a.sadj[inv[ii],inv[jj]]=True
def run(R,mode,sd,T):
    r=np.random.default_rng(2000+sd); W=world(R,r); free,nxt,room,Kc=W; cap=60*R
    lm=[int(x) for x in r.choice(len(free),NL,replace=False)]
    pairs=[(a,b) for a in range(NL) for b in range(NL) if a!=b]; pick=[pairs[i] for i in r.choice(len(pairs),K_AG,replace=False)]
    ags=[Agent(k,pick[k],W,np.random.default_rng(sd*1000+k),ROT if k<2 else ID) for k in range(K_AG)]
    for a in ags:
        a.accept=not mode.endswith('_na'); a.pi=a.true_pi if not mode.startswith('scrambled') else a.rng.permutation(Kc)
    hist=[]
    for rd in range(T//E):
        eps=max(0.05,0.3*(1-rd*E/(0.5*T))); row=[a.run(E,eps,lm,cap) for a in ags]; hist.append(row)
        if mode!='alone': federate(ags,mode)
    hist=np.array(hist,float); nr=len(hist); q=nr//4
    def sr(lo,hi): x=hist[lo:hi].sum(0); return (x[:,0]/np.maximum(1,x[:,1]))
    return dict(early=sr(0,q).tolist(), mid=sr(q,2*q).tolist(), late=sr(2*q,nr).tolist(), done=hist[:,:,0].sum(0).tolist())
if __name__=='__main__':
    SEEDS=int(sys.argv[1]) if len(sys.argv)>1 else 6; res={}; t0=time.time()
    for R,T in [(2,3000),(3,6000),(4,12000),(5,20000)]:
        for mode in ['alone','table_only','map_only','both','scrambled_na','scrambled']:
            rs=[run(R,mode,sd,T) for sd in range(SEEDS)]; res[f'{R}|{mode}']=rs
            m=lambda k:np.mean([np.mean(x[k]) for x in rs]); w=np.mean([np.min(x['late']) for x in rs])
            print(f'rooms {R*R:2d} {mode:13s} success early {m("early"):.2f} mid {m("mid"):.2f} late {m("late"):.2f} | worst agent late {w:.2f} | tasks completed per agent {m("done"):.0f} [{time.time()-t0:.0f}s]',flush=True)
    json.dump(res,open('g6.json','w'))
