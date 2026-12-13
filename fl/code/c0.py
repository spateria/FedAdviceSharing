import sys, time, json, numpy as np
sys.path.insert(0, sys.argv[1]); from c24lib import *
S = sys.argv[2]; sites = load(S); normalise(sites, sites)
print('sites', len(sites), 'train windows median', int(np.median([len(s.ytr) for s in sites])), 'test median', int(np.median([len(s.yte) for s in sites])))
p0 = init(np.random.default_rng(0))
for lr in (0.02, 0.05, 0.1):
    p = fed(p0, sites, 200, 1, lr); print('lr', lr, 'val err', np.mean([err(p, s, 'va') for s in sites]).round(4))
t = time.time(); LR = 0.05
pf = fed(p0, sites, 600, 1, LR); pf2 = fed(p0, sites, 600, 2, LR); pp = pooled(p0, sites, 6000, 3, LR)
loc = [local_train(p0, s, 2000, LR / 2, np.random.default_rng(100 + i)) for i, s in enumerate(sites)]
ft = [local_train(pf, s, 200, LR / 5, np.random.default_rng(500 + i)) for i, s in enumerate(sites)]
E = dict(fed=errs(pf, sites), fed2=errs(pf2, sites), pooled=errs(pp, sites), local=np.array([err(p, s) for p, s in zip(loc, sites)]), finetune=np.array([err(p, s) for p, s in zip(ft, sites)]))
Fm = dict(fed=f1s(pf, sites), pooled=f1s(pp, sites), local=np.array([mf1(p, s) for p, s in zip(loc, sites)]), finetune=np.array([mf1(p, s) for p, s in zip(ft, sites)]))
print('sec', round(time.time() - t))
print('mean test error   ', {k: round(float(v.mean()), 4) for k, v in E.items()})
print('mean test macro-F1', {k: round(float(v.mean()), 4) for k, v in Fm.items()})
d = E['fed'] - E['local']; print('fed vs local (error points): sites worse by >1pt %.3f, >2pt %.3f; better by >1pt %.3f, >2pt %.3f' % ((d > .01).mean(), (d > .02).mean(), (d < -.01).mean(), (d < -.02).mean()))
d = E['finetune'] - E['local']; print('fed+finetune vs local: worse >1pt %.3f; better >1pt %.3f' % ((d > .01).mean(), (d < -.01).mean()))
d = E['fed2'] - E['fed']; print('seed noise fed vs fed: |diff|>1pt %.3f, >2pt %.3f, max %.4f' % ((abs(d) > .01).mean(), (abs(d) > .02).mean(), abs(d).max()))
print('fed error spread across sites: min %.3f median %.3f p90 %.3f max %.3f' % (E['fed'].min(), np.median(E['fed']), np.quantile(E['fed'], .9), E['fed'].max()))
json.dump({k: v.tolist() for k, v in E.items()}, open(S + '/out/c0.json', 'w'))
