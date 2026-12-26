import sys, json, time, numpy as np
sys.path.insert(0, sys.argv[1]); from fedlib import *
out = sys.argv[2]; LR = 0.05
res = {}
for name in ('electricity', 'traffic'):
    rng = np.random.default_rng(0)
    cl = load(f'{out}/{name}.npy', name[0].upper(), limit=300, rng=np.random.default_rng(7))
    p0 = init(rng); t = time.time()
    pf = fedavg(p0, cl, 600, np.random.default_rng(1), lr=LR)
    pp = pooled(p0, cl, 6000, np.random.default_rng(2), lr=LR)
    fed = evalall(pf, cl); poo = evalall(pp, cl)
    loc = np.array([mse(local_train(p0, c, 2000, LR, np.random.default_rng(100 + i)), c) for i, c in enumerate(cl)])
    ft = np.array([mse(local_train(pf, c, 200, LR / 5, np.random.default_rng(500 + i)), c) for i, c in enumerate(cl)])
    res[name] = dict(n=len(cl), fed=fed.tolist(), pooled=poo.tolist(), local=loc.tolist(), finetune=ft.tolist())
    rel = (fed - loc) / loc
    print(name, 'clients', len(cl), 'sec', round(time.time() - t))
    print('  mean test MSE  local %.4f  fedavg %.4f  pooled %.4f  fedavg+finetune %.4f' % (loc.mean(), fed.mean(), poo.mean(), ft.mean()))
    print('  median         local %.4f  fedavg %.4f  pooled %.4f  fedavg+finetune %.4f' % (np.median(loc), np.median(fed), np.median(poo), np.median(ft)))
    print('  fedavg vs local: share of clients worse by >2%%: %.3f, >5%%: %.3f, >10%%: %.3f; better by >2%%: %.3f' % ((rel > .02).mean(), (rel > .05).mean(), (rel > .10).mean(), (rel < -.02).mean()))
    print('  fedavg vs pooled gap: mean rel %.4f' % ((fed - poo) / poo).mean())
    r2 = (ft - loc) / loc
    print('  finetune vs local: worse >2%%: %.3f, better >2%%: %.3f' % ((r2 > .02).mean(), (r2 < -.02).mean()))
json.dump(res, open(out + '/e0.json', 'w'))
