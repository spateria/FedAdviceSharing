import sys, time, numpy as np
sys.path.insert(0, sys.argv[1]); from fedlib import *
out = sys.argv[2]
rng = np.random.default_rng(0)
cl = load(out + '/electricity.npy', 'E')
print('clients', len(cl), 'train windows', len(cl[0].tr), 'test windows', len(cl[0].te))
p0 = init(rng); print('naive last-value test mse', evalall(p0, cl).mean().round(4))
for lr in (0.005, 0.02, 0.05):
    t = time.time(); r = np.random.default_rng(1)
    p = fedavg(p0, cl, 100, r, lr=lr)
    print('fedavg lr', lr, 'val', evalall(p, cl, 'va').mean().round(4), 'test', evalall(p, cl).mean().round(4), 'sec', round(time.time() - t, 1))
