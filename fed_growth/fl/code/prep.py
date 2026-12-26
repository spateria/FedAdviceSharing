import sys, gzip, numpy as np
src, dst = sys.argv[1], sys.argv[2]
with gzip.open(src, 'rt') as f:
    a = np.loadtxt(f, delimiter=',', dtype=np.float32)
print(src, a.shape, 'nan', int(np.isnan(a).sum()), 'min', a.min(), 'max', a.max())
print('zero-share per column: max %.3f, cols>50%% zero: %d' % ((a==0).mean(0).max(), int(((a==0).mean(0)>0.5).sum())))
np.save(dst, a)
