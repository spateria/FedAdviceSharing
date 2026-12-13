# CAPTURE-24: 10 s windows at 100 Hz -> hand-crafted features (as in the dataset's own baselines), Walmsley 4-class labels.
import sys, zipfile, gzip, os, numpy as np, pandas as pd
from multiprocessing import Pool
ZP, OUT = sys.argv[1], sys.argv[2]
CLS = ['sleep', 'sedentary', 'light', 'moderate-vigorous']
W = 1000
def feats(a):                      # a: (n, 1000, 3)
    mag = np.sqrt((a ** 2).sum(2)) - 1
    f = [mag.mean(1), mag.std(1), mag.min(1), mag.max(1)] + [np.quantile(mag, q, axis=1) for q in (.25, .5, .75)]
    f += [a[:, :, i].mean(1) for i in range(3)] + [a[:, :, i].std(1) for i in range(3)]
    m = a.mean(1); f += [np.arctan2(m[:, 1], m[:, 2]), np.arctan2(-m[:, 0], np.sqrt(m[:, 1] ** 2 + m[:, 2] ** 2))]
    P = np.abs(np.fft.rfft(mag - mag.mean(1, keepdims=True), axis=1)) ** 2   # 0.1 Hz bins
    tot = P.sum(1) + 1e-12
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 15)):
        f.append(np.log(P[:, int(lo * 10):int(hi * 10)].sum(1) + 1e-10))
    f.append(np.argmax(P[:, 1:], 1) / 10.0 + 0.1)
    pn = P / tot[:, None]; f.append(-(pn * np.log(pn + 1e-12)).sum(1))
    mc = mag - mag.mean(1, keepdims=True); f.append((mc[:, :-100] * mc[:, 100:]).sum(1) / ((mc ** 2).sum(1) + 1e-12))
    return np.stack(f, 1).astype(np.float32)
def run(name):
    pid = os.path.basename(name)[:4]; dst = f'{OUT}/{pid}.npz'
    if os.path.exists(dst): return pid, -1
    z = zipfile.ZipFile(ZP); lab = pd.read_csv(z.open('capture24/annotation-label-dictionary.csv')).set_index('annotation')['label:Walmsley2020'].to_dict()
    with gzip.open(z.open(name), 'rt') as f:
        f.readline(); first = f.readline().split(',')[0]
    d = pd.read_csv(z.open(name), compression='gzip', usecols=['x', 'y', 'z', 'annotation'], dtype={'x': 'float32', 'y': 'float32', 'z': 'float32', 'annotation': 'category'}, low_memory=False)
    n = len(d) // W
    a = d[['x', 'y', 'z']].to_numpy()[:n * W].reshape(n, W, 3)
    codes = d['annotation'].cat.codes.to_numpy()[:n * W].reshape(n, W)
    cats = list(d['annotation'].cat.categories); cmap = np.array([CLS.index(lab[c]) if c in lab else -1 for c in cats] + [-1])
    y = cmap[codes[:, W // 2]]                      # label at window centre; -1 = unlabelled
    pure = (codes == codes[:, :1]).all(1)           # one annotation across the window
    ok = (y >= 0) & pure & ~np.isnan(a).any((1, 2))
    np.savez_compressed(dst, X=feats(a[ok]), y=y[ok].astype(np.int8), t=np.where(ok)[0].astype(np.int32), first=first)
    return pid, int(ok.sum())
if __name__ == '__main__':
    names = sorted(n for n in zipfile.ZipFile(ZP).namelist() if n.endswith('.csv.gz'))
    with Pool(2) as p:
        for i, (pid, k) in enumerate(p.imap_unordered(run, names)):
            print(i, pid, k, flush=True)
