# Paderborn: vibration at 64 kHz -> 4096-sample windows -> time, spectral and envelope features.
import sys, os, io, subprocess, numpy as np, scipy.io as sio
from scipy.signal import hilbert
from unrar.cffi import rarfile
from multiprocessing import Pool
D, OUT = sys.argv[1], sys.argv[2]; W = 4096
EDG = np.unique(np.round(np.geomspace(2, W // 2, 17)).astype(int))          # spectral bands, log-spaced
ENV = np.array([1, 3, 6, 10, 16, 25, 40, 64, 100])                           # envelope-spectrum bands (x 15.6 Hz)
def feats(v):
    n = len(v) // W; a = v[:n * W].reshape(n, W); a = a - a.mean(1, keepdims=True)
    rms = np.sqrt((a ** 2).mean(1)); sd = a.std(1) + 1e-12
    f = [np.log(rms + 1e-9), ((a / sd[:, None]) ** 4).mean(1), ((a / sd[:, None]) ** 3).mean(1), np.abs(a).max(1) / (rms + 1e-12), np.log(np.abs(np.diff(a, axis=1)).mean(1) + 1e-9)]
    P = np.abs(np.fft.rfft(a, axis=1)) ** 2; tot = P.sum(1) + 1e-12
    f += [np.log(P[:, lo:hi].sum(1) / tot + 1e-9) for lo, hi in zip(EDG[:-1], EDG[1:])]
    env = np.abs(hilbert(a, axis=1)); env = env - env.mean(1, keepdims=True); Pe = np.abs(np.fft.rfft(env, axis=1)) ** 2; te = Pe.sum(1) + 1e-12
    f += [np.log(Pe[:, lo:hi].sum(1) / te + 1e-9) for lo, hi in zip(ENV[:-1], ENV[1:])]
    return np.stack(f, 1).astype(np.float32)
def run(name):
    b = name[:-4]; dst = f'{OUT}/{b}.npz'
    if os.path.exists(dst): return b, -1
    rp = f'{D}/{name}'
    if not os.path.exists(rp): subprocess.run(['curl', '-s', '-m', '900', '--retry', '3', '-o', rp, 'https://groups.uni-paderborn.de/kat/BearingDataCenter/' + name], check=True)
    r = rarfile.RarFile(rp); X = []; cond = []; meas = []; spd = []; bad = 0
    for n in sorted(x for x in r.namelist() if x.endswith('.mat')):
        try:
            m = sio.loadmat(io.BytesIO(r.read(n))); k = [x for x in m if not x.startswith('__')][0]; Y = m[k][0, 0]['Y'][0]
            sig = {str(y['Name'][0]): y['Data'].ravel() for y in Y}; x = feats(sig['vibration_1'].astype(np.float64))
        except Exception as e:
            bad += 1; continue
        parts = os.path.basename(n)[:-4].split('_'); X.append(x); cond += ['_'.join(parts[:3])] * len(x); meas += [int(parts[-1])] * len(x); spd += [float(sig['speed'].mean())] * len(x)
    np.savez_compressed(dst, X=np.concatenate(X), cond=np.array(cond), meas=np.array(meas), speed=np.array(spd, np.float32)); os.remove(rp)
    return b, bad
if __name__ == '__main__':
    names = [l.strip() for l in open(D + '/list.txt')]
    with Pool(2) as p:
        for b, bad in p.imap_unordered(run, names): print(b, 'unreadable files', bad, flush=True)
