# Paderborn raw windows: vibration_1 at 64 kHz cut into 4096-sample windows, same cut as fl/code/padprep.py.
# One npz per bearing: X (n, 4096) float16 (window mean removed), cond, meas. Waits for each .rar to finish downloading.
# Usage: python -I prep_pad_raw.py <rar_dir> <out_dir>
import sys, os, io, time, numpy as np, scipy.io as sio
from unrar.cffi import rarfile
D, OUT = sys.argv[1], sys.argv[2]; W = 4096; os.makedirs(OUT, exist_ok=True)
NAMES = ('K001 K002 K003 K004 K005 K006 KA01 KA03 KA04 KA05 KA06 KA07 KA08 KA09 KA15 KA16 KA22 KA30 KB23 KB24 KB27 '
         'KI01 KI03 KI04 KI05 KI07 KI08 KI14 KI16 KI17 KI18 KI21').split()
for b in NAMES:
    dst = f'{OUT}/{b}.npz'
    if os.path.exists(dst): continue
    rp = f'{D}/{b}.rar'
    while not os.path.exists(rp): time.sleep(30)
    r = rarfile.RarFile(rp); X, cond, meas, bad = [], [], [], 0
    for n in sorted(x for x in r.namelist() if x.endswith('.mat')):
        try:
            m = sio.loadmat(io.BytesIO(r.read(n))); k = [x for x in m if not x.startswith('__')][0]; Y = m[k][0, 0]['Y'][0]
            v = {str(y['Name'][0]): y['Data'].ravel() for y in Y}['vibration_1'].astype(np.float32)
        except Exception:
            bad += 1; continue
        a = v[:len(v) // W * W].reshape(-1, W); a = a - a.mean(1, keepdims=True)
        parts = os.path.basename(n)[:-4].split('_'); X.append(a.astype(np.float16)); cond += ['_'.join(parts[:3])] * len(a); meas += [int(parts[-1])] * len(a)
    np.savez(dst, X=np.concatenate(X), cond=np.array(cond), meas=np.array(meas))
    print(time.strftime('%H:%M:%S'), b, 'windows', sum(len(x) for x in X), 'unreadable', bad, flush=True)
print('PREP_DONE', flush=True)
