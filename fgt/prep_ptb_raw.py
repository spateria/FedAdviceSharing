# Raw PTB-XL 100 Hz signals in the row order of fl/out/ptb_meta.csv. Output (N, 12, 1000) float16 in mV.
# Usage: python -I prep_ptb_raw.py <ptbxl_root> <ptb_meta.csv> <out.npy>
import sys, numpy as np, pandas as pd
root, meta, out = sys.argv[1:4]
db = pd.read_csv(root + '/ptbxl_database.csv', index_col='ecg_id'); m = pd.read_csv(meta)
fn = db.loc[m.ecg_id, 'filename_lr'].values
X = np.zeros((len(m), 12, 1000), np.float16)
for i, f in enumerate(fn):
    X[i] = (np.fromfile(f'{root}/{f}.dat', dtype='<i2').reshape(-1, 12)[:1000] / 1000.0).T
    if i % 5000 == 0: print(i, flush=True)
np.save(out, X); print(X.shape, 'abs max', float(np.abs(X).max()), 'nan', int(np.isnan(X).sum()))
