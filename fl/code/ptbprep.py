import sys, ast, numpy as np, pandas as pd
root, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(root + '/ptbxl_database.csv'); s = pd.read_csv(root + '/scp_statements.csv', index_col=0)
diag = s[s.diagnostic == 1].diagnostic_class
d['sup'] = d.scp_codes.apply(lambda x: sorted({diag[k] for k in ast.literal_eval(x) if k in diag.index}))
d = d[d['sup'].apply(len) > 0].reset_index(drop=True)
d['y'] = (~d['sup'].apply(lambda v: v == ['NORM'])).astype(int)       # 0 = normal ECG only, 1 = any abnormal class
d['year'] = d.recording_date.str[:4].astype(int)
import glob; base = glob.glob(root + '/x/*')[0]
def feats(a):                         # a: (1000, 12) in mV at 100 Hz
    f = [a.std(0), a.min(0), a.max(0), np.abs(np.diff(a, axis=0)).mean(0), np.quantile(a, .05, axis=0), np.quantile(a, .95, axis=0)]
    P = np.abs(np.fft.rfft(a - a.mean(0), axis=0)) ** 2                # 0.1 Hz bins
    for lo, hi in ((0.5, 4), (4, 15), (15, 40)): f.append(np.log(P[int(lo * 10):int(hi * 10)].sum(0) + 1e-8))
    x = a[:, 1] - a[:, 1].mean(); ac = np.correlate(x, x, 'full')[999:]; lag = 30 + np.argmax(ac[30:200]); hr = 6000.0 / lag
    return np.concatenate([np.concatenate(f), [hr, ac[lag] / (ac[0] + 1e-9)]]).astype(np.float32)
X = np.stack([feats(np.fromfile(f'{base}/{fn}.dat', dtype='<i2').reshape(-1, 12) / 1000.0) for fn in d.filename_lr])
print(X.shape, 'nan', int(np.isnan(X).sum()), 'abnormal share', d.y.mean().round(3))
np.save(out + '/ptb_X.npy', X); d[['ecg_id', 'patient_id', 'device', 'site', 'nurse', 'year', 'strat_fold', 'y', 'age', 'sex']].to_csv(out + '/ptb_meta.csv', index=False)
g = d.groupby(['device', 'site']).size(); print('device x site combos >=100:', int((g >= 100).sum()), '>=50:', int((g >= 50).sum())); print(g[g >= 100].to_dict())
g = d.groupby(['device', 'year']).size(); print('device x year >=100:', int((g >= 100).sum()), 'records covered', int(g[g >= 100].sum()))
print('abnormal share by device', d.groupby('device').y.mean().round(2).to_dict()); print('first year by device', d.groupby('device').year.min().to_dict())
