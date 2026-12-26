# Unit-free, threshold-free metrics of regression under federation growth, comparable across datasets.
import json, sys, os, numpy as np
S = sys.argv[1] + '/out/'
NAMES = {'random': 'Same kind', 'random_half': 'Same kind', 'same_kind_join': 'Same kind', 'shape_cluster': 'Different pattern', 'cross_domain': 'Different domain (traffic sensors)',
         'recording_date': 'Later recordings', 'age_young_then_old': 'Older adults join younger', 'age_old_then_young': 'Younger adults join older', 'sex_F_then_M': 'Men join women',
         'condition_joins:N09_M07_F10': '900 rpm joins 1,500 rpm', 'condition_joins:N15_M01_F10': 'Low torque', 'condition_joins:N15_M07_F04': 'Low force', 'condition_joins:N15_M07_F10': 'Reference condition',
         'machines_join': 'New machines', 'two_new_devices_join': 'Two later devices', 'different_classes_join': 'Different classes', 'rotated_images_join': 'Rotated images'}
def one(e, rel):
    f = (lambda a, b: (a - b) / b) if rel else (lambda a, b: a - b)
    nz = f(e['nojB'], e['nojA']); sig = max(float(np.sqrt((nz ** 2).mean())), 1e-9); out = []
    for j in ('joinA', 'joinB'):
        d = f(e[j], e['nojA']); out.append(dict(rr=float((d > 2 * sig).mean()), gr=float((d < -2 * sig).mean()), net=float(d.mean() / (np.abs(d).mean() + 1e-12)), churn=float(d.std() / sig), worst=float(d.max() / sig)))
    m = {k: float(np.mean([o[k] for o in out])) for k in out[0]}
    m['rr_noise'] = float((nz > 2 * sig).mean()); m['repro'] = float(np.corrcoef(f(e['joinA'], e['nojA']), f(e['joinB'], e['nojA']))[0, 1]); return m
rows = []
for fn, ds, rel in (('e2.json', 'Electricity', True), ('e4.json', 'Traffic', True), ('c1.json', 'CAPTURE-24 wearables', False), ('pad2.json', 'Paderborn bearings', False), ('ptb2.json', 'PTB-XL ECG', False), ('img2.json', 'Fashion-MNIST images', False)):
    if not os.path.exists(S + fn): print('missing', fn); continue
    r = json.load(open(S + fn))
    for sp in dict.fromkeys(x['split'] for x in r):
        M = [one({k: np.array(v) for k, v in x['per_site'].items()}, rel) for x in r if x['split'] == sp]
        rows.append(dict(ds=ds, who=NAMES.get(sp, sp), seeds=len(M), **{k: float(np.mean([m[k] for m in M])) for k in M[0]}))
json.dump(rows, open(S + 'metrics.json', 'w'))
print('%-22s %-34s | RR    GR    noise | net   | churn | repro' % ('dataset', 'who joins'))
for r in rows: print('%-22s %-34s | %4.0f%% %4.0f%% %4.0f%% | %+.2f | %5.1f | %.2f' % (r['ds'], r['who'], r['rr'] * 100, r['gr'] * 100, r['rr_noise'] * 100, r['net'], r['churn'], r['repro']))
