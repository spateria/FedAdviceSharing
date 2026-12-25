#!/usr/bin/env python3
"""OGFleet: lesson sharing between agents with private bodies, private data and disjoint regions. Built on OGBench.

  python ogfleet.py list                                 the ten settings
  python ogfleet.py check                                is the machine ready
  python ogfleet.py split  point-medium --seed 0         what each agent sees
  python ogfleet.py train  point-medium --seed 0         four region agents and the centralised agent
  python ogfleet.py eval   point-medium --seed 0 --method map|value|centralised-value|own-value
  python ogfleet.py report point-medium                  centralised first, fleet mean, worst agent
  python ogfleet.py demo                                 the whole pipeline, tiny (checks the install, not the numbers)

Add --dry to train or eval to print the commands instead of running them.

Your own method:
  from ogfleet import Fleet
  fleet = Fleet('point-medium', seed=0)
  fleet.agents[0].data                                   agent 0's private dataset (its own action axes)
  fleet.agents[0].channel(obs)                           the shared channel value of an observation
  score = fleet.evaluate(act)                            act(agent_index, obs, goal_obs) -> action in that agent's axes
"""
import argparse, glob, json, os, subprocess, sys, time
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.abspath(__file__)); ST = os.path.join(ROOT, 'st')
SPEC = json.load(open(os.path.join(ROOT, 'settings.json'))); SETTINGS = SPEC['settings']
FEATURES = ['--fourier', '256', '--fsig', '12', '--lift_k', '4', '--fit_steps', '60000']


class Agent:
    """One member of the fleet: its private data, its body and the channel every member shares."""
    def __init__(self, index, data, body, channel):
        self.index, self.data, self.body, self.channel = index, data, body, channel


class Fleet:
    """The split of one setting. `agents` are the four region agents; `pooled` is the data of the centralised agent."""
    def __init__(self, setting, seed=0):
        import numpy as np, ogbench
        if ST not in sys.path: sys.path.insert(0, ST)
        from regions import traj_bounds, region_runs, action_map, maze_centre
        self.np, self.setting, self.seed, self.spec = np, setting, seed, SETTINGS[setting]; S = self.spec
        self.env, train, _ = ogbench.make_env_and_datasets(S['env'], compact_dataset=True)
        starts, ends = traj_bounds(train); src = np.random.default_rng(seed).permutation(len(ends))[:S['n_traj']]
        if S['kind'] == 'maze':
            channel = lambda o: np.asarray(o, np.float32)[..., :2]
            runs = [region_runs(train, starts, ends, src, j, S['margin'], 20, maze_centre(S['env'])) for j in range(4)]
        else:
            import puzzle_regions as P
            P.set_size(S['env']); channel = P.channel
            runs = [P.puzzle_region_runs(np.asarray(train['observations']), starts, ends, src, j, S['margin'], 20) for j in range(4)]
        def take(rr, M):
            idx = np.concatenate(rr); d = {k: np.asarray(v)[idx] for k, v in train.items()}; d['actions'] = (d['actions'] @ M.T).astype(np.float32)
            last = np.cumsum([len(r) for r in rr]) - 1
            d['terminals'] = np.zeros(len(idx), np.float32); d['terminals'][last] = 1; d['terminals'][last - 1] = 1; d['valids'] = np.ones(len(idx), np.float32); d['valids'][last] = 0
            return d
        dim = train['actions'].shape[-1]
        self.agents = [Agent(j, take(runs[j], action_map(j, dim)), action_map(j, dim), channel) for j in range(4)]
        self.pooled = Agent('pooled', take([np.arange(starts[t], ends[t] + 1) for t in src], action_map(0, dim)), action_map(0, dim), channel)

    def evaluate(self, act, episodes=50, tasks=(1, 2, 3, 4, 5), agents=(0, 1, 2, 3), pooled=False):
        """Run `act` on every task with every body. Returns per-agent, per-task success, the fleet mean and the worst agent."""
        np = self.np; members = [self.pooled] if pooled else [self.agents[j] for j in agents]; table = []
        for m in members:
            row = []
            for t in tasks:
                wins = 0
                for _ in range(episodes):
                    ob, info = self.env.reset(options=dict(task_id=t)); goal = info['goal']; done = False
                    while not done:
                        a = np.asarray(act(m.index, ob, goal)); ob, _, term, trunc, info = self.env.step(np.clip(m.body.T @ a, -1, 1)); done = term or trunc
                    wins += float(info['success'])
                row.append(wins / episodes)
            table.append(row)
        per = [float(np.mean(r)) for r in table]
        return dict(setting=self.setting, seed=self.seed, episodes=episodes, per_task=table, per_agent=per, mean=float(np.mean(per)), worst=float(min(per)))


def sh(script, args, dry=False, tail=False, env=None):
    cmd = [sys.executable, os.path.join(ST, script)] + [str(a) for a in args]; print('+', ' '.join(cmd), flush=True)
    if dry: return 0
    e = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE='false', WANDB_MODE='offline', OGFLEET_ROOT=ROOT); e.setdefault('MUJOCO_GL', 'egl'); e.update(env or {})
    r = subprocess.run(cmd, env=e).returncode
    if r: sys.exit(f'{script} stopped with code {r}')

def out_dir(name): return os.path.join(ROOT, 'results', 'ogfleet', name)

def train(name, seed, dry=False, steps=None, episodes=10):
    S = SETTINGS[name]; n = steps or S['steps']
    X = ['--env', S['env'], '--split', 'region', '--n_traj', S['n_traj'], '--margin', S['margin'], '--rel_low', '--steps', n, '--eval_every', n, '--episodes', episodes, '--save', '--out', out_dir(name)]
    if S['kind'] == 'puzzle': X += ['--domain', 'puzzle', '--event_eps', 0.5, '--event_max', 50, '--obj_local', 'all']
    for arm in ('pooled', 'alone'): sh('pilot.py', [arm, seed] + X, dry)

def evaluate(name, seed, method, dry=False, episodes=50, steps=None, tiny=False):
    S = SETTINGS[name]; n = steps or S['steps']; D = out_dir(name)
    if method == 'map':
        X = ['--env', S['env'], '--rel_low', '--episodes', episodes, '--n_traj', S['n_traj'], '--margin', S['margin']]
        if S['kind'] == 'puzzle': X += ['--domain', 'puzzle', '--radius_frac', 0.4, '--moving', 0.5, '--reach_mult', 0.5, '--obj_local', 'all']
        if name == 'ant-large': X += ['--bridge', 3.0]
        sh('graph_eval.py', [D, seed, n] + X + ['--margin', 100, '--agents', f"{D}:{S['env']}:0:{n}", '--arm_prefix', 'pooled', '--n_agents', 1, '--arms', 'own_high,agraph_local', '--tag', '_pooled'], dry)
        sh('graph_eval.py', [D, seed, n] + X + ['--arms', 'own_high,direct,agraph_local,agraph_merged', '--tag', '_fleet'], dry); return
    arm = {'value': 'vmap', 'centralised-value': 'vcentral', 'own-value': 'vlocal'}[method]; tag = f'_{name}_{arm}'
    X = [seed, '--env', S['env'], '--dir', D, '--step', n, '--n_traj', S['n_traj'], '--episodes', episodes, '--arms', arm, '--tag', tag]
    if S['kind'] == 'puzzle':
        if arm == 'vlocal': sys.exit('own-value is not implemented on the puzzles')
        X += ['--cands', 'flips', '--classes', '--fit_on', 'onehop', '--gfeat', 'xor'] + (['--ham', 1, '--vm_ham', 1, '--est', 'value'] if arm == 'vmap' and name == 'puzzle-4x5' else ['--vm_ham', 1, '--est', 'value'] if arm == 'vmap' else [])
        return sh('vstitch_puzzle_n.py', X, dry)
    X += ['--skip_diag'] + (['--nz', 300, '--nb', 100, '--fit_steps', 500] if tiny else ['--nz', 1500, '--nb', 300])
    if name == 'point-medium': X += ['--hop_max', 30, '--reach_mult', 0.7] + (['--cutoff', 30] if arm == 'vmap' else [])
    else: X += ([] if tiny else FEATURES) + (['--cutoff', 50] if arm == 'vmap' else [])
    sh('vstitch.py', X, dry)

def report(name):
    """Centralised first, then the fleet: mean over agents and seeds, worst agent over agents and seeds."""
    import numpy as np
    D = out_dir(name); V = os.path.join(ROOT, 'results', 'vstitch'); rows = []
    def add(label, by):
        if by: rows.append((label, np.mean([np.mean(v) for v in by.values()]), min(min(v) for v in by.values()), len(by)))
    def maps(which, arm):
        by = {}
        for f in glob.glob(f'{D}/graph_{which}_s*.json'):
            d = json.load(open(f)); v = [float(np.mean(a[arm])) for a in d['agents'] if arm in a]
            if v: by[int(os.path.basename(f).split('_s')[-1].split('_')[0])] = v
        return by
    def vals(arm):
        out = {}
        for f in glob.glob(f'{V}/vstitch{"_puzzlen" if SETTINGS[name]["kind"] == "puzzle" else ""}_{name}_{arm}_s*.json'):
            d = json.load(open(f)); out[int(d['seed'])] = d['control'][arm]['per_agent']
        return out
    add('centralised: own policy', maps('pooled', 'own_high')); add('centralised: map planner', maps('pooled', 'agraph_local')); add('centralised: value', vals('vcentral'))
    add('fleet: alone', maps('fleet', 'own_high')); add('fleet: direct goal', maps('fleet', 'direct')); add('fleet: own map', maps('fleet', 'agraph_local')); add('fleet: own value', vals('vlocal'))
    add('fleet: merged map', maps('fleet', 'agraph_merged')); add('fleet: value map', vals('vmap'))
    print(f'\n{name}: success, mean (worst agent), seeds'); [print(f'  {l:28s} {m:.2f} ({w:.2f})  {n}') for l, m, w, n in rows]
    if not rows: print('  nothing evaluated yet')

def check():
    ok = True
    def say(good, text, fix=''): nonlocal ok; ok &= bool(good); print(('ok    ' if good else 'FIX   ') + text + ('' if good else f'  ->  {fix}'))
    say(os.path.isdir(os.path.join(ROOT, 'ext', 'ogbench', 'impls')), 'OGBench reference code in ext/ogbench', 'bash setup.sh')
    for m in ('jax', 'flax', 'distrax', 'ogbench', 'mujoco', 'scipy'):
        try: v = __import__(m); say(True, f'{m} {getattr(v, "__version__", "")}')
        except Exception as e: say(False, m, f'pip install -r requirements.txt ({e.__class__.__name__})')
    try:
        import jax; print('      devices:', jax.devices())
    except Exception: pass
    for k, S in SETTINGS.items(): print(f"      data {'on disk ' if os.path.exists(os.path.expanduser('~/.ogbench/data/' + S['env'] + '.npz')) else 'to fetch'} {k}")
    return ok

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('list', 'check', 'demo'): sub.add_parser(c)
    for c in ('split', 'train', 'eval', 'report'):
        p = sub.add_parser(c); p.add_argument('setting', choices=list(SETTINGS)); p.add_argument('--seed', type=int, default=0)
        if c in ('train', 'eval'): p.add_argument('--dry', action='store_true')
        if c == 'eval': p.add_argument('--method', default='map', choices=['map', 'value', 'centralised-value', 'own-value']); p.add_argument('--episodes', type=int, default=50)
    a = ap.parse_args()
    if a.cmd == 'list':
        print(f"{'setting':24s} {'OGBench dataset':34s} {'traj':>5s} {'steps':>7s}  status"); [print(f"{k:24s} {S['env']:34s} {S['n_traj']:5d} {S['steps']:7d}  {S['status']}") for k, S in SETTINGS.items()]
    elif a.cmd == 'check': sys.exit(0 if check() else 1)
    elif a.cmd == 'split':
        F = Fleet(a.setting, a.seed); print(f'{a.setting}, seed {a.seed}: centralised agent {len(F.pooled.data["observations"])} steps')
        for g in F.agents: z = g.channel(g.data['observations']); print(f'  agent {g.index}: {len(z)} steps, channel {("x-y from " + str(z.min(0).round(1).tolist()) + " to " + str(z.max(0).round(1).tolist())) if F.spec["kind"] == "maze" else "lights on " + str(int(z.sum(1).min())) + " to " + str(int(z.sum(1).max()))}')
    elif a.cmd == 'train': train(a.setting, a.seed, a.dry)
    elif a.cmd == 'eval': evaluate(a.setting, a.seed, a.method, a.dry, a.episodes)
    elif a.cmd == 'report': report(a.setting)
    elif a.cmd == 'demo':
        t = time.time(); SETTINGS['demo'] = dict(SETTINGS['point-medium']); n = 2000
        train('demo', 0, steps=n, episodes=1); evaluate('demo', 0, 'map', episodes=1, steps=n); SETTINGS['demo']['kind'] = 'maze'; report('demo'); print(f'\nThe pipeline works ({time.time() - t:.0f} s). These scores come from {n} training steps and one episode: they are not results.')

if __name__ == '__main__': main()
