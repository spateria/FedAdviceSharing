# Stock OGBench HIQL (ext/ogbench/impls/agents/hiql.py, settings of impls/hyperparameters.sh for scene-play-v0: subgoal_steps 10, alphas 3.0,
# 1M steps, batch 1024) trained on one room's data (st/scene_regions.py: drawer/window configuration, widened by --margin slider units),
# on the union of the rooms' data (pooled: the centralised reference with exactly the fleet's information), or on the raw dataset (full: pipeline check
# against impls/main.py). Nothing of ours in the agent: this is the controller question for scene separated from the map question.
# Usage: python3 -I scene_stock.py <room0|room1|room2|room3|pooled|full> <seed> [--steps 1000000 --eval_every 100000 --episodes 20 --margin 0.5 --out DIR]
# Saves params at every eval as {out}/{arm}_s{seed}_step{step}.msgpack (flax to_bytes of agent.network.params) and the curve to {out}/{arm}_s{seed}.json.
import sys, os, json, time, argparse, subprocess, numpy as np
ROOT = os.environ.get('OGFLEET_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IMPLS = os.path.join(ROOT, 'ext/ogbench/impls'); sys.path.insert(0, IMPLS); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, flax
from agents.hiql import HIQLAgent, get_config
from utils.datasets import Dataset, HGCDataset
from utils.env_utils import make_env_and_datasets
from utils.evaluation import evaluate
from regions import traj_bounds
from scene_regions import scene_region_runs
ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('seed', type=int)
ap.add_argument('--env', default='scene-play-v0'); ap.add_argument('--steps', type=int, default=1000000); ap.add_argument('--eval_every', type=int, default=100000); ap.add_argument('--episodes', type=int, default=20)
ap.add_argument('--n_traj', type=int, default=0, help='source trajectories (0 = all)'); ap.add_argument('--margin', type=float, default=0.5); ap.add_argument('--min_run', type=int, default=20)
ap.add_argument('--out', default=os.path.join(ROOT, 'results/scene_stock'))
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
commit = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
cfg = get_config(); cfg.subgoal_steps = 10; cfg.high_alpha = 3.0; cfg.low_alpha = 3.0
env, train, _ = make_env_and_datasets(A.env); obs = np.asarray(train['observations']); starts, ends = traj_bounds(train)
src = np.arange(len(ends)) if A.n_traj == 0 else np.random.default_rng(A.seed).permutation(len(ends))[:A.n_traj]
def segments(idx):
    idx = np.unique(idx); cut = np.flatnonzero((np.diff(idx) != 1) | np.isin(idx[:-1], ends)) + 1; return [r for r in np.split(idx, cut) if len(r) >= A.min_run]  # split at index gaps and at trajectory ends (adjacent trajectories are contiguous in index space)
if A.arm.startswith('room'): runs = scene_region_runs(obs, starts, ends, src, int(A.arm[4:]), A.margin, A.min_run)
elif A.arm == 'pooled': runs = segments(np.concatenate([np.concatenate(scene_region_runs(obs, starts, ends, src, j, A.margin, A.min_run)) for j in range(4)]))
elif A.arm == 'full': runs = [np.arange(starts[t], ends[t] + 1) for t in src]
else: raise SystemExit('arm: room0..room3 | pooled | full')
idx = np.concatenate(runs); d = {k: np.asarray(v)[idx] for k, v in train.items()}; last = np.cumsum([len(r) for r in runs]) - 1
d['terminals'] = np.zeros(len(idx), np.float32); d['terminals'][last] = 1; d['terminals'][last - 1] = 1; d['valids'] = np.ones(len(idx), np.float32); d['valids'][last] = 0
ds = HGCDataset(Dataset.create(**d), cfg)
log = dict(cmd=' '.join(sys.argv), commit=commit, start=time.strftime('%Y-%m-%dT%H:%M:%S'), args=vars(A), config=dict(cfg), n_runs=len(runs), n_steps=int(len(idx)), n_source_steps=int(len(obs)), evals=[])
print({k: v for k, v in log.items() if k != 'config'}, flush=True)
ex = ds.sample(1); agent = HIQLAgent.create(A.seed, ex['observations'], ex['actions'], cfg); cpu = jax.devices('cpu')[0]; t0 = time.time()
for step in range(1, A.steps + 1):
    agent, info = agent.update(ds.sample(cfg.batch_size))
    if step % 5000 == 0: print(f'step {step} {time.time()-t0:.0f}s value_loss {float(info["value/value_loss"]):.3f} low_actor_loss {float(info["low_actor/actor_loss"]):.3f}', flush=True)
    if step % A.eval_every == 0 or step == A.steps:
        te = time.time(); ev = jax.device_put(agent, cpu); succ = []
        for task in range(1, 6):
            stats, _, _ = evaluate(ev, env, task_id=task, config=cfg, num_eval_episodes=A.episodes); succ.append(float(np.mean(stats['success'])))
        log['evals'].append(dict(step=step, success=succ, mean=float(np.mean(succ)), time=time.time() - t0)); print(f'EVAL step {step} success {np.mean(succ):.2f} {succ} (eval {time.time()-te:.0f}s)', flush=True)
        open(f'{A.out}/{A.arm}_s{A.seed}_step{step}.msgpack', 'wb').write(flax.serialization.to_bytes(agent.network.params)); json.dump(log, open(f'{A.out}/{A.arm}_s{A.seed}.json', 'w'))
print('DONE', flush=True)
