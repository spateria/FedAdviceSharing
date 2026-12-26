# HIQL with an oracle shared subgoal space: subgoals are raw states (x-y in pointmaze) instead of a learned phi([s; w]).
# Value, low-actor and high-actor losses follow ogbench/impls/agents/hiql.py (commit 6eda274). Changes:
#   1. No goal_rep network. Value V(s, g) and low actor pi_l(a | s, w) take raw goals; high actor pi_h(w | s, g) outputs a raw state.
#   2. Optional teaching term: high-actor AWR on pooled (situation, goal, subgoal) triples from other agents,
#      weighted by the sender's advantage weight and masked by the receiver's own reachability test V_r(s, w) >= thr.
#   3. Optional rel_low: the low actor sees only body-local input: proprioception s[2:] and the relative subgoal w[:2] - s[:2],
#      never the absolute x-y position. The subgoal space is then the only map-level abstraction.
import jax, jax.numpy as jnp, flax, ml_collections
from agents.hiql import HIQLAgent
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCValue
import optax


class HIQLXY(HIQLAgent):
    def chan(self, x):
        """Shared channel of a state: x-y (leading dims) in mazes, or config['chan'] indices times config['chan_scale'] (scene).
        A vector that already has the channel's width (a graph node centre) is returned as is."""
        c = self.config['chan']
        if c is None: return x[..., :2]
        if x.shape[-1] == len(c): return x
        return x[..., jnp.asarray(c)] * jnp.asarray(self.config['chan_scale'], jnp.float32)

    def low_in(self, s, w):
        if self.config['rel_low']:
            rel = self.chan(w) - self.chan(s)
            if self.config['chan'] is None: return s[..., 2:], rel  # mazes: body-local input, never the absolute position
            return (self.obj_mask(s, rel) if self.config['obj_local'] else s), rel  # scene: full state, or object-local (obj_mask)
        return s, w

    def obj_mask(self, s, rel):
        """Object-local input: an object's state entries are zeroed unless the relative channel step moves that object (|step| > 0.05).
        The controller then sees the arm, the step, and the object the step names, and nothing about the other objects, so a skill
        learnt in one object configuration (room) is the same function in every other."""
        idx = jnp.arange(s.shape[-1]); m = jnp.ones_like(s)
        for cidx, (a, b) in self.config['obj_groups']:
            moves = (jnp.max(jnp.abs(rel[..., jnp.asarray(cidx)]), axis=-1, keepdims=True) > 0.05).astype(s.dtype)
            m = jnp.where((idx >= a) & (idx < b), moves, m)
        return s * m

    def high_in(self, s, g):  # high_xy: the high-level policy lives in the shared channel (x-y in, x-y subgoal out), so one architecture fits every body
        if self.config['high_xy']: return s[..., :2], g[..., :2]
        return s, g

    def high_target(self, w): return w[..., :2] if self.config['high_xy'] else w

    def V(self, s, g, params=None):
        v1, v2 = self.network.select('value')(s, g, params=params); return (v1 + v2) / 2

    def low_actor_loss(self, batch, grad_params):
        if 'own_observations' in batch:  # share_states arm: the low actor only sees the agent's own transitions (the ones with actions)
            batch = {k[4:]: v for k, v in batch.items() if k.startswith('own_')}
        adv = self.V(batch['next_observations'], batch['low_actor_goals']) - self.V(batch['observations'], batch['low_actor_goals'])
        exp_a = jnp.minimum(jnp.exp(adv * self.config['low_alpha']), 100.0)
        dist = self.network.select('low_actor')(*self.low_in(batch['observations'], batch['low_actor_goals']), params=grad_params)
        lp = dist.log_prob(batch['actions']); loss = -(exp_a * lp).mean()
        return loss, {'actor_loss': loss, 'adv': adv.mean(), 'bc_log_prob': lp.mean()}

    def high_weights(self, s, g, w):
        adv = self.V(w, g) - self.V(s, g); return jnp.minimum(jnp.exp(adv * self.config['high_alpha']), 100.0)

    def high_actor_loss(self, batch, grad_params):
        exp_a = self.high_weights(batch['observations'], batch['high_actor_goals'], batch['high_actor_targets'])
        dist = self.network.select('high_actor')(*self.high_in(batch['observations'], batch['high_actor_goals']), params=grad_params)
        loss = -(exp_a * dist.log_prob(self.high_target(batch['high_actor_targets']))).mean(); info = {'actor_loss': loss}
        if 'pool_s' in batch:
            reach = (self.V(batch['pool_s'], batch['pool_w']) >= self.config['reach_thr']).astype(jnp.float32)
            pdist = self.network.select('high_actor')(*self.high_in(batch['pool_s'], batch['pool_g']), params=grad_params)
            pl = -(batch['pool_wt'] * reach * pdist.log_prob(self.high_target(batch['pool_w']))).sum() / (reach.sum() + 1e-6)
            loss = loss + self.config['pool_coef'] * pl; info.update(pool_loss=pl, pool_accept=reach.mean())
        return loss, info

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        hs, ls = jax.random.split(seed)
        w = self.network.select('high_actor')(*self.high_in(observations, goals), temperature=temperature).sample(seed=hs)
        a = self.network.select('low_actor')(*self.low_in(observations, w), temperature=temperature).sample(seed=ls)
        return jnp.clip(a, -1, 1)

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        rng = jax.random.PRNGKey(seed); rng, init_rng = jax.random.split(rng)
        od, ad = ex_observations.shape[-1], ex_actions.shape[-1]
        if config['rel_low']: low_ex = (ex_observations, ex_observations[..., list(config['chan'])]) if config['chan'] is not None else (ex_observations[..., 2:], ex_observations[..., :2])
        else: low_ex = (ex_observations, ex_observations)
        assert not config['high_xy'] or config['rel_low'], 'high_xy needs rel_low: the low actor must accept a 2-d subgoal'
        high_ex, high_dim = ((ex_observations[..., :2], ex_observations[..., :2]), 2) if config['high_xy'] else ((ex_observations, ex_observations), od)
        mk_v = lambda: GCValue(hidden_dims=config['value_hidden_dims'], layer_norm=config['layer_norm'], ensemble=True)
        nets = dict(value=(mk_v(), (ex_observations, ex_observations)), target_value=(mk_v(), (ex_observations, ex_observations)),
                    low_actor=(GCActor(hidden_dims=config['actor_hidden_dims'], action_dim=ad, state_dependent_std=False, const_std=config['const_std']), low_ex),
                    high_actor=(GCActor(hidden_dims=config['actor_hidden_dims'], action_dim=high_dim, state_dependent_std=False, const_std=config['const_std']), high_ex))
        defs = {k: v[0] for k, v in nets.items()}; args = {k: v[1] for k, v in nets.items()}
        net_def = ModuleDict(defs); params = net_def.init(init_rng, **args)['params']
        network = TrainState.create(net_def, params, tx=optax.adam(learning_rate=config['lr']))
        p = network.params; p['modules_target_value'] = p['modules_value']
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    from agents.hiql import get_config as base
    c = base(); c.agent_name = 'hiql_xy'; c.reach_thr = -33.0; c.pool_coef = 1.0; c.rel_low = False
    c.high_xy = False; c.high_alpha = 3.0; c.low_alpha = 3.0  # pointmaze-medium-navigate settings from impls/hyperparameters.sh
    c.chan = None; c.chan_scale = None  # None: x-y channel (mazes); scene_regions.configure(c) sets the object channel
    c.obj_local = False; c.obj_groups = None  # object-local low-actor input (scene): groups of (channel indices, observation slice) set by scene_regions.configure
    return c
