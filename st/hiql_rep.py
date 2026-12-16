# HIQL with a LEARNED situation space and no shared coordinate frame (owner decision 2026-12-16: test alignment without a given frame).
# Each agent learns phi_j: observation -> R^d from its own data only, through the value V(s, phi(g)) (HIQL's parameterisation, but phi of the
# goal alone, so a node of the abstraction is phi of one situation). The low actor is body-local: pi_l(a | s[2:], phi(w) - phi(s)).
# The high actor lives in the latent: pi_h(phi(w) | phi(s), phi(g)). Nothing here uses x-y as a shared channel; x-y enters only as the raw
# observation of the point body. The server may average phi (arm rep_avg in pilot.py) and nothing else; or nothing (arm rep).
import jax, jax.numpy as jnp, flax
from hiql_xy import HIQLXY, get_config as xy_config
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import MLP, GCActor, GCValue
import optax, flax.linen as nn


class Scalar(nn.Module):
    @nn.compact
    def __call__(self): return self.param('s', lambda k: jnp.asarray(2.0, jnp.float32))


class HIQLRep(HIQLXY):
    def phi(self, s, params=None): return self.network.select('phi')(s, params=params)

    def V(self, s, g, params=None):
        v1, v2 = self.value_heads(s, self.phi(g, params=params), params=params); return (v1 + v2) / 2

    def value_heads(self, s, zg, params=None):
        """metric: V(s, g) = -scale * ||phi(s) - phi(g)|| (both heads equal), so the latent must be an isometry to temporal distance
        (GAS / TMD style). Otherwise the MLP value ensemble of HIQL on (s, phi(g))."""
        if self.config['metric']:
            d = jnp.linalg.norm(self.phi(s, params=params) - zg + 1e-6, axis=-1); v = -jax.nn.softplus(self.network.select('vscale')(params=params)) * d
            return v, v
        return self.network.select('value')(s, zg, params=params)

    def target_heads(self, s, zg):
        if self.config['metric']: return self.value_heads(s, zg)  # no target copy for the metric value (phi is the value)
        return self.network.select('target_value')(s, zg)

    def value_loss(self, batch, grad_params):  # IVL loss of agents/hiql.py with goals encoded by phi; phi gets its gradient here only
        zg_t = jax.lax.stop_gradient(self.phi(batch['value_goals'])); zg = self.phi(batch['value_goals'], params=grad_params)
        n1, n2 = self.target_heads(batch['next_observations'], zg_t); nmin = jnp.minimum(n1, n2)
        q = batch['rewards'] + self.config['discount'] * batch['masks'] * nmin
        t1, t2 = self.target_heads(batch['observations'], zg_t); adv = q - (t1 + t2) / 2
        q1 = batch['rewards'] + self.config['discount'] * batch['masks'] * n1; q2 = batch['rewards'] + self.config['discount'] * batch['masks'] * n2
        v1, v2 = self.value_heads(batch['observations'], zg, params=grad_params)
        loss = self.expectile_loss(adv, q1 - v1, self.config['expectile']).mean() + self.expectile_loss(adv, q2 - v2, self.config['expectile']).mean()
        info = {'value_loss': loss, 'v_mean': ((v1 + v2) / 2).mean()}
        if self.config['iso']:  # local isometry: one environment step = one unit of latent distance, and 25 steps (the subgoal horizon) at most 25 units
            step = jnp.linalg.norm(self.phi(batch['next_observations'], params=grad_params) - self.phi(batch['observations'], params=grad_params) + 1e-6, axis=-1)
            far = jnp.linalg.norm(self.phi(batch['high_actor_targets'], params=grad_params) - self.phi(batch['observations'], params=grad_params) + 1e-6, axis=-1)
            iso = ((step - 1.0) ** 2).mean() + (jax.nn.relu(far - self.config['subgoal_steps']) ** 2).mean(); loss = loss + self.config['iso'] * iso; info['iso'] = iso
        if self.config['equi']:  # action-equivariant latent: the latent displacement over one step is predicted from the body's own action and proprioception alone,
            # so a latent displacement means the same move wherever the agent is (a position-invariant direction field, which the body-local controller needs).
            # h is private per agent (bodies and action maps differ); phi may be averaged by the server.
            dz = self.phi(batch['next_observations'], params=grad_params) - self.phi(batch['observations'], params=grad_params)
            pred = self.network.select('equi')(jnp.concatenate([batch['actions'], batch['observations'][..., 2:]], -1), params=grad_params)
            equi = ((dz - pred) ** 2).sum(-1).mean() + ((jnp.linalg.norm(dz + 1e-6, axis=-1) - 1.0) ** 2).mean()  # unit speed keeps phi from collapsing onto h = 0
            loss = loss + self.config['equi'] * equi; info['equi'] = equi
        return loss, info

    def low_in(self, s, w):  # w is a raw subgoal state here; low_in_z takes a latent subgoal (graph readout)
        return s[..., 2:], jax.lax.stop_gradient(self.phi(w) - self.phi(s))
    def low_in_z(self, s, zw): return s[..., 2:], zw - self.phi(s)

    def high_actor_loss(self, batch, grad_params):
        exp_a = self.high_weights(batch['observations'], batch['high_actor_goals'], batch['high_actor_targets'])
        zs, zg, zw = [jax.lax.stop_gradient(self.phi(batch[k])) for k in ('observations', 'high_actor_goals', 'high_actor_targets')]
        dist = self.network.select('high_actor')(zs, zg, params=grad_params); loss = -(exp_a * dist.log_prob(zw)).mean()
        return loss, {'actor_loss': loss}

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        hs, ls = jax.random.split(seed); zs = self.phi(observations)
        zw = self.network.select('high_actor')(zs, self.phi(goals), temperature=temperature).sample(seed=hs)
        a = self.network.select('low_actor')(observations[..., 2:], zw - zs, temperature=temperature).sample(seed=ls)
        return jnp.clip(a, -1, 1)

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        rng = jax.random.PRNGKey(seed); rng, init_rng = jax.random.split(rng); ad = ex_actions.shape[-1]; d = config['rep_dim']
        ex_z = jnp.zeros(ex_observations.shape[:-1] + (d,), jnp.float32)
        mk_v = lambda: GCValue(hidden_dims=config['value_hidden_dims'], layer_norm=config['layer_norm'], ensemble=True)
        nets = dict(phi=(MLP((*config['phi_hidden_dims'], d), layer_norm=config['layer_norm']), (ex_observations,)),
                    value=(mk_v(), (ex_observations, ex_z)), target_value=(mk_v(), (ex_observations, ex_z)), vscale=(Scalar(), ()),
                    equi=(MLP((128, 128, d)), (jnp.concatenate([ex_actions, ex_observations[..., 2:]], -1),)),
                    low_actor=(GCActor(hidden_dims=config['actor_hidden_dims'], action_dim=ad, state_dependent_std=False, const_std=config['const_std']), (ex_observations[..., 2:], ex_z)),
                    high_actor=(GCActor(hidden_dims=config['actor_hidden_dims'], action_dim=d, state_dependent_std=False, const_std=config['const_std']), (ex_z, ex_z)))
        net_def = ModuleDict({k: v[0] for k, v in nets.items()}); params = net_def.init(init_rng, **{k: v[1] for k, v in nets.items()})['params']
        network = TrainState.create(net_def, params, tx=optax.adam(learning_rate=config['lr']))
        p = network.params; p['modules_target_value'] = p['modules_value']
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config(rep_dim=2, metric=False, iso=0.0, equi=0.0):
    c = xy_config(); c.agent_name = 'hiql_rep'; c.rel_low = True; c.rep_dim = rep_dim; c.phi_hidden_dims = (256, 256); c.metric = metric; c.iso = iso; c.equi = equi; return c
