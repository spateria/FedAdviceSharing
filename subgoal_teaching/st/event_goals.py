# Event goals for the scene domain. Play data keeps the objects still most of the time, so HIQL's low-actor goal s_{t+k}
# (k = subgoal_steps) gives the relative-channel low actor a zero channel displacement for most samples: it never learns
# which arm motion produces which object change (pooled reference with --rel_low: 0.04 after 1M steps; without: 0.24 at 100k).
# Here the low actor's goal (and the high actor's target) is the first state, within max_steps, whose shared channel has moved
# more than eps from the current one; if the channel stays still, the state max_steps ahead (clipped to the trajectory end).
import numpy as np
from utils.datasets import HGCDataset

class EventHGCDataset(HGCDataset):
    def set_events(self, chan, eps, max_steps):
        n = len(chan); t = np.arange(n); final = self.terminal_locs[np.searchsorted(self.terminal_locs, t)]
        evt = np.minimum(t + max_steps, final); found = np.zeros(n, bool)
        for k in range(1, max_steps + 1):
            idx = np.minimum(t + k, final); moved = (np.linalg.norm(chan[idx] - chan, axis=1) > eps) & ~found
            evt[moved] = idx[moved]; found |= moved
        self.evt = evt; self.event_frac = float(found.mean()); self.event_gap = float(np.median((evt - t)[found])) if found.any() else float('nan')
        return self

    def sample(self, batch_size, idxs=None, evaluation=False):
        if idxs is None: idxs = self.dataset.get_random_idxs(batch_size)
        batch = super().sample(batch_size, idxs, evaluation)
        ev = self.evt[idxs]; batch['low_actor_goals'] = self.get_observations(ev)
        # high-level target: the event state, but never past the high-level goal (HIQL clips s_{t+k} at the goal the same way)
        final = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        std_target = np.minimum(idxs + self.config['subgoal_steps'], final)
        # the standard target s_{t+k} equals the stored high_actor_targets only for in-trajectory goals beyond t+k; keep HIQL's
        # choice whenever the event lies past that target's own clip, i.e. only replace when the stored target is the plain s_{t+k}
        same = np.all(np.isclose(batch['high_actor_targets'], self.get_observations(std_target)), axis=-1)
        batch['high_actor_targets'] = np.where(same[:, None], self.get_observations(np.where(same, ev, std_target)), batch['high_actor_targets'])
        return batch
