# OGFleet

Four robots live in four parts of one world. Their bodies differ, their data is private, and no robot has seen the whole world. Each must still reach goals anywhere. **What should they send each other?**

OGFleet is a benchmark for that question. It splits ten [OGBench](https://github.com/seohongpark/ogbench) datasets into regions, gives each agent its own body, and scores every agent on the whole world.

## Start

```bash
conda create -n ogfleet python=3.10 -y && conda activate ogfleet
bash setup.sh                 # packages, OGBench code, then a check of your machine
python ogfleet.py demo        # the whole pipeline, tiny: checks the install, not the numbers
```

## One setting, end to end

```bash
python ogfleet.py train  point-medium --seed 0                    # four region agents and the centralised agent
python ogfleet.py eval   point-medium --seed 0 --method map       # merged map, with every control
python ogfleet.py eval   point-medium --seed 0 --method value     # value map
python ogfleet.py eval   point-medium --seed 0 --method centralised-value
python ogfleet.py report point-medium
```

Datasets download by themselves on first use. Start with `point-medium`: its data is 20 MB. Add `--dry` to see the commands without running them.

## The ten settings

| Setting | World | What crosses regions | Status |
| --- | --- | --- | --- |
| `point-medium`, `ant-medium` | medium maze | routes | solved by composition |
| `ant-medium-stitch`, `humanoid-medium-stitch` | medium maze, short trajectories | routes no trajectory holds | open for value methods |
| `humanoid-medium` | medium maze, weak controller | routes | open |
| `ant-large`, `ant-giant` | bigger mazes | long routes | open |
| `puzzle-3x3` | lights-out, 512 boards | button effects | solved by composition |
| `puzzle-4x4` | lights-out, 65,536 boards | button effects; no data reaches the goals | maps cannot solve it, values can |
| `puzzle-4x5` | lights-out, 1,048,576 boards | button effects | unsolved |

`python ogfleet.py list` prints the exact datasets and budgets. `settings.json` is the definition.

## Test your own method

```python
from ogfleet import Fleet

fleet = Fleet('point-medium', seed=0)
for agent in fleet.agents:              # four agents, one region each
    agent.data                          # private: observations and actions in this agent's own body
    agent.channel(agent.data['observations'])   # shared: position in a maze, lights on a puzzle

def act(agent_index, obs, goal_obs):    # your controller
    ...
print(fleet.evaluate(act))              # per task, per agent, mean, worst agent
```

`fleet.pooled` is the centralised agent's data. Pass `pooled=True` to `evaluate` to score it.

## Five rules for a fair number

1. Say what crosses the server, in bytes per agent.
2. Report the centralised agent first.
3. Score every agent on all five tasks, 50 episodes each. Report the mean **and the worst agent**.
4. Report the same agents without sharing.
5. Mark baselines you reimplemented, and report the failures.

## Where things are

| File | What it does |
| --- | --- |
| `ogfleet.py` | every command above, and the `Fleet` interface |
| `settings.json` | the ten settings |
| `st/pilot.py` | trains the private agents |
| `st/graph_eval.py` | builds, merges and follows maps |
| `st/vstitch.py`, `st/vstitch_puzzle_n.py` | build and follow the value map (mazes, puzzles) |
| `st/regions.py`, `st/puzzle_regions.py` | the region splits and the bodies |
| `BENCHMARK.md` | full protocol, known ceilings, every method compared so far |

A new world needs one adapter file like `st/regions.py`. See the end of `BENCHMARK.md`.
