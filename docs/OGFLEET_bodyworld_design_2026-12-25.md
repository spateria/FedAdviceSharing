# OGFleet body world: design (25 Dec 2026)

**Purpose.** In the current mazes every body can use every corridor, so a lesson true for one body is true for all. Here that is false.

## World
OGBench's medium maze, with two doors on its ring of 12 cells. Coordinates are (row, column).

| Door | Where | Size | Ball (radius 0.55) | Ant |
| --- | --- | --- | --- | --- |
| Gap | cell (3, 3) | 1.2 wide | fits | does not fit |
| Beam | cell (6, 2) | underside 0.8 above the floor | does not fit | fits |

Neither body is a subset of the other. Every goal is reachable for both. The ball is smaller than OGBench's point (0.7), because that size has the least margin at the gap.
The humanoid is left out of version 0: it passes gaps only 60 to 80% of the time, and 80% with no door.

## Tasks (length in cells)
| Task | Ball | Ant | What it tests |
| --- | --- | --- | --- |
| 1 | 4 | 10 | the short way is the gap |
| 2 | 9 | 17 | the short way is the gap |
| 3 | 8 | 4 | the short way is the beam |
| 4 | 7 | 5 | the short way is the beam |
| 5 | 5 | 5 | control: no door on the way |

## Design check (trained low-level controllers, 20 tries per task, one controller seed)
Measured success following each route. Source: `subgoal_teaching/results/bodyworld/check_{ball,ant}.json`; door sizes from `results/passage/`.

| Body | Its own route, tasks 1 to 5 | The other body's route, tasks 1 to 5 |
| --- | --- | --- |
| Ball | 1.00 1.00 1.00 1.00 1.00 | 0.00 0.00 0.00 0.00 1.00 |
| Ant | 0.85 0.90 0.95 1.00 1.00 | 0.05 0.00 0.00 0.00 1.00 |

This checks the world, not any learning method. Routes were given.

## Fleets
- **Paired (8 agents):** each quadrant has one ball and one ant. Every body's evidence exists somewhere in the fleet. The question is whether a method keeps bodies apart where they differ and shares where they agree.
- **Single (4 agents):** ball, ant, ant, ball in quadrants 0 to 3. The ball in quadrant 0 has recorded the gap open; the ant in quadrant 2 has recorded the beam open. The ant in quadrant 1 and the ball in quadrant 3 receive a lesson that is false for their body, and nobody in the fleet has a recording that says so. They can only find out by trying. This is the setting for learning from broken promises.

## Recordings (made 25 Dec 2026, `subgoal_teaching/data/bodyworld/`)
Ant: 5000 training and 500 validation episodes of 201 steps (1,005,000 training steps), following OGBench's stitch recipe. Ball: 13,600 training and 1,360 validation episodes that end on arrival (mean 75 steps, 1,020,371 training steps). The ball's first recording used 201 steps too; it arrived after about 75 and waited at the goal for 63% of the data, which put its median move over 25 steps at 0.24 units. It was replaced before any result (kept in `first_recording_with_waiting/`). Training uses 402,000 source steps per body (2000 ant, 5358 ball trajectories). No recording crosses a door that is closed to its body.
Crossings of a door inside each quadrant's recordings (quadrants overlap by 2 units on each side; `results/bodyworld/coverage.json`):

| Quadrant | Ball, gap | Ant, beam |
| --- | --- | --- |
| 0 | 3232 | 0 |
| 1 | 0 | 0 |
| 2 | 1000 | 479 |
| 3 | 0 | 0 |

## Arms
Centralised per body (reported first); alone; merged map; value map over all agents; value map over the same body only; averaged channel-only value; possible-only map; broken promises (none, own, fleet, fleet with the wrong body's failures included, random).

## Predictions, written before any training
1. Paired: merging everybody's lessons scores at most 0.3 on tasks 1 to 4 for the body whose door is closed on the short way, and at least 0.8 on task 5.
2. Paired: same-body lessons only scores at least 0.7 on tasks 1 to 4. If so, the paired fleet is solved by a simple rule, and only the single fleet is an open problem.
3. Single: every arm without trips scores at most 0.3 on the tasks whose short way is closed.
4. Single: fleet-shared broken promises beats own-only by at least 0.1 after five rounds. If not, sharing failures does not pay here.
5. Single: giving an ant's failures to a ball as if they were its own closes the gap for the ball, and lowers its tasks 1 and 2 by at least 0.3.

## Runs
Training launched 25 Dec 23:10 (ant) and 23:18 (ball): `scripts/jobs_doors_train.txt`, `scripts/jobs_doors_ball2.txt`. First scores at 10 episodes per task: `scripts/st_doors_eval.sh` (waits for the checkpoints). Broken-promise arms: none, own, body (failures shared within a body), fleet (shared with everyone), random.

## Rules
Three seeds, 50 episodes, per agent with the worst one, and the no-join noise control. Failure of any prediction is reported.

## Limits
Two doors, one maze, two bodies. The ant's recordings use our own controller, because OGBench's expert is not released with its code. Recordings never try a closed door.
