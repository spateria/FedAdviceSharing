# Literature check: a fleet that shares broken promises (2026-12-25)

Idea: agents publish hops as claims ("from here I reach there in n steps"); when a hop fails in use it is withdrawn for the whole fleet, across bodies. Five web searches, snippets only, not a full survey, not person-checked.

| Work | Close because | Missing |
| --- | --- | --- |
| STRANDS, arXiv 1604.04384 | Logs success and duration of every edge traversal, learns success probabilities online, plans around failures | One robot, own failures |
| Lifelong Topological Visual Navigation, arXiv 2110.08488 | Removes spurious edges after failures | One robot |
| Dynamic topological graphs, arXiv 2310.08396 | Edge costs per robot class, inspection reveals the true cost | Not learned from failures |
| Promise Theory (Burgess), arXiv 0810.3294, 2604.10505 | The name and the kept / broken / trust vocabulary | No reinforcement learning. Cite if the word "promise" is used |
| Fleet world memory (DEV Community blog series, not peer reviewed) | Argues for shared traversability with per-robot costs | No method or results seen |
| Zhang-style symbols on demand, arXiv 1905.00517 | Builds symbols from physical states when coordination needs them | Not private data, not failures |

Verdict: withdrawing failed edges is NOT new for one robot, and sharing maps across bodies is active work. Not found: private learned value estimates as falsifiable claims, corrected across bodies without sharing data, with a measured count of failures needed. The bold part (words invented and kept by use) had no close match in one search.

Concurrent, not prior work (owner rule: not cited unless accepted before camera-ready, no weight in the verdict): SemBridge, arXiv 2612.22314 (Dec 2026). Different bodies share landmarks and routes; no cost per body, no learning from failures, no shortest paths.
