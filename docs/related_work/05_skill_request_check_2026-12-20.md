# Literature check: skill requests between agents (2026-12-20)

Question: are these three ideas new? (1) an agent asks for help when its own plan hits a link it cannot do; (2) the server picks teachers using the shared map; (3) a small student policy travels to teachers and is trained on their private data. Search: web, abstracts only, one pass. Not a full survey.

| Idea | Nearest prior work | Verdict |
| --- | --- | --- |
| 1. Ask when not competent | Action advising: Torrey and Taylor 2013; student-initiated advising (Ilhan et al.); Da Silva et al. survey "Agents teaching agents". Robots asking for help: Chung et al. 2017 (introspection in multi-robot teams); Basich et al. (competence-aware autonomy); "Ask, Reason, Assist" (arXiv 2509.23506, peers broadcast help requests). | Not new. Only the thing asked for (a skill for one map link) differs. |
| 2. Pick teachers by capability | ICSR 2016 "Help Me!" (task matched to a capable remote robot); Ask, Reason, Assist (helpers answer by capability). | Mostly not new. Routing by a learned shared map was not found. |
| 3. Student travels to private data | FedDFKD (IEEE 10650725, "delivery model" trained on each client's data, then aggregated, no public data; page not readable, from search snippet); FedKGD and SCCD (distillation without public data); FedHPD (AAMAS 2025, shares action distributions); SKILL, Ge et al. TMLR 2023 (agents share small task modules plus anchors, receivers plug them in); Fleet-Merge, Wang et al. ICLR 2024 (merges same-architecture robot policies). | Not new as a mechanism. |
| Split shared high level and per-body low level | Hejna, Abbeel and Pinto, ICML 2020 (PMLR 119). | Must be cited in the current paper. |

Conclusion: no single piece is new. Only the combination is, and it is a systems composition that reviewers would call incremental. Not for the ICML 2027 paper.

Correction (owner, 2026-12-20): P-FedSkill (arXiv 2611.33707, Nov 2026) is concurrent, not prior work. Removed from the table. Owner rule: a concurrent preprint is not cited unless accepted before camera-ready.
