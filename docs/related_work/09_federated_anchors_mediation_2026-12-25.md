# Literature check: shared anchors and server mediation in a federation (2026-12-25)

Question (owner): has landmark alignment been done in a federation, where the server mediates what an agent wants to know and what an agent can publish? One pass: 4 web searches, 3 sources read in part by a subagent. Not a full survey; not person-checked.

| Work | What it does | What it does not do |
| --- | --- | --- |
| FedQHD, arXiv 2605.29002 (RL) | Server sends anchor states; clients with different encoders return Q-values on them; server averages. Remark 1 mentions clients in distinct regions (enlarge the anchor set) | Bodies not discussed; average only; no requests |
| FedLPD, github.com/moyueming/FedLPD (RL, recommendation; README only) | Server matches behavioural anchors, picks queries where policies disagree, relays peers' answers; receiver accepts or rejects | One shared environment; no composition; clients do not ask |
| Sheaf-based FRL, arXiv 2608.10016 (partly read) | Pairwise alignment on shared pilot inputs | Not RL; no server |
| FedFM 2210.07615, FedSA 2501.05496, FLIC 2301.11447 (snippets) | Anchors align clients' features | Not RL |
| Modulating masks, arXiv 2305.10997 (snippet) | Agents query each other for task knowledge | Moves policy masks |

Verdict: anchors in a federation exist, in RL too. Server-side query selection exists. Not found: disjoint regions + different bodies + the server COMPOSING answers through shared points + requests and publishing decided by the composed route. FedQHD and FedLPD must be cited if the learned channel or mediation enters the paper; FedQHD is also the published relative of the averaged channel-only value baseline. See 05 for skill requests (mechanism not new).
