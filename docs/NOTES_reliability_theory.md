# Reliability-weighted merge: formal statement (draft, UNCHECKED by a person; rule 5 of CLAUDE.md applies)

Written 2026-12-19 00:00 SGT at the owner's "fix all" decision on the quality-bar memo. Form follows the robust-aggregation papers in the notes (Gaucher et al. ICML 2025: a sufficient condition and an impossibility statement; Yang et al. ICML 2025: the clean-case cost stated as a number). Every claim below is to be checked by the owner before it enters the paper. Terms: a *sender* is an agent that contributes a map (nodes and edges over the shared channel). A sender *holds* an edge (a, b) when its map has nodes at both a and b after the merge. An edge is *confirmed* when at least two senders report it. The *honest contradiction rate* is the share of a clean sender's edges that are unconfirmed although another clean sender holds them (measured, not assumed).

## Setting

n senders send maps over one shared channel. The server merges nodes within radius r and collects, per merged edge, the set of reporters and the set of holders. f of the n senders are *faulty*: a faulty sender may report edges it never traversed (false edges), at any cost, between any of its nodes. The remaining n - f are *honest*: every edge they report was traversed in their data. Nothing else is known about which sender is which.

The rule (Section 3.4 of the outline). For each sender, the violation rate is the share of its reported edges that are unconfirmed while another sender holds them (plus edges touching unsupported nodes). Senders with rate above tau are *untrusted*. Strict variant: every edge that only untrusted senders report is dropped; multi-sender costs take the median over reporters.

## Proposition 1 (sufficient condition: the strict rule returns a map that contains every true edge and no false edge)

Assume: (A1) *coverage*: every true edge of the merged map is held by at least two honest senders and reported by at least one honest sender, so in particular each region has at least two honest senders; (A2) *honest consistency*: the honest contradiction rate is below tau, that is, each honest sender's share of unconfirmed held edges is at most tau; (A3) *faulty excess*: each faulty sender reports false edges at a rate above tau among the edges it reports, and every false edge is held by at least one honest sender (false edges join nodes the faulty sender has, and by A1 honest senders hold those nodes too); (A4) the false edges of different faulty senders do not coincide (two faulty senders do not confirm each other's false edges), or f = 1.

Then: (i) every faulty sender is untrusted and every honest sender is trusted; (ii) the strict rule drops every false edge; (iii) no true edge is dropped; (iv) the cost of every edge reported by two or more senders is the median over its reporters, which under A1 and f < number of honest reporters of that edge lies within the honest range.

Sketch. (i) An honest sender's violations are its unconfirmed held edges, at most tau by A2, so it is trusted. A faulty sender's false edges are each unconfirmed (A4) and held by an honest sender (A3), so they count as violations; by A3 its rate exceeds tau and it is untrusted. (ii) A false edge is reported only by its faulty sender (A4), which is untrusted by (i), so the strict rule drops it. (iii) A true edge is reported by at least one honest sender (A1), who is trusted by (i); the strict rule keeps every edge with a trusted reporter. (iv) Immediate from the median.

Remarks on the assumptions, with the measured numbers that stand in for them: A2 measured as the clean senders' violation rates, 0.00 to 0.12 on the mazes (point and ant, 10 senders, 3 seeds) and 0.00 to 0.01 on puzzle, against tau = 0.35; A3 measured as the faulty senders' rates, 0.49 to 0.69 at false-edge level 1.0 (as many false as real edges), so the margin on either side of tau is at least 0.14; A4 is why the first, non-strict rule failed (two faulty senders in one region confirmed each other, 0.58 point / 0.31 ant against 0.94 / 0.96 strict; see STATUS 2026-12-17). A1 is the overlap the method needs anyway for the merge.

## Proposition 2 (impossibility: what no server rule on the messages can do)

(a) *Majority*: if f is at least half of the senders holding an edge, no rule that uses only the messages can tell a false edge reported by the f faulty holders from a true edge reported by the honest holders: the two message sets are the same up to relabelling of senders. In particular with one honest and one faulty sender in a region, a false edge reported by the faulty sender and a true edge reported by the honest sender are indistinguishable. (b) *Single reporter*: a true edge held by exactly one sender (no overlap) is indistinguishable from a false edge of that sender; any rule that drops unconfirmed edges loses it, and any rule that keeps them keeps the false ones. So the rule needs A1 (two honest holders per true edge), which is the overlap requirement, and it cannot work with f at or above the honest count in any region.

Sketch. Both statements are symmetry arguments: construct two worlds with identical messages and different ground truth (which sender is faulty, or whether the single-reporter edge is real). A deterministic function of the messages gives the same output in both worlds and is therefore wrong in one of them.

## Proposition 3 (clean-case cost)

With no faulty sender, the strict rule can drop a true edge that is reported by one sender and held by another (an honest contradiction), and it flags no sender as long as A2 holds. The cost is therefore at most the honest contradiction rate times the number of single-reporter edges. Measured: 0 faulty senders, point 0.89 plain against 0.93 strict, ant 0.93 against 0.94, puzzle 0.99 against 1.00 (no loss within noise, because the dropped edges are redundant where coverage is dense). This is the row Yang et al. (ICML 2025) make mandatory: a robust rule must state what it costs when nothing is wrong.

## What a reviewer will ask, and the answer in the data

1. "tau is tuned." tau = 0.35 was fixed from one smoke run before the experiments (STATUS 2026-12-17 13:50) and never changed across bodies, mazes and puzzle; the measured gap between honest (at most 0.12) and faulty (at least 0.49) rates leaves the whole interval 0.12 to 0.49 as valid tau.
2. "Colluding faulty senders." A4 fails when two faulty senders in one region report the same false edge; Proposition 2(a) says this is impossible to detect once they are the majority of holders, and the first rule's failure (0.58 / 0.31) is the empirical face of it; the strict rule survives it only while an honest sender still holds the edge and does not report it, which raises the faulty senders' rates.
3. "Krum and vote baselines." Multi-Krum needs f; majority vote per edge drops true edges that one of two holders reports (Table 3 baselines, running 2026-12-19). The rule needs neither f nor a per-edge majority, only A1 to A3.
