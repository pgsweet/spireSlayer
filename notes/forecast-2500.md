# Forecast overnight results

Completed December 30, 2026. Forecast run `181004427499397` reached
the 2,500-update limit. It started from Focused run `1344261900747977`
update 2,000 through the previous policy retained by Tactical update
100. The warm start copied the actor and reset the optimizer and value
predictions. Learning rate 0.00003. The game rules and legal masks
were unchanged. All results here are simulator results.

## Frozen comparison

**Use Forecast 2,500 as the reference for the next experiment.** It
won 69/1,000 against 23/1,000 for Focused 2,000. Most of the gain
came after Act 1. The win difference was positive on both panels and
in both starting areas. Testing the live game and fixing the
[gold regression](#frozen-behavior-check) are higher priorities than
starting another long job. See the [proposed experiments](next-steps.md#before-the-next-training-run).

| Frozen policy | Valid | Act 1 clears | Act 3 entries | Final bosses | Wins |
|---|---:|---:|---:|---:|---:|
| Focused 2,000 | 1,000 | 821 | 459 | 252 | 23 |
| Forecast 2,400 | 999 | 844 | 568 | 366 | 56 |
| Forecast 2,500 | 1,000 | 841 | 579 | 382 | 69 |
| Final four-policy mean | 1,000 | 868 | 565 | 373 | 58 |

Used [frozen evaluation](../tests/check_v10.py) in separate restricted
workers on two disjoint development panels. Each used 50 positions
per group (951–1000, then 901–950), five groups, both starting areas
and draw 73001. This gives 500 distinct seeds and 1,000 campaigns
per policy. Prior comparisons have used these development maps.
No sealed final maps were opened. The mean combines snapshots 2,425,
2,450, 2,475 and 2,500 in equal proportions. No model changed during
evaluation. Each panel was verified against its host, actor, seed list
and draw. Data remain local in `runs/dec30-forecast-2500/`.

One of 4,000 runs was invalid. At Forecast 2,400, Underdocks
`SPIREQ3112` had an unconfirmed death or revival on Act 1 end turn,
step 265. Exclude the case for comparisons to 2,400. The full 1,000
apply to other comparisons. Two Focused runs ended in confirmed
abandonments and count as non-wins.

| Pair on the same maps | Focused wins | Forecast 2,500 wins |
|---|---:|---:|
| First panel / 500 | 13 | 40 |
| Second panel / 500 | 10 | 29 |
| Overgrowth / 500 | 10 | 37 |
| Underdocks / 500 | 13 | 32 |

The area split and panel split describe the same campaigns. Forecast
won 64 cases that Focused did not, while Focused won 18 that Forecast
did not. The paired difference is +4.6 percentage points (approximate
95% interval +2.9 to +6.3). Act 1 clears changed by +2.0 points
(−0.9 to +4.9), Act 3 entries by +12.0 (+8.2 to +15.8) and final
boss visits by +13.0 (+9.5 to +16.5). Intervals use the standard
error of paired differences clustered by seed across starting areas.
They describe map variation within this comparison. They do not
measure variation from a different training run.

Compared with 2,400, Forecast 2,500 gained 1.3 points for wins on
999 shared cases (−0.6 to +3.2). Against averaging it gained 1.1
points (−0.9 to +3.1). Neither advantage is conclusive. Averaging
cleared more first acts but delivered fewer campaign victories.

### Final fights on the matched maps

| Boss | Focused wins / visits | Forecast wins / visits | Forecast wins with at least 60 entry HP |
|---|---:|---:|---:|
| Kaiser Crab | 104/202 | 166/236 | 156/205 |
| Knowledge Demon | 196/212 | 230/239 | 189/192 |
| Insatiable | 159/210 | 183/221 | 174/204 |
| Aeonglass | 17/83 | 44/123 | 43/98 |
| Queen | 4/92 | 15/131 | 14/108 |
| Test Subject | 2/77 | 10/128 | 9/104 |

Forecast won 18.1% of final fights versus 9.1% for Focused. Queen and
Test Subject account for 234 of Forecast's 313 final boss losses.
Average HP at entry was 77–78 and average deck size 31–32 for all
three final bosses. Compare combat and deck preparation within each
encounter before drawing conclusions about specific cards.

## Training and validation

The 100,000 training campaigns included 4,664 wins and 76 verified
abandonments. The model made 40,175,047 decisions. The last 20,000
campaigns produced 1,277 wins (6.39%) against 595 (2.98%) in the first
20,000. These changing policies sampled training maps. Use frozen
comparisons to judge playing strength.

Each row below aggregates five assessments of different checkpoints,
one every 100 updates. Each assessment has 100 recurring campaigns
and 100 rotating campaigns. The rotation uses 50 seeds in both areas
per assessment, disjoint across this run. The recurring panel repeats
the same cases. The introductory Act 1 checks are separate.

| Updates | Training wins / 20k | Recurring wins / 500 | Rotating Act 1 clears / 500 | Act 3 entries | Final bosses | Wins |
|---|---:|---:|---:|---:|---:|---:|
| 1–500 | 595 | 23 | 406 | 245 | 148 | 14 |
| 501–1,000 | 820 | 23 | 404 | 238 | 142 | 24 |
| 1,001–1,500 | 886 | 22 | 417 | 256 | 150 | 20 |
| 1,501–2,000 | 1,086 | 28 | 413 | 264 | 165 | 20 |
| 2,001–2,500 | 1,277 | 29 | 440 | 291 | 213 | 30 |

All 5,000 full-campaign assessments were valid, including four verified
abandonments on recurring maps. Separately the introductory policy won
4,879/5,000 Act 1 checks, 49/50 at the end. That easier setup cannot
estimate mixed full-run strength.

The final five rotating assessments improved on the first five by
9.2 percentage points for Act 3 entry, 13.0 points for final boss visits
and 3.2 points for wins. The last five recurring and rotating win rates
were close (5.8% and 6.0%). There is little evidence here of fitting
only the recurring seeds. This is one training schedule on development
maps. It cannot isolate the effect of the Forecast objective or measure
live game transfer.

At update 2,400 the same policy won 12/100 recurring and 3/100 rotating.
At 2,500 it won 5/100 recurring and 11/100 rotating. A single panel
would give opposite advice depending on which one was chosen.

## Where the losses occur

Of the last 500 rotating campaigns, 60 ended in Act 1, 89 in Act 2,
78 in Act 3 before the boss and 183 at the final boss. Of those
213 final fights, 30 were won. Both starting areas contributed to
the improvement in depth. Overgrowth reached the final boss 105/250
times and won 14. Underdocks reached it 108/250 times and won 16.

| Last 500 rotating campaigns | Wins / visits | Wins with at least 60 entry HP |
|---|---:|---:|
| Aeonglass | 21 / 81 | 21 / 67 |
| Queen | 5 / 73 | 5 / 63 |
| Test Subject | 4 / 59 | 3 / 46 |

This gap persists even in higher-HP entries. HP alone does not explain
it. The cohorts also differ in deck, relics and route. In Act 2 the
Kaiser Crab was the hardest boss (72/115) compared with the Insatiable
(94/117) and Knowledge Demon (125/131). Missing damage measurements in
multi-enemy rooms must stay missing.

## Decisions and alternatives

Changing training policies in the last 500 updates of each run produced
the following counts. The hands and maps differ. A Strike finish uses
printed damage against a single enemy without powers. Relics and on-play
effects can change the actual result. Quiet choices include known
non-damaging intents when a basic Defend was legal. Gold measures reward
groups resolved, including linked choices.

| Decision | Focused | Forecast |
|---|---:|---:|
| Defend at estimated Strike finish | 9,097/21,982 (41.4%) | 1,342/16,994 (7.9%) |
| Defend on quiet intent | 81,172/617,644 (13.1%) | 72,471/654,107 (11.1%) |
| Rest at full HP | 739/12,292 (6.0%) | 1,218/15,868 (7.7%) |
| Gold taken | 249,904/359,858 (69.4%) | 278,598/390,270 (71.4%) |

In the stricter one-energy subset with no free plays, X costs or usable
potions, Forecast chose Defend 370/2,379 times in its first 500 updates
and 206/2,390 in its last 500. None of those last 206 ended in a win
that cycle, versus 2,158/2,184 other choices. These are observations
of different states. Replay identical hands to measure avoidable misses.

On an identical synthetic attack prompt, the final policy assigned
90.1% to Strike at exact damage and 87.7% one HP short. Focused assigned
31.0% and 28.1%. This suggests increased aggression, with little extra
separation at the damage threshold. In high-HP controls Forecast still
assigned 62.0% to Defend against a defending enemy and 5.4% against a buff.
Keep printed damage and probe identities out of policy inputs and labels.

Of 30,000 targeted attempts, 18,652 reached a choice and 18,650
alternatives verified. Of 11,367 combat pairs, 2,139 changed who won
that turn, 178 changed who won the fight and 3,310 changed HP loss.
These categories can overlap. The run included 2,066 Act 3 boss pairs,
3,574 late deck pairs (8.7 per elapsed minute) and 562 full-HP rest
pairs. A reached alternative can have the same result. Unreached
targets are distinct from failed verification.

## Reliability and cost

CUDA wall time was 6 h 49 min 39 s, including 18 min 43 s in
assessments. Setup took 17.05 s, the first update 17.73 s, mean warm
9.37 s and p95 12.63 s. Mean time per update included 6.35 s for
rollouts, 2.63 s for learning, 0.23 s waiting on replay and 0.11 s
saving. Total throughput including assessments was 244 training
campaigns per minute.

Three failed training slots were replaced. Each was an unconfirmed
turn-one Act 3 death. Reproduce these before changing what qualifies
as terminal evidence.

| Update | Area | Seed | Draw | Last transition |
|---:|---|---|---:|---|
| 1,606 | Underdocks | SPIREZ1316 | 512258744 | Card choice done, Play phase |
| 1,843 | Underdocks | SPIREZ7249 | 512296648 | Elite entry, Start phase |
| 2,268 | Overgrowth | SPIREZ0339 | 512364655 | Elite entry, Start phase |

The two rejected alternatives were at 1,544 and 1,690. The error log
also records an unresolved Colorless Potion reward and an unconfirmed
Hemokinesis death or revival. Preserve the difference between these
errors and the three primary replacements. Do not score a partial
fight or turn a missing prompt into a legal action.

## Frozen behavior check

[The turn diagnostic](../tests/check_turns.py) replayed schedule
2376003 for ten 40-game batches per frozen learner. All 400 draw
keys matched (394 distinct training seeds). This measures behavior
under the rollout sampler, separately from independent campaign
evaluation. The models encounter different hands and menus along
the same scheduled draws.

| Decision | Focused 2,000 | Forecast 2,500 | Difference in percentage points |
|---|---:|---:|---:|
| Defend at estimated Strike finish | 234/490 (47.8%) | 18/320 (5.6%) | −42.1 |
| Defend in one-energy subset | 30/66 (45.5%) | 4/40 (10.0%) | −35.5 |
| Defend on quiet intent | 2,411/13,092 (18.4%) | 1,517/13,730 (11.05%) | −7.4 |
| Rest at full HP | 3/260 (1.2%) | 14/302 (4.6%) | +3.5 |
| Gold taken | 5,772/7,351 (78.5%) | 4,475/7,754 (57.7%) | −20.8 |

Forecast won that cycle on 0/4 strict Defends and 36/36 other choices.
Four cases cannot establish a general rule. The gold regression is
much larger than the rest change. Approximate paired 95% intervals
using differences in ratio influence values grouped by seed were
−22.7 to −18.9 points for gold and +0.5 to +6.4 for rest.

The final 25 training updates took 57.6% of gold groups after 68.7%
in the preceding 25. The last 500 updates conceal this late change.
Compare the same real menus across the final five retained policies
and split free pickups from linked choices before revising the
objective. No move label or forced gold pickup follows from this test.

```powershell
$game="D:\Steam\steamapps\common\Slay the Spire 2"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_turns --isolated-simulator $game --history runs/ppo-baseline-1344261900747977-u2000 runs/ppo-baseline-181004427499397-u2500 --run-id 2376003 --batches 10 --folder runs/forecast-turn-repeat
```

## Defend when another card was playable

Repeated the [frozen behavior check](#frozen-behavior-check) with the
[new counters](../README.md#defend-with-no-incoming-attack). Each of
800 campaign traces and all original counters matched the earlier logs.
The replay used six simulator workers and two replay encoders. Local
output is in `runs/quiet-turns-2376003/`. No training history was edited.

| Quiet decision context | Focused 2,000 | Forecast 2,500 |
|---|---:|---:|
| Defend with another card playable | 1,726/12,293 (14.04%) | 494/12,604 (3.92%) |
| Defend with only basic Defends playable | 685/799 (85.7%) | 1,023/1,126 (90.9%) |
| Defend with any Attack available | 1,630/11,852 | 371/11,973 |
| Defend with another Skill available | 283/3,605 | 116/4,274 |
| Defend with a Power available | 75/1,299 | 56/1,385 |
| Defend with an estimated Strike finish | 107/211 | 13/160 |
| Defend with a possible block synergy | 20/100 | 12/64 |

Forecast had only basic Defends playable in 1,023/1,517 (67.4%) of
its quiet Defends. It had already played a card on 1,019 of those
1,023 occasions. End Turn or a potion could still be legal. Of the
1,517 Defends, two were the only observed card play, 92 were first
among multiple plays, 421 were in the middle and 1,002 were last.
Alternatives and order answer different questions. A final play can
still have alternatives, and multiple copies of Defend may be legal.

The 3.92% rate measures selection when there was another card available.
It cannot measure motive or whether a different play would have won.
Use the underlying states for a future counterfactual replay.
