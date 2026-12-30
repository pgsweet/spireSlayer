# Boss replay overnight results

Mixed V10 run `823134075269537` completed December 30, 2026. It started
from [Forecast update 2,500](forecast-2500.md), copied the policy and
reset predictions and optimizer state. Learning rate 0.00003. This was a
single training run with a different replay sampler and another 100,000
campaigns. It cannot isolate the effect of replay sampling from additional
training. All new evidence is from the simulator.

## Frozen comparison

**Try Boss replay update 2,400 in Live Play first.** It had the best
observed win count among these three policies. Confirm the lead on
fresh seeds before using it as a training baseline.

**The final checkpoints are effectively tied on these maps.** Boss replay
won 51 campaigns that Forecast lost and lost 48 that Forecast won. Both
won 21. The change was +0.3 percentage points, with an approximate 95%
interval of −1.6 to +2.2 points. The interval uses paired differences
clustered by seed across the two starts. It measures variation across
maps, excluding variation between training runs.

| Policy | Act 1 clears | Act 3 entries | Final boss visits | Wins |
| --- | ---: | ---: | ---: | ---: |
| Forecast 2,500 | 841 | 579 | 382 | 69 |
| Boss replay 2,400 | 874 | 612 | 437 | 93 |
| Boss replay 2,500 | 858 | 586 | 398 | 72 |

The [evaluation](../tests/check_v10.py) uses positions 951–1,000 and
901–950 of each of five groups with draw 73001. The two panels cover
500 distinct development seeds, each played in Overgrowth and Underdocks.
The sealed panel remains unused. The [reader](../tests/analyze_focused_reset.py)
checks actor, host, draws, seed set and result evidence. The final models
both had 1,000 valid campaigns. Local results are in `runs/dec30-forecast-2500/`
and `runs/dec30-boss-replay-2500/`.

| Subset of 500 campaigns | Forecast wins | Boss replay wins |
| --- | ---: | ---: |
| First panel | 40 | 52 |
| Second panel | 29 | 20 |
| Overgrowth | 37 | 33 |
| Underdocks | 32 | 39 |

The two area rows split the same 1,000 campaigns as the two panel rows.
On the second panel Boss replay went 3/68 against Queen and 0/54 against
Test Subject. On the first it went 14/65 and 6/73 respectively.

### Previous full assessment

I checked Boss replay 2,400 because it won 13/100 on its rotating
assessment versus 7/100 at 2,500. Those assessments used different maps.
On the same 1,000 development campaigns, all valid, 2,400 won 44 and
49 across the two panels. It won 54 Overgrowth and 39 Underdocks
campaigns. The entire net advantage over 2,500 came from Overgrowth.
The result files are under `runs/dec30-boss-replay-2400/`.

It won 93/437 final fights (21.3%), including 53/144 against Aeonglass,
28/153 against Queen and 12/140 against Test Subject. Its lead in total
wins was +2.1 points over Boss replay 2,500 (paired 95% interval −0.1
to +4.3) and +2.4 over Forecast 2,500 (+0.2 to +4.6). These intervals
do not account for looking at multiple checkpoints. The strongest
evidence is for increased final boss visits, up 5.5 points relative
to Forecast (+1.5 to +9.5). These are development results.

## Where campaigns ended at update 2,500

Of the 1,000 Boss replay campaigns, 142 ended in Act 1, 272 in Act 2,
188 in Act 3 before its boss, and 326 at the final boss. The last fight
converted at 72/398 (18.1%), almost exactly Forecast's 69/382 (18.1%).
The three extra wins came alongside 16 more final boss visits.

| Boss | Forecast wins / visits | Boss replay wins / visits | Boss replay with at least 60 entry HP |
| --- | ---: | ---: | ---: |
| Kaiser Crab | 166/236 | 156/232 | 145/199 |
| Knowledge Demon | 230/239 | 233/240 | 194/196 |
| The Insatiable | 183/221 | 197/234 | 176/200 |
| Aeonglass | 44/123 | 49/138 | 47/118 |
| Queen | 15/131 | 17/133 | 17/109 |
| Test Subject | 10/128 | 6/127 | 6/99 |

Test Subject and Queen account for 237 of the 326 final boss losses.
The Test Subject decline is descriptive. On the 68 cases where both
policies reached that boss, Forecast won five and Boss replay won four.
The simulator already supports revival. The [live pause](plan.md#live-route-and-prompt-checks)
was separate. The saved HP change cannot distinguish phase progress
across revivals.

On the 200 cases where both reached the final boss, Forecast won 44 and
Boss replay won 45. Average entry HP was 80.94 versus 80.64, relics
14.09 versus 13.97, and cards 31.02 versus 33.88. The later decks had
414 copies of Perfected Strike versus 281 and 341 Pommel Strikes versus
217. These counts describe the decks that reached the boss. They do not
show that taking or skipping a card would have changed the outcome.

## Learning and generalization

Each row includes five assessments of different saved policies. Each
assessment uses 100 recurring and 100 rotating campaigns. Rotating
seeds change between assessments, with the exact same schedule for both
training runs. The 5,000 full assessments in Boss replay were valid,
including one verified abandonment. The separate introductory Act 1
panel had 4,863/5,000 clears and finished at 50/50.

| Updates | Training wins / 20k | Recurring wins / 500 | Rotating Act 1 clears | Act 3 entries | Final bosses | Wins / 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–500 | 1,133 | 35 | 426 | 286 | 181 | 28 |
| 501–1,000 | 1,369 | 40 | 415 | 270 | 180 | 29 |
| 1,001–1,500 | 1,725 | 27 | 418 | 293 | 197 | 36 |
| 1,501–2,000 | 1,703 | 36 | 429 | 286 | 194 | 44 |
| 2,001–2,500 | 1,783 | 47 | 440 | 323 | 244 | 53 |

Forecast's last five rotating checks had 440 Act 1 clears, 291 Act 3
entries, 213 final fights and 30 wins. Boss replay improved on the same
maps, especially against Queen (18/79 versus 5/73). For the last five
checks, recurring wins (9.4%) did not exceed rotating wins (10.6%).
There is little evidence here of memorizing the recurring panel.
The final update alone won 9 recurring and 7 rotating campaigns. These
small assessments fluctuate and do not identify the strongest checkpoint.

## Decisions at update 2,500

A separate frozen [turn check](../tests/check_turns.py) used the same
400 mixed training draws as [the previous comparison](forecast-2500.md#frozen-behavior-check),
schedule 2376003. Every draw matched. Policies can encounter different
hands and menus. The counts below refer to decisions, not unique fights.
Forecast's additional quiet-turn counters are from the trace-matched
repeat in `runs/quiet-turns-2376003/`.

| Opportunity | Forecast 2,500 | Boss replay 2,500 |
| --- | ---: | ---: |
| Defend with an estimated Strike finish | 18/320 (5.6%) | 3/269 (1.1%) |
| Defend on the one-energy subset | 4/40 | 1/39 |
| Defend with quiet intent | 1,517/13,730 (11.0%) | 1,429/13,089 (10.9%) |
| Quiet Defend with another card playable | 494/12,604 (3.9%) | 526/12,111 (4.3%) |
| Quiet Defend with an Attack available | 371/11,973 | 385/11,454 |
| Heal at full HP with Smith available | 14/302 (4.6%) | 24/375 (6.4%) |
| Gold groups taken | 4,475/7,754 (57.7%) | 4,611/7,877 (58.5%) |

Of 1,429 quiet Defends, 903 (63.2%) had only basic Defends playable.
In 900 of those 903, the model had already played another card. A potion
or End Turn could still be legal. Printed Strike damage is an estimate.
One of the three Defends at an estimated finish still led to a win
before the next player turn. Gold includes choices linked to other rewards.

Late training rows can give a different impression. The last 500 updates
took gold in 290,577/397,112 groups (73.2%) and healed at full HP in
913/17,517 opportunities (5.2%). Gold fell from 74.6% to 66.0% over the
last two 25-update windows. Preserve the distinction between changing
training policies and the frozen actor.

A separate [synthetic probe](../src/behavior_probe.py) helps distinguish
simple and multi-card finishes. On exact single-Strike hands, the final
policy's mean probability of starting with Strike rose from 90.1% to
94.0%. On exact two-Strike hands it fell from 78.25% to 65.55%. Those
are first-action probabilities over 36 constructed positions per
scenario. They do not measure the completion of a two-card sequence.

## Replay and cost

Training recorded 7,713 wins across 100,000 campaigns and 41,776,099
decisions. Of 30,000 planned comparisons, 17,362 reached their target
and all 17,362 verified. Forecast verified 18,650. Boss replay increased
Act 3 boss comparisons from 2,066 to 4,775 and reduced Act 2–3 card
comparisons from 3,574 to 1,050. Across all combat comparisons, 396
changed the fight result, 2,193 changed whether the fight was won that
turn and 4,047 changed HP loss. The categories overlap.

CUDA wall time was 6 h 54 min 26 s, up 4 min 48 s. Setup took 16.06 s
and the first update took 15.78 s. Warm updates averaged 9.49 s versus
9.37 s (+1.3%). The 95th percentile was 12.71 s. Evaluations used
18 min 26 s. Four primary slots needed replacement. The original cases
were excluded from scoring.

| Update | Area | Seed | Draw | Reason |
| ---: | --- | --- | ---: | --- |
| 640 | Underdocks | SPIREZ1729 | 1409353740 | Unconfirmed death or revival after Breakthrough |
| 922 | Underdocks | SPIREZ6635 | 1409398868 | Unconfirmed first player decision on Act 3 room entry |
| 1,166 | Overgrowth | SPIREZ4861 | 1409437915 | Action budget exhausted |
| 1,289 | Underdocks | SPIREP458 | 1409457584 | Unconfirmed death or revival after Bloodletting |

## Next experiment

1. Record which Test Subject phases the model reaches and where it dies.
   Verify native downing and revival evidence before interpreting phase
   damage. Keep this diagnostic separate from scoring.
2. Compare alternative legal lines on real simulator states where two
   Strikes could end the fight. Verify actual outcomes, including relics
   and potions, and include controls one HP outside lethal range.
3. Compare a more balanced mix of card and boss replay against the current
   sampler from one identical starting policy. Keep twelve attempts,
   the same campaign schedule and both starting areas. Track verified
   pairs, boss entry decks, full-health rests and unlinked gold separately.
   Use a new development panel before choosing a winner. Keep the sealed
   final test separate.
