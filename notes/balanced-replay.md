# Choosing a starting policy for Balanced replay

December 31, 2026. Use **Boss replay update 2,400** for the next
[overnight warm start](../README.md#v10-balanced-replay). It reached the
final boss more often than the latest checkpoint and won more campaigns
in each starting area. A lead in final win rate is still uncertain.
These are simulator results. Live play remains a separate test.

## New development panel

The [earlier comparison](boss-replay-2500.md) used 500 development seeds.
This check used 250 different seeds, positions 851–900 in each of five
groups, draw 73001, with one previous run. Each policy played every seed
once in Overgrowth and once in Underdocks. All 1,500 campaigns were valid.
The final 500-map panel was left untouched.

| Policy | Act 1 clears | Act 3 entries | Final bosses reached | Wins | Overgrowth wins | Underdocks wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forecast 2,500 | 409 | 278 | 177 | 35/500 | 18/250 | 17/250 |
| Boss replay 2,400 | 438 | 313 | 235 | 49/500 | 22/250 | 27/250 |
| Boss replay 2,500 | 426 | 265 | 179 | 33/500 | 13/250 | 20/250 |

Compared with 2,500, the earlier checkpoint won 41 campaigns that
2,500 lost and lost 25 that 2,500 won. The paired difference in win rate
was +3.2 percentage points (approximate 95% interval −0.1 to +6.5).
The difference in final boss visits was +11.2 points (+5.9 to +16.5).
Against Forecast the differences were +2.8 points (−0.7 to +6.3) and
+11.6 points (+5.9 to +17.3), respectively. Intervals use the sample
standard error of paired differences averaged within each seed across
both areas. They exclude variation between training runs.

## Test Subject

Boss replay 2,400 won 29/96 against Aeonglass, 8/60 against Queen and
12/79 against Test Subject. Only count a form transition with the
matching enemy and the expected native down and revival evidence.
These diagnostics cannot alter rewards, action probabilities or kills.

| Policy | Tracked / visits | Reached phase 2 | Reached phase 3 | Deaths by phase 1 / 2 / 3 | Tracked wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forecast 2,500 | 63/69 | 63 | 41 | 0 / 22 / 36 | 5 |
| Boss replay 2,400 | 68/79 | 68 | 47 | 0 / 21 / 39 | 8 |
| Boss replay 2,500 | 56/59 | 55 | 37 | 1 / 18 / 31 | 6 |

Of the 11 untracked visits at 2,400, four were wins. The tracked subset
can differ from the full set. Use all 79 visits for win rate and the
68 measured sequences to investigate where fights broke down.

The initial comparison stopped when an older process rejected a new
worker's phase fields. A full repeat used the same reader everywhere.
All 750 completed Overgrowth cases from the initial attempt matched by
seed after removing only the added phase fields. The table counts the
complete repeat once. The verified cases and actor hashes are in
`runs/dec31-verified/`. The recovery copy is in
`runs/boss-replay-2500-before-balanced/`. Keep both outside Git.

## Isolated timing check

Five CUDA updates per arm used the same 2,400 policy and disposable
schedule 2456003. All 40 initial campaign records and all 200 seed and
draw slots matched. Both learners reloaded exactly without replacements.
A separate 16-game check repeated the same campaigns across worker reuse,
with and without replay. It reproduced eight comparisons.

| Sampler | Setup | First update | Mean of next four | Verified / attempts | Act 3 boss pairs | Later card pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Boss replay | 12.48 s | 22.05 s | 11.06 s | 36/60 | 11 | 3 |
| Balanced replay | 12.72 s | 17.36 s | 10.54 s | 43/60 | 8 | 12 |

The 4.6% lower warm time is a small sequential sample. This checks
cost and replay coverage only. Timings exclude restoring and verifying
the separate stores. The pilot starts directly from an archived 2,400
learner, while the dashboard checks the retained actor inside the 2,500
history during the first update. No scheduled assessments ran in five
updates. At this warm rate with the previous run's assessment time, allow
around 7½ to 8 hours for 2,500 updates. Local records are in
`runs/dec31-balanced-2456003/`.

The separate matched Act 1 speed test passed the 50× requirement.
Build and verification took 5.489 s. Fresh processes took 39.308 s,
the first pooled batch 4.510 s, and median warm evaluation 0.609 s
(64.55×). Median warm Act 1 training including breeding and saves was
0.920 s. Trace equality and checkpoint reload passed. These timings
cover a different workload from the full campaign CUDA updates above.

## Check the next run

Balanced replay changes the sampling mix. In expectation, each 12
attempts now include 4.5 final boss and 2.25 later card targets compared
with 6 and 0.75 in Boss replay. Actual verified counts depend on the
decisions the policy reaches. Check both the training trends and
rotating assessments before comparing a retained policy against the
exact policy it started from.

Use the following after training is idle. It reads the active learner,
verifies its recorded parent and compares both frozen policies on the
same development maps. Choose a new output folder each time.

```powershell
$run = (Invoke-RestMethod http://127.0.0.1:8766/api/benchmarks).ppo
.\.venv\Scripts\python.exe -B -W error -m tests.check_replay_progress --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --history runs/simulator-dashboard --run-id $run.run_id --update $run.update --folder runs/balanced-vs-parent
```
