# What changed during mixed V8 training?

**Overgrowth got worse while Underdocks gained ground.** Measure transfer
in each starting area before increasing training length. Keep the full
learner around each comparison point to isolate the effect of resetting
optimizer and value estimates. The original update 500 has only its actor.

## Paired frozen comparison

The [recovered panels](plan.md#mixed-recovery-and-v9) use draw 73001 and
the same five prefixes of 50 seeds in each area. Exclude the five unresolved
games at 2,500 from **both** sides of each comparison. Each row below
counts the same valid map and area combinations at both updates.

| Area | Update | Games | Act 1 boss reached | Act 1 cleared | Act 3 reached | Final boss reached | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overgrowth | 500 | 249 | 214 | 178 | 51 | 15 | 1 |
| Overgrowth | 2,500 | 249 | 198 | 142 | 44 | 14 | 0 |
| Underdocks | 500 | 246 | 204 | 132 | 36 | 13 | 1 |
| Underdocks | 2,500 | 246 | 212 | 148 | 48 | 8 | 0 |

Overgrowth lost **14.5 percentage points** on Act 1, falling in all five
prefixes. On 73 maps only the earlier policy cleared, versus 37 only the
later one. Both boss entry and conversion declined. Underdocks gained
**6.5 points**, improving in four prefixes (42 earlier-only clears and
58 later-only). Two-sided exact paired tests on discordant maps give
p = 0.00077 and p = 0.133 respectively. These are exploratory results
on previously inspected groups. The two areas share seeds. Reserve fresh
maps for the final check. The small win count cannot settle which policy
is stronger across the full campaign.

## Training trajectory

Run `4060282957518679` completed 100,000 training campaigns. Each row
contains 500 consecutive updates of 40 valid games, half per area.
The policy changes after each update. The last column pools the five
recurring mixed evaluations in that window. These reuse maps and omit
invalid outcomes. The separate introductory panel is excluded.

| Updates | Overgrowth Act 1 | Underdocks Act 1 | Act 3 reached | Wins | Mean fitness | Mixed check Act 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–500 | 58.36% | 46.50% | 2,599 | 38 | 463.0 | 280/499 |
| 501–1,000 | 65.52% | 61.21% | 3,836 | 38 | 539.5 | 317/497 |
| 1,001–1,500 | 65.35% | 61.91% | 3,229 | 24 | 527.0 | 295/495 |
| 1,501–2,000 | 67.76% | 65.51% | 4,033 | 37 | 561.7 | 328/481 |
| 2,001–2,500 | 65.55% | 65.50% | 4,000 | 41 | 557.4 | 303/482 |

The endpoint decline is larger than the change in rolling performance.
This history cannot distinguish overfitting, checkpoint variability and
changes in area-specific strategy. The simulator fixes came after the run,
so the training history still includes substitutions for the old failures.

### Exploration and combat decisions

| Updates ending at | Mean entropy (nats) | Mean KL | Heal at full HP | Gold taken | Defend with quiet intents | Defend with possible Strike kill |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 0.878 | 0.00423 | 98.9% | 71.9% | 16.6% | 32.6% |
| 1,000 | 0.846 | 0.00472 | 99.5% | 80.2% | 16.2% | 39.7% |
| 1,500 | 0.844 | 0.00497 | 99.6% | 78.8% | 11.7% | 35.5% |
| 2,000 | 0.825 | 0.00505 | 99.8% | 64.0% | 13.6% | 37.4% |
| 2,500 | 0.835 | 0.00523 | 99.6% | 54.5% | 11.0% | 35.3% |

Entropy and KL are unweighted means of the optimizer reports. They depend
on the decision mix. The [behavior counters](../src/training/decision_stats.py)
pool actual opportunities. In the last window the policy healed on
6,713/6,740 full-HP opportunities offering both Heal and Smith, took
149,624/274,402 gold groups, and chose Defend on 53,841/487,424 quiet
opportunities and 9,151/25,891 possible finishes. The finish estimate
uses one or two Strikes against one enemy and can miss other effects.
These are individual decisions, sometimes several per turn.

The [fixed combat probes](../src/behavior_probe.py) also show a distinction
between recognizing intent and recognizing lethal damage. Averaged across
the last 20 assessments, Defend probability was 88.0% against attack and
5.2% against buff. Strike probability was 38.8% at exact lethal and 35.8%
one HP short. For two Strikes the difference was only 28.2% versus 27.1%.
High-confidence healing was present even in the first window. A single
global exploration statistic misses these differences.

### Outcome incentives

Observed [fitness](../src/training/act_reward.py) ranges were 6.3–317.8
for deaths in Act 1, 432.3–792.7 in Act 2, 860.6–1,236.0 in Act 3 and
1,245.0–1,455.0 for wins. Every win outranked every loss in this sample.
Only 178 campaigns supplied a positive win target. The same 200-point
bonus applies to clearing any act. PPO assigns incremental rewards and
uses [advantage estimates](../src/training/ppo.py) with decay 0.97.
A residual 100 decisions later has about 4.8% direct weight, with further
credit dependent on learned values. Noncombat estimates count menu
decisions and pool intervening combat rewards. Test whether matched
alternative outcomes improve credit before changing reward weights.

## Where campaigns ended

Of the 62,317 games entering Act 2, 33,108 reached its boss and 17,697
cleared it. Kaiser Crab accounted for 7,529 of 15,411 losses in those
boss rooms. Of the 17,697 Act 3 entries, 4,654 reached the final boss.
Only 178 won (3.82% of final boss visits). These are historical training
encounters across changing policies and repeated maps.

| Boss | Defeated / reached | Conversion |
| --- | ---: | ---: |
| Kaiser Crab | 2,970 / 10,499 | 28.3% |
| Knowledge Demon | 9,301 / 11,755 | 79.1% |
| The Insatiable | 5,426 / 10,854 | 50.0% |
| Aeonglass | 115 / 1,477 | 7.8% |
| Queen | 35 / 1,706 | 2.1% |
| Test Subject | 28 / 1,471 | 1.9% |

### Card, deck and relic associations

Use a common point in each run to limit survival bias. The 84,026 Act 1
boss visits include the [entry deck](../src/training/boss_stats.py)
and [relics seen on the way](../src/training/campaign_metrics.py).
Compare the probability of clearing that boss with and without an item
in the same boss, 500-update window, ten-HP band and five-card deck-size
band. Weight each difference by the number with the item in that stratum.
Drop strata without a comparator. The script reports tags with at least
2,000 comparable visits. Examples follow.

| Item | Clears / comparable visits with item | Adjusted difference |
| --- | ---: | ---: |
| Primal Force | 6,344 / 6,852 | +15.94 pp |
| Anger | 44,147 / 55,405 | +12.73 pp |
| Stampede | 13,954 / 16,803 | +12.18 pp |
| Breakthrough | 1,983 / 3,045 | −8.51 pp |
| Pantograph | 2,639 / 3,280 | +10.59 pp |
| Strike Dummy | 4,869 / 5,773 | +9.59 pp |
| Mercury Hourglass | 2,714 / 3,270 | +8.88 pp |
| Amethyst Aubergine | 2,300 / 3,417 | −5.70 pp |

Decks of 15–19 cards cleared 39,073/53,381 (73.2%) and decks of 20–24
cleared 21,798/28,355 (76.9%), before adjustment. These comparisons
cannot identify optimal picks or deck size. Different offers, upgrades,
player HP, route choices, other items and repeated seeds can affect the
result. Relics can disappear before the fight. Avoid using any item
statistics as action labels. Branch from the same actual offer and measure
subsequent outcomes to investigate causality.

## Reproduction

Run the [read-only analysis](../tests/analyze_mixed.py) at the project
root with the verified historical backup and recovered panel files.
No simulator or live game is involved. The printed window counters sum
500 update metrics and 20 synthetic probes per row.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.analyze_mixed --history runs/ppo-baseline-4060282957518679-u2500 --panels runs/mixed-analysis-4060282957518679
```

## Matched training experiment

The [isolated runner](../tests/check_learning.py) starts with only the
mixed update-500 actor. The four learners share one fresh optimizer and
value initialization, copied into separate processes. At 100 updates each
receives 4,000 verified campaigns with a common schedule. Only invalid
slots use reserve maps. Every 25 updates it writes a round-trip checked
learner to a new experimental directory. Run each command in order from
the project root, using a new path for each replication.

```powershell
$env:PYTHONPATH = (Resolve-Path runs/torch-prototype).Path
$game = "D:\Steam\steamapps\common\Slay the Spire 2"
$folder = "runs/learning-repeat"
$source = "runs/ppo-baseline-4060282957518679-u2500"
foreach ($mode in 'control','verify','rate','outcomes','branches','evaluate','reset','predictions') {
    .\.venv\Scripts\python.exe -B -u -W error -m tests.check_learning --folder $folder --isolated-simulator $game --history $source --mode $mode --backend cuda
    if ($LASTEXITCODE) { throw "Check failed in $mode" }
}
.\.venv\Scripts\python.exe -B -m tests.analyze_learning --folder $folder
```

The [method](../CODE_BIBLE.md#isolated-learning-experiments) changes one
factor in each arm. Evaluation uses the five previously inspected 50-map
prefixes per area. The reference and all four final policies are frozen
before evaluation. The fresh final panel stays separate. The reset check
replays the exact next control batch after updates 25, 50 and 75, measuring
one update of policy drift and the recurring mixed campaign check.
The prediction check uses the original actor on 40 maps outside the
four arms' completed batches. The historical actor may have seen those maps.
The outcomes measured there reflect the reference policy's future choices.

For a rate-only replication, keep the setup variables above and choose a
new run ID and folder. Use the same ID for each command in that replication.
Adjacent run IDs shuffle the maps but reuse 39 of 40 primary action draws
per update. Check all 32,000 possible draws per run, including reserves.
The first command below checks the original and two new schedules. Repeat
the training and assessment commands with the other new ID in its own folder.

```powershell
.\.venv\Scripts\python.exe -B -m tests.analyze_survival --check-schedules 1976002 2016002 2056002
if ($LASTEXITCODE) { throw "Overlapping schedule" }
$id = 2016002
$folder = "runs/learning-$id"
foreach ($mode in 'control','rate') {
    .\.venv\Scripts\python.exe -B -u -W error -m tests.check_learning --folder $folder --isolated-simulator $game --history $source --mode $mode --backend cuda --run-id $id
    if ($LASTEXITCODE) { throw "Check failed in $mode" }
}
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_learning --folder $folder --isolated-simulator $game --mode evaluate --backend cuda --run-id $id --rate-only
if ($LASTEXITCODE) { throw "Evaluation failed" }
.\.venv\Scripts\python.exe -B -m tests.analyze_learning --folder $folder --rate-only
```

After both replications finish, the [survival report](../tests/analyze_survival.py)
checks the saved schedules, source, actors and panel identities. It drops
invalid area and seed pairs across all compared policies, counts the same
frozen source once and reports the results of each learner separately.

```powershell
.\.venv\Scripts\python.exe -B -m tests.analyze_survival runs/learning-1976002 runs/learning-2016002 runs/learning-2056002
```

### Collection results

Run ID 1976002 was used in isolated directories for all four arms.
The initialized learner and first batch of 40 traces matched exactly.
Of 4,000 control slots, 3,996 had the same map and draw for the lower
rate, 3,994 for conditioned predictions and 3,994 for branches. All
differences were reserve replacements. These counts describe the changing
collectors during learning. The frozen policies are assessed separately.

| Training arm | Act 1 clears | Act 3 entries | Wins | Replacements | Median warm update | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V8 control | 2,460 | 660 | 7 | 3 | 5.31 s | 0.00470 |
| Rate 0.00003 | 2,572 | 753 | 9 | 1 | 5.15 s | 0.00142 |
| Conditioned predictions | 2,404 | 601 | 5 | 3 | 5.16 s | 0.00471 |
| Branches | 2,332 | 647 | 6 | 3 | 5.45 s | 0.00468 |

Median times exclude the first update. These CUDA trials include native
collection, learning and periodic experiment saves. Some overlapped with
software tests. The collector lengths also vary. Treat small differences
as approximate. A separate replay check repeated 16 controls and 12
interventions exactly across cold and reused workers.

Of 800 attempted branch slots, 632 reached the preassigned choice.
One alternative failed native validation, leaving 631 completed pairs.
The sampled action scored higher on 237, the alternative on 206 and
188 tied. Of the 631 pairs, 494 were combat decisions, 73 room rewards
and only eight rest decisions. A pair can differ because of consequences
much later in a campaign. These outcomes never authorize a move rule.

| Collector | Gold taken | Defend on quiet turn | Defend at possible Strike finish | Heal at full HP |
| --- | ---: | ---: | ---: | ---: |
| V8 control | 74.2% | 18.2% | 29.1% | 99.4% |
| Lower rate | 75.8% | 17.4% | 26.8% | 99.2% |
| Conditioned predictions | 71.3% | 20.5% | 39.0% | 99.0% |
| Branches | 83.5% | 20.1% | 25.5% | 98.9% |

All four still overwhelmingly chose to heal at full HP. The branching
experiment showed better gold and estimated finish decisions alongside
more quiet defense. These are descriptive opportunity counts from one
training run per configuration, with different hands and offers.

### Frozen comparison after 100 updates

The five policies finished 2,499 of 2,500 evaluation campaigns. One
Overgrowth game with the lower rate returned an unexpected combat end.
Exclude that map in Overgrowth for every policy. The two areas share
the same 250 seed names, leaving 499 comparable area and seed pairs.
This differs from the earlier 495-pair comparison with update 2,500.

| Frozen policy | Overgrowth Act 1 / 249 | Underdocks Act 1 / 250 | Act 1 / 499 | Act 3 reached | Final boss reached | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed V8 update 500 | 178 | 136 | 314 (62.9%) | 91 | 31 | 2 |
| V8 control | 154 | 117 | 271 (54.3%) | 76 | 9 | 0 |
| Rate 0.00003 | 168 | 146 | 314 (62.9%) | 95 | 26 | 4 |
| Conditioned predictions | 150 | 126 | 276 (55.3%) | 75 | 13 | 0 |
| Branches | 160 | 126 | 286 (57.3%) | 69 | 16 | 1 |

Lowering the rate from 0.0001 to 0.00003 produced **43 more Act 1 clears**
than control, up 8.6 percentage points. In Overgrowth it gained 55 games
and lost 41 relative to control. In Underdocks it gained 61 and lost 32.
Against the starting actor, ten fewer Overgrowth clears offset ten more
in Underdocks. The lower rate also reached five fewer final bosses than
the starting actor. Two extra wins are too few to establish an advantage.
Keep update 500 as the reference. Repeat the rate comparison with multiple
independent training schedules before spending a full overnight run on it.

### Prediction check

Each frozen learner predicted outcomes for the same 12,463 decisions in 40
reference-policy games. One unconfirmed death or revival required a reserve.
Each entry is the mean squared error on decisions with that outcome known.
Smaller values are better. Decisions in the same campaign are correlated.

| Policy | Fight | Act | Win | Fight HP | Boss | Five floors | Progress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V8 control | .04598 | .14955 | .0000034 | .02754 | .14646 | .13697 | .02890 |
| Rate 0.00003 | .04236 | .13629 | .0001183 | .02844 | .14680 | .13054 | .02863 |
| Conditioned predictions | .04503 | .14769 | .0001914 | .02748 | .14323 | .13004 | .02841 |
| Branches | .04721 | .18074 | .0000078 | .02788 | .14182 | .15125 | .03764 |

Conditioning on the action reduced six of seven errors relative to control.
It raised win prediction error. The tiny sample of campaigns gives little
evidence for such a rare outcome. The frozen comparison showed only five
additional Act 1 clears and one fewer Act 3 entry than control.

### One-step reset check

At each retained control checkpoint we replayed all 40 next-update traces
and verified their hashes. Each option used those same decisions and
learning draws. The Adam reset kept the learned value estimates. The warm
start kept only the actor and recomputed the learning targets with a
fresh critic. The table reports the mean total variation distance between
old and new action probabilities, expressed as a percentage. Zero means
the probabilities stayed the same.

| Checkpoint | Continue | Reset Adam | Warm start |
| --- | ---: | ---: | ---: |
| 25 | 3.73% | 3.68% | 4.14% |
| 50 | 3.66% | 3.67% | 4.01% |
| 75 | 3.65% | 3.60% | 4.13% |

Resetting Adam alone had little effect on the size of the update. A full
warm start moved the policy farther each time. On the recurring 100-game
panel, the warm starts cleared Act 1 in 68, 58 and 55 games. Continuing
cleared 62/100, 69/100 and 57/99. One Trial Double Down confirmation was
unresolved. The results do not show a consistent benefit from either
reset. They cannot recover what would have happened at mixed update 500,
whose original optimizer state was never saved.

### Separate simulator speed check

The [matched Act 1 benchmark](../README.md#act-1-performance) took 5.745 s
to build and verify, 43.169 s for fresh processes and 4.318 s for the first
pooled batch. Across five repetitions the warm evaluation median was
0.602 s, or 71.73× faster than fresh processes, above the 50× gate.
Warm training including breeding and checkpoint saves took 0.843 s
at the median. Trace comparison and checkpoint reload passed. Use the
[collection table](#collection-results) for three-act PPO timings.

## Independent rate replications

On 2026-12-28, two new schedules each ran 100 updates of control and
the lower learning rate from the same mixed update-500 actor. Verify
the [schedules and panels](#matched-training-experiment) before comparing.
The earlier 1976002 schedule is included for context. We stopped a partial
1976003 control when the schedule check identified overlapping action
draws. It contributes no data here.

All three schedules started from identical learner bytes. No action
draws overlapped across schedules, including the reserves. Within each
schedule the first batch of 40 campaign traces matched exactly. Of 4,000
training slots per arm, the numbers sharing a map and draw with control
were 3,996, 4,000 and 3,997 respectively. Only replacements differed.
The same map can recur in different schedules with different draws.

### Training results

| Schedule | Arm | Act 1 clears | Act 3 entries | Wins | Replacements | Full-HP Heal / offers | Median warm update |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1976002 | Control | 2,460 | 660 | 7 | 3 | 1,368 / 1,377 | 5.31 s |
| 1976002 | Rate | 2,572 | 753 | 9 | 1 | 1,574 / 1,587 | 5.15 s |
| 2016002 | Control | 2,375 | 573 | 5 | 0 | 1,292 / 1,304 | 4.99 s |
| 2016002 | Rate | 2,633 | 746 | 13 | 0 | 1,644 / 1,656 | 5.29 s |
| 2056002 | Control | 2,509 | 681 | 2 | 2 | 1,358 / 1,363 | 5.13 s |
| 2056002 | Rate | 2,648 | 786 | 8 | 1 | 1,727 / 1,737 | 5.38 s |

Each row is a changing policy over 4,000 games. Both rest options were
available in the counted opportunities. Other actions can also be legal.
The new lower-rate runs chose Smith just four times each on those offers.
They took gold on 77.1% and 76.2% of opportunities, versus 68.1% and
70.2% for control. Defend at a possible Strike finish changed from 32.3%
to 29.5% on the first new schedule and from 28.8% to 33.9% on the second.
The lower rate did not consistently improve combat choices. Background
checks overlapped some training, so treat small timing differences cautiously.

### Frozen results across all three schedules

The same 250 map names were played in each starting area for every
policy. The frozen source reproduced exactly on shared valid games.
Of the 4,500 evaluation attempts across three schedules and three actors,
five were invalid. Two failures shared the same area and map. Exclude
all four affected pairs everywhere, leaving 248 per area. The earlier
499-game table has a different comparison set.

| Schedule | Policy | Overgrowth Act 1 | Underdocks Act 1 | All Act 1 | Act 2 boss | Act 3 | Act 3 boss | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | Source | 177 | 134 | 311 | 157 | 89 | 31 | 2 |
| 1976002 | Control | 154 | 115 | 269 | 136 | 75 | 9 | 0 |
| 1976002 | Rate | 167 | 144 | 311 | 169 | 93 | 26 | 4 |
| 2016002 | Control | 144 | 123 | 267 | 111 | 54 | 13 | 1 |
| 2016002 | Rate | 188 | 154 | 342 | 183 | 110 | 37 | 4 |
| 2056002 | Control | 159 | 136 | 295 | 151 | 87 | 15 | 1 |
| 2056002 | Rate | 175 | 143 | 318 | 176 | 92 | 30 | 3 |

Rate 0.00003 beat control 0.0001 on both Act 1 areas, Act 3 entries,
final boss visits and wins on all three schedules. Act 1 clears averaged
65.3% versus 55.8%, with 62.7% for the source. Act 3 entry averaged
19.8% versus 14.5%, with 17.9% for the source. The lower rate matched
the source's 31 final boss visits on average. Each lower-rate policy won
three or four times. These comparisons share maps and a starting actor.
They are evidence for preferring the lower rate over standard training,
with limited evidence of better full campaigns on unseen maps. The fresh
panel stayed sealed.

The 11 lower-rate wins covered nine different area and map combinations
on eight distinct seed names. Only one winning combination was also won
by the source. For Act 1, the numbers of maps won only by the rate policy
versus only by the source were 89 to 89, 100 to 69, and 99 to 92. A similar
aggregate clear rate can hide substantial changes in which maps succeed.

Three invalid evaluations ended unexpectedly after End Turn against a
Fabricator at 1 HP while Ironclad had Thorns. The other two involved
an unconfirmed first player decision after a card choice and Trial
Double Down's abandon confirmation. These are simulator gaps. None
of these outcomes was inferred or counted as a loss.

### Where the lower-rate policies died

| Schedule | Entered Act 3 | Died before boss | Elite deaths / visits | Monster deaths / visits | Final boss wins / visits |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1976002 | 93 | 67 | 36 / 70 | 29 / 391 | 4 / 26 |
| 2016002 | 110 | 73 | 30 / 82 | 40 / 474 | 4 / 37 |
| 2056002 | 92 | 62 | 29 / 63 | 30 / 405 | 3 / 30 |

About two thirds of Act 3 entries ended before the boss. Elite rooms
ended 37–51% of visits, versus 7–8% for Monster rooms. Room exposure
depends on routing and survival. These counts cannot identify the enemy
in an ordinary room or establish the value of avoiding it. In Act 2,
Kaiser Crab conversion ranged from 16/60 to 23/55, while Knowledge Demon
conversion ranged from 48/67 to 57/70. Against Test Subject the policies
won once each. On measured Test Subject losses they removed 29.3%, 17.0%
and 18.8% of starting HP on average (5, 12 and 10 losses). The damage
metric excludes bosses with multiple starting enemies.

## Rest and late-combat experiment

The previous branch experiment sampled only eight rests. The [prompt
experiment](../CODE_BIBLE.md#isolated-learning-experiments) reserves eight
slots per starting area, preselecting a rest or a combat action in Act 2
or Act 3. It uses the same lower rate, 100 updates, starting state and
schedule as the 1976002 rate learner. The only added training signal is
the bounded difference between the two completed returns. The ordinary
learner still receives one on-policy trajectory per slot. An unreachable
prompt and a rejected alternative both supply zero additional credit.
Neither causes the original result to be replaced.

Compare the final policy to the lower-rate learner and the source on
common valid campaign maps. Measure Act 1 clears, Act 3 entries, boss
reach and wins. Separately measure the changing collector's decisions,
the number of alternative plays completed, current-fight survival and
outcomes after the selected prompt. Any single action can change the
entire sequence of future decisions. A change in campaign fitness alone
cannot establish why a particular play helped.

Use the original four-arm folder and setup above. The following commands
add only the new arm and its frozen evaluations. Use a folder without
existing prompt results. The verification replays 16 controls with and
without the intervention and checks the repeated alternatives.

```powershell
$folder = "runs/learning-1976002"
foreach ($mode in 'verify-prompts','prompts','evaluate-prompts') {
    .\.venv\Scripts\python.exe -B -u -W error -m tests.check_learning --folder $folder --isolated-simulator $game --mode $mode --backend cuda --run-id 1976002
    if ($LASTEXITCODE) { throw "Check failed in $mode" }
}
.\.venv\Scripts\python.exe -B -m tests.analyze_prompts $folder
```

Optionally append `--observer` and paths to complete local JSONL observer
logs. For each dispatched rest offering exactly Heal and Smith, the
[offline probe](../tests/analyze_prompts.py) checks the command bindings
and varies only current HP on a copy of that observation. The three
settings are a quarter of maximum HP rounded down, one HP short and full.
These are predictions at fixed states. They provide no live outcome evidence.

### When the rest preference appeared

Two archived observer sessions from the [overnight audit](plan.md#live-v8-audit)
contained 47 dispatched rest offers with exactly Heal and Smith. The old
live actor took Heal on all 47. The three full-HP selections left visible
HP and deck unchanged. We replayed all 47 menus offline with controlled
HP changes for retained actors from both verified checkpoint backups.
The following are mean probabilities of Heal, in percent.

| Actor | Update | Quarter HP | One HP short | Full HP |
| --- | ---: | ---: | ---: | ---: |
| Earlier attention model | 25 | 64.66 | 64.58 | 64.58 |
| Earlier attention model | 50 | 95.19 | 95.30 | 95.31 |
| Earlier attention model | 100 | 98.28 | 98.39 | 98.39 |
| Earlier attention model | 500 | 99.85 | 99.86 | 99.86 |
| Original V8 | 1,975 | 99.94 | 99.91 | 99.91 |
| Mixed V8 | 25 | 99.97 | 99.96 | 99.96 |
| Mixed V8 | 100 | 98.93 | 98.44 | 98.43 |
| Mixed V8 | 500 | 99.82 | 99.76 | 99.76 |

Use `rest_frames` and `sensitivity` from [the offline probe](../tests/analyze_prompts.py)
with the retained policies from runs 3322684396578780 and 4060282957518679.
The first model had already developed the preference by update 50.
Later warm starts inherited it. Mixed V8 reacts slightly to HP, but
moving from one HP short to full changed its update-500 probability by
only 0.001 percentage points. There is no evidence of swapped menu
bindings in these examples. Healing can have other consequences, so
these measurements do not determine the correct move for every rest.

### Prompt pilot results

The native verification reproduced all 16 original cases and all ten
reached alternatives (six rests and four combat decisions). The first
40 training traces matched the control exactly. Over 100 updates the
pilot collected 4,000 complete campaigns, replacing one unconfirmed
death or revival. It cleared Act 1 in 2,626 games, reached Act 3 in 795
and won nine. The median warm update took 6.10 s versus 5.15 s for
the rate comparison, above the six-second target. This is a separate
measurement from the matched Act 1 simulator speed gate.

Of 1,600 preselected slots, 825 targeted rest, 403 Act 2 combat and 372
Act 3 combat. All 976 reached alternatives completed successfully.
The policy originally chose Heal at all 668 paired rests. Eight alternatives
were Dig, Hatch, Kindle or Lift. Of 660 Heal versus Smith pairs, only 69
were at full HP.

| Starting HP | Pairs | Heal scored higher | Smith scored higher | Ties | Current act cleared after Heal | After Smith |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 69 | 30 | 39 | 0 | 50 | 56 |
| Injured | 591 | 350 | 231 | 10 | 398 | 344 |

At full HP the mean fitness difference favored Smith by 70.5 points,
with a median of 18.5. Injured pairs favored Heal by 56.1 points on
average, with a median of 4.6. In an exploratory breakdown, 280 pairs
were missing at least 26 HP. Heal cleared the current act 62 more times
than Smith in that group. These data explain a possible source of the
imbalance. They do not identify the optimal action in an individual room.
Across all training decisions the policy still healed at 1,657 of 1,660
full-HP opportunities. More rest examples alone failed to correct it.

| Combat choice | Pairs | Original scored higher | Alternative higher | Ties | Cleared act with original | With alternative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Act 2 | 235 | 93 | 68 | 74 | 79 | 72 |
| Act 3 | 73 | 22 | 30 | 21 | 1 | 1 |

The individual fight changed from a loss to a win or vice versa in only
seven of 308 combat pairs. Only five of the 73 Act 3 pairs were in elite
rooms and one was at the boss. The learner still has little paired evidence
from the hardest fights. Selecting a later act did not guarantee a late
room in that act.

### Frozen prompt comparison

Here we compare only schedule 1976002. One unexpected combat end for
the rate policy and one unsupported Trial Double Down confirmation for
the prompt policy leave 498 common area and map pairs. These counts use
a different denominator from the three-schedule results.

| Frozen policy | Act 1 clear | Act 2 boss | Act 3 entry | Final boss | Wins | Mean Heal probability at full HP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed update 500 | 313 | 158 | 90 | 30 | 2 | 99.76% |
| V8 control | 271 | 138 | 76 | 9 | 0 | 99.82% |
| Rate 0.00003 | 314 | 171 | 95 | 26 | 4 | 99.12% |
| Rate plus prompt pairs | 291 | 166 | 107 | 38 | 3 | >99.99% |

The last column uses only the 47 archived menus. The prompt policy
reached 12 more final bosses than the rate policy but cleared Act 1
23 fewer times and won one fewer game. Its full-HP healing preference
increased, and the original on-policy decisions included zero Smith
selections at the 1,660 full-HP opportunities. Keep the pilot experimental.
The next comparison should separate rest and combat credit, balance
health ranges and collect more pairs in late rooms. Do not use the
observed action names as labels, preferences or changes to legal moves.

The separate matched Act 1 benchmark passed on the final code. Build
and verification took 5.103 s, fresh processes 37.134 s and the first
pooled batch 4.254 s. The median of five warm evaluations was 0.585 s
(63.44× against a 50× requirement). Warm training with breeding and
saves took 0.822 s at the median. Both trace equality and checkpoint
reload passed. These are distinct from the three-act CUDA update timings.

## V10 pilot

The [matched runner](../tests/check_v10.py) took the policy from mixed
V8 update 500 and reset both optimizers and training heads. Both learners
used 0.00003, CUDA, run ID 2136002 and the same 1,000 training slots
across 25 updates. All 40 initial campaign records matched exactly.
Neither learner needed a replacement. Both reloaded with identical
weights, optimizer state, history and assessments.

| Training observation | Lower-rate V8 | V10 |
| --- | ---: | ---: |
| Act 1 clears | 614/1,000 | 667/1,000 |
| Defend with no displayed attack | 4,469/22,899 | 4,380/22,741 |
| Defend on a possible Strike finish | 285/1,136 | 309/1,165 |
| Heal at full HP with Smith available | 376/380 | 408/408 |
| Gold taken / skipped | 8,990 / 4,199 | 9,505 / 4,074 |
| Frozen introductory Act 1 check | 46/50 | 48/50 |

The first five rows describe changing collectors. Finish opportunities
are estimates using one or two basic Strikes. The introductory check
uses a different reward environment from the returning-player test.
Of 200 preassigned V10 replay targets, 54 were reached and all 54
verified. They included 18 full-HP and 24 injured rests, five elites,
five bosses and two reward menus offering cards. A menu can include
other choices. No action identity influenced the credit.

On the same 47 archived rest menus, the frozen V10 policy gave Heal
99.67% probability at quarter HP and 99.59% at full HP. Full-HP
probability was 99.76% for the source and 99.51% for lower-rate V8.
These offline probes vary only HP. The new policy can represent the
difference, but this pilot did not learn a useful distinction.

### Frozen V10 comparison

Use positions 951–1000 of each of the five staged groups, draw 73001.
These 250 seeds in two starting areas are distinct from the earlier
50-map prefixes, training pool, recurring checks and reserved final panel.
All 1,500 returning-player campaigns produced valid terminal results.

| Frozen policy | Overgrowth Act 1 | Underdocks Act 1 | Act 1 clears | Act 2 boss | Act 3 entry | Final boss | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed update 500 | 161/250 | 138/250 | 299/500 | 171 | 111 | 29 | 4 |
| Lower-rate V8 | 153/250 | 137/250 | 290/500 | 130 | 72 | 14 | 0 |
| V10 | 167/250 | 140/250 | 307/500 | 140 | 79 | 23 | 1 |

Against the source, V10 alone reached Act 3 on 43 campaigns and the
source alone on 75. The largest gap was in Overgrowth (47 versus 66).
Grouping outcomes by seed across areas, the approximate 95% interval
for V10's Act 3 difference is −10.7 to −2.1 percentage points.
The Act 1 difference is +1.6 points with an interval of −3.9 to +7.1.
These paired intervals use the standard error of the 250 per-seed mean
differences. They describe one training schedule and omit variation
between training runs. There are too few final wins to infer a gain.
Keep update 500 for comparison. Stop the first dashboard experiment
at 100 updates and review returning-player results before extending it.

### V10 timings

All times are in seconds. Setup includes the two training builds and a
separate Act 1 assessment build. The first update includes cold workers,
learning and the first save. The 24 warm updates include worker turnover.
Each full job includes the assessment at 25.

| Learner | Setup | First update | Warm median | Warm mean | Assessment | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lower-rate V8 | 17.39 | 11.30 | 5.32 | 5.46 | 7.19 | 170.31 |
| V10 initial | 18.33 | 13.71 | 5.81 | 6.05 | 6.71 | 187.41 |
| V10 repeat | 17.71 | 13.71 | 5.84 | 6.17 | 6.95 | 189.75 |

The repeat released the second host slot on missed replay targets and
allowed ordinary collection to reuse identical weights after a pair.
It averaged 4.22 s in rollouts, 0.20 s waiting for replay, 1.62 s
learning and 0.10 s saving. Warm throughput was 2,610 on-policy steps/s.
The slowest update took 12.43 s. The median met six seconds, but the
mean missed. There was no measured speedup from those two changes.
Keep the 64-game cap. Measure restart time separately before further tuning.

The repeat matched all 1,000 training cases including trace hashes, all
replay counts and all 50 introductory assessment cases. Each saved state
reloaded byte-for-byte. Across the two CUDA training jobs, final actor
weights differed by at most 0.00000344 and combat probe probabilities
by at most 0.00000702. The frozen comparison used the initial V10 actor.

The separate matched Act 1 gate passed at 70.01× against 50× required.
Build and verification took 5.826 s, fresh processes 43.845 s and the
first pooled batch 4.442 s. The median of five warm evaluations was
0.626 s. Warm training with breeding and saves took 0.855 s at the
median. Trace equality and checkpoint reload passed.

### Reproduce the V10 pilot

Use new output directories under `runs/`. The comparison runs on restricted
hosts and writes only to the experiment directory. The second command
repeats V10 and checks all campaign records against the first run.

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
$history="runs/ppo-baseline-4060282957518679-u2500"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_v10 --isolated-simulator $game --history $history --folder runs/v10-comparison --cuda
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_v10 --isolated-simulator $game --history $history --folder runs/v10-repeat --repeat-v10 runs/v10-comparison --cuda
```

## V10 update 100

Run `2684024890816279` started from mixed V8 update 500 and completed
100 targeted updates in 720.33 s including startup and assessments. Warm
updates averaged 6.48 s with a median of 6.11 s. The [recovery copy](handoff.md#resume-safely)
preserves the learner and its four assessments.

| Sample | Act 1 clears | Act 3 entries | Final bosses | Wins |
| --- | ---: | ---: | ---: | ---: |
| V10 training, 4,000 games | 2,616 | 728 | 147 | 7 |
| V10 recurring panel, 100 games | 75 | 20 | 5 | 1 |
| Mixed V8 update 500, 500 development games | 299 | 111 | 29 | 4 |
| V10 update 100, same 500 games | 328 | 105 | 27 | 0 |

All 500 frozen campaigns per policy were valid. The [pilot panel](#frozen-v10-comparison)
uses the same 250 seeds in both areas. Overgrowth Act 1 clears changed
from 161 to 174 and Underdocks from 138 to 154. V10 alone cleared Act 1
107 times and V8 alone 78 times. Averaging each seed's difference across
areas gives a gain of 5.8 percentage points with an approximate 95% interval
of +0.5 to +11.1. For Act 3 the difference was −1.2 points (−5.6 to +3.2).
One training run and four total wins give little evidence about win rate.
No live games or sealed final maps were used.

The separate introductory panel scored 43, 44, 48 and 48 clears out of
50. The recurring returning-player panel split Act 1 clears 40/50 and
35/50, with 10 Act 3 entries in each area. Three training attempts were
replaced after ambiguous endings involving self-damage or Fabricator and
Thorns. None counted as a completed game.

Across 1,171,313 training decisions, 1,565 of 1,577 full-HP rests with
Smith available chose Heal. Of 800 assigned replay targets, 265 occurred
and all verified. These covered 87 full-HP rests, 104 injured rests,
16 elite fights, 23 boss fights and 35 late card menus. Only 38 updates
covered both HP bands. On 47 archived menus with only HP changed, the
mean predicted chance of healing was 99.91% at quarter HP and 99.88%
at full HP.

| Training diagnostic | First 25 updates | Last 25 updates |
| --- | ---: | ---: |
| Defend with no displayed attack | 21.54% | 15.04% |
| Defend when a Strike appeared lethal | 30.61% | 36.94% |
| Take offered gold | 70.96% | 53.39% |

The Strike check estimates damage and can miss mechanics. These diagnostics
describe decisions in the states visited. They never set rewards or legality.

## V10 Weighted replay

Two 10-update CUDA warm starts used isolated copies of V10 update 100
and schedule 2176002. Each objective used the same 40 games per update
and eight replay targets. [Weighted replay](../CODE_BIBLE.md#v10-targeted-replay)
scales credit by the probability of the losing choice within each verified
pair. It penalizes drift from the collecting policy. **Continue** preserves
the original objective. No test policy was installed on the dashboard.

The 16-campaign reuse check produced identical original paths with replay
enabled, disabled and enabled again. Both pilots matched all 40 initial
campaign records and all 400 seed and draw assignments. Both reloaded
the full learner and history. No training attempt needed replacement.

| Training observation | Targeted replay | Weighted replay |
| --- | ---: | ---: |
| Act 1 clears / 400 | 252 | 255 |
| Act 3 entries / 400 | 73 | 63 |
| Final boss encounters / 400 | 15 | 14 |
| Victories | 1 | 0 |
| Verified pairs / 80 targets | 28 | 28 |
| Full-HP Heal with Smith available | 168/170 | 153/153 |
| Defend with no displayed attack | 1,526/9,124 | 1,463/9,373 |
| Defend on estimated Strike finish | 161/460 | 165/483 |
| Gold taken / offered | 3,266/5,401 | 3,204/5,386 |
| Setup (seconds) | 12.29 | 12.25 |
| First update (seconds) | 13.86 | 11.59 |
| Warm median / mean (seconds) | 6.08 / 6.02 | 5.77 / 5.91 |
| Elapsed (seconds) | 82.05 | 79.20 |

Of 28 verified alternatives in weighted replay, 13 improved campaign
fitness, 12 did worse and three tied. Four were full-HP rests and ten
were injured rests. The 47 archived menu probes still predicted Heal
99.71% of the time at full HP and 99.82% at quarter HP. The behavior
remains unresolved. The small timing difference includes variation
in the campaigns. Neither ten-update job reached a scheduled assessment.

### Frozen results after ten updates

The same panel of 250 seeds in both areas was evaluated at draw 73001.
Targeted replay hit an unverified Fabricator ending on Overgrowth
`SPIREQ2329` with Thorns. All three comparisons exclude that area and
seed. The saved and weighted policies each finished 500 valid campaigns.

| Frozen policy | Overgrowth Act 1 / 249 | Underdocks Act 1 / 250 | Act 1 clears | Act 3 entries | Final bosses | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Update 100 | 173 | 154 | 327 | 104 | 27 | 0 |
| Targeted warm start | 164 | 149 | 313 | 93 | 37 | 2 |
| Weighted warm start | 167 | 150 | 317 | 87 | 16 | 0 |

Of 499 matched campaigns, 33 reached the final boss only with Targeted
replay, 12 only with Weighted replay and four with both. Prefer a short
Targeted warm start for the next check. Both pilots reached Act 3 less
often than the starting model. Two victories and one training schedule
do not establish a win-rate improvement. The two pilots reset the optimizer.
No direct comparison was made to continuing its saved state.

### Rejected exploration setting

An earlier disposable test also encouraged a uniform distribution over
legal choices whenever the collector's top choice had at least 95%
probability. Its weight was 0.08. On the 499 campaigns valid for all
three policies, this test cleared Act 1 in 269 and entered Act 3 in 72.
Standard targeted replay achieved 313 and 93. The starting policy achieved
327 and 104. The test still healed at 144 of 145 full-HP opportunities.
The extra uniform term was removed. The temporary results in
`runs/explore-test-2176002/` are incompatible with the released learner.

### Timing and verification

[Single-observation attention](../src/training/attention.py) now indexes the
one input row directly. Single-decision CPU microbenchmarks measured median
savings of 6.3% in combat, 2.4% on maps and 6.8% on pickers. These percentages
apply to the forward pass only. Frozen update 100 matched all 500 pre-change
campaign records exactly, including trace evidence.

The separate Act 1 speed check verified cold and reused traces and reloaded
the checkpoint. Build and verification took 6.017 s, fresh processes 44.929 s
and the first pooled batch 4.535 s. Five warm evaluations had a median of
0.643 s, or 69.86× the fresh-process rate against a 50× requirement. The
median with breeding and saves was 0.867 s. These timings measure the
fixed Act 1 benchmark separately from the V10 campaign jobs.

To reproduce the weighted comparison, choose a new output directory.
Keep the reserved final evaluation separate.

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
$history="runs/ppo-baseline-2684024890816279-u100"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_v10 --isolated-simulator $game --history $history --folder runs/weighted-comparison --source 100 --run-id 2176002 --updates 10 --weighted --cuda
```

## V10 second 100 updates

Targeted replay run `4298676096628643` started from update 100 of
`2684024890816279`. Its [recovery copy](handoff.md#resume-safely) retains
the learner, optimizer and four assessments. The 100 updates took 675.22 s
on CUDA. Warm updates averaged 6.28 s with a median of 5.92 s.

| Measurement | First run | Second run |
| --- | ---: | ---: |
| Training Act 1 clears / 4,000 | 2,616 | 2,645 |
| Training Act 3 entries | 728 | 799 |
| Training final bosses | 147 | 197 |
| Training wins | 7 | 16 |
| Full-HP Heal with Smith available | 1,565/1,577 | 1,643/1,658 |
| Gold taken / offered | 32,404/53,953 | 36,758/55,466 |
| Recurring Act 1 clears / 100 | 75 | 69 |
| Recurring Act 3 entries | 20 | 21 |
| Recurring wins | 1 | 1 |

The second run made 1,176,993 decisions. Defend was played in 13,932
of 93,362 decisions without a displayed attack and 1,196 of 4,265
estimated Strike finishes. All 274 reached replay targets verified out
of 800 assignments. They included 81 full-HP and 110 injured rests, 26
elite fights, 31 boss fights and 26 card menus. Only 37 updates included
both rest bands. Two attempts were replaced without scoring, one for
unconfirmed death or revival and one for the Trial Double Down confirmation.
The four introductory Act 1 checks cleared 44, 48, 41 and 48 out of 50.

### Same 500 development campaigns

| Policy | Overgrowth Act 1 | Underdocks Act 1 | Act 1 clears | Act 2 bosses | Act 3 entries | Final bosses | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed V8 update 500 | 161 | 138 | 299 | 171 | 111 | 29 | 4 |
| First V10 update 100 | 174 | 154 | 328 | 171 | 105 | 27 | 0 |
| Second V10 update 100 | 171 | 181 | 352 | 196 | 119 | 31 | 0 |

All 500 campaigns per policy were valid using draw 73001, positions
951–1000 per staged group and both areas. The later model alone cleared
Act 1 in 97 campaigns and the first alone in 73. For Act 3 entry the
corresponding counts were 79 and 65. Most of the Act 1 gain came from
Underdocks. Neither V10 policy won any of these campaigns. The recurring
panel and the independent panel moved in different directions on Act 1.
These are simulator results on reused development maps.

## V10 focused replay

The [paired test](../tests/check_v10.py) warm-started Targeted and
Focused replay from the second update 100 using schedule 2216002.
The reuse check repeated 16 campaigns with identical evidence. Both
objectives matched all 40 first batch campaigns, used all 400 matching
seed and draw slots without replacements and reloaded the saved learner.

| Ten-update CUDA pilot | Targeted | Focused |
| --- | ---: | ---: |
| Training Act 1 clears / 400 | 269 | 271 |
| Act 3 entries | 71 | 79 |
| Final boss encounters | 15 | 20 |
| Wins | 2 | 2 |
| Verified alternatives / 80 | 28 | 25 |
| Full-HP Heal when Smith available | 169/171 | 164/164 |
| Defend without a displayed attack | 1,442/9,222 | 1,421/9,509 |
| Defend on an estimated Strike finish | 113/392 | 113/400 |
| Setup (s) | 10.63 | 10.59 |
| First update (s) | 13.62 | 11.74 |
| Warm median / mean (s) | 5.78 / 5.66 | 5.80 / 5.75 |
| Elapsed (s) | 77.17 | 75.67 |

In the Focused pilot, eight alternatives performed better, twelve worse
and five tied. On 47 archived rest menus, the Focused actor predicted
Heal at full HP 99.96% of the time. The saved policy predicted it 99.96%
of the time too. Holding the menu fixed and lowering HP to one quarter
still produced nearly identical predictions. The full-HP problem persists.
A warm update cost roughly 1.6% more on average for Focused replay.
The pilots were too short for scheduled assessments.

| Frozen policy | Overgrowth Act 1 | Underdocks Act 1 | Act 1 clears | Act 3 entries | Final bosses | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Second V10 update 100 | 171 | 181 | 352 | 119 | 31 | 0 |
| Targeted warm start | 181 | 162 | 343 | 114 | 29 | 0 |
| Focused warm start | 177 | 147 | 324 | 95 | 24 | 3 |

All 1,500 frozen campaigns were valid. The saved policy repeated its earlier
500 records exactly. Targeted alone reached Act 3 in 67 campaigns and
Focused alone in 48. The Focused difference was −3.8 percentage points
with an approximate 95% interval of −8.0 to +0.4, grouping by seed across
areas. Three victories in a single pilot cannot establish a win-rate gain.
The biggest concern is the decline in Underdocks. Preserve the second
update 100 and review the overnight experiment before using its weights.
No live games, sealed final maps or training history from the pilots
contributed to these results.

Reproduce the comparison with a new directory under `runs/`.

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
$history="runs/ppo-baseline-4298676096628643-u100"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_v10 --isolated-simulator $game --history $history --folder runs/focused-comparison --source 100 --run-id 2216002 --updates 10 --focused --cuda
```

### Rotating map verification

An isolated copy of update 100 repeated its pending assessment. The
original introductory and campaign records matched exactly and all 100
rotating campaigns were valid. The policy cleared Act 1 in 69, reached
Act 3 in 21, faced four final bosses and won none. The learner and all
three assessments reloaded unchanged. The extra evaluation took 21.06 s
while the regression suite was also running. This is about 3% of the
previous 100-update wall time. The dashboard starts collecting the new
results at the next campaign assessment and leaves old reports alone.

The separate matched Act 1 benchmark passed at 65.36× with a 50× target.
Build and verification took 5.086 s, fresh processes 37.437 s and the
first pooled batch 4.283 s. Median warm evaluation took 0.573 s and
median training with breeding and saves 0.849 s. Cold and reused traces
matched, and the checkpoint reloaded. The private dashboard preview at
2,000 updates showed 80,000 training games, up to 16,000 replay targets,
4,000 introductory checks, 2,000 recurring campaigns and 2,000 rotating
campaigns. Allow roughly four hours using the previous run and measured
extra assessment cost. Actual time depends on survival and machine load.

### Focused replay at 2,000 updates

Run `1344261900747977` completed 80,000 mixed training campaigns in
4 h 21 min 44 s. Each warm update averaged 7.43 seconds. The 321 reserve
replacements included 228 Trial confirmations, 53 unexpected combat
endings involving Fabricator and 35 unconfirmed first combat decisions.
These figures describe the original simulator builds.

Positions 951–1000 in each of five development groups were replayed
in both areas at draw 73001. Seven of the 500 map and area combinations
were invalid for at least one policy. The table keeps the same 493
combinations throughout.

| Frozen policy | Act 1 won | Act 3 reached | Final boss reached | Campaign won |
| --- | ---: | ---: | ---: | ---: |
| Starting update 100 | 345 | 117 | 31 | 0 |
| 500 | 351 | 161 | 73 | 3 |
| 1,000 | 401 | 193 | 93 | 10 |
| 1,500 | 394 | 204 | 110 | 10 |
| 2,000 | 402 | 231 | 123 | 13 |

On all 498 valid campaigns at update 2,000, Overgrowth had 209 Act 1
clears, 125 Act 3 entries and five wins. Underdocks had 198, 110 and
eight respectively. Both had 249 valid trials. Keep these development
results separate from live play and the reserved final maps.

#### Deck composition at boss entry

The [deck diagnostic](../tests/analyze_ppo_decks.py) uses the actual
deck and HP recorded on boss entry. Its training window pools changing
policies from the final 500 updates. The frozen column uses the 498 valid
campaigns above. Denominators count visits to each boss.

| Act 3 boss | Training wins | Frozen wins |
| --- | ---: | ---: |
| Aeonglass | 367 / 1,538 | 11 / 44 |
| Queen | 61 / 1,553 | 1 / 38 |
| Test Subject | 86 / 1,468 | 1 / 44 |

Winners entered each boss with 12–14 more HP on average in training.
Mean deck size differed by less than half a card between wins and losses.
Anger appeared in about 90% of decks against each boss. Within starting
areas and 20 HP bands, decks containing Anger won 5.2 percentage points
less often against Queen and 4.0 points less often against Test Subject.
The frozen panel had only one victory for each of those fights and did
not reproduce those differences. Routes, relics, other cards, repeated
maps and selection into a boss fight all limit the comparison. Use this
as a reason to test alternate card choices, never as a card ranking.

Run this read-only check on the verified archive and saved evaluation.
The report checks the actor, host pair, map assignments and draw.
Card counts include duplicates. Increases are net additions between boss
visits and cannot identify purchase, reward or upgrade decisions.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.analyze_ppo_decks --history runs/ppo-baseline-1344261900747977-u2000 --folder runs/v10-eval-1344261900747977-u2000 --window 500
```

### Tactical replay pilot

Two isolated CUDA learners copied the same update 2,000 policy. Both
used run ID `2256002` in different directories. The first 40 complete
results matched exactly. All 240 scheduled seed and draw assignments
matched with no replacements. Both learners reloaded with identical
weights, optimizer and history. Six updates test the implementation and
give a first timing estimate. They cannot establish a learning trend.

| Per learner | Focused | Tactical |
| --- | ---: | ---: |
| Setup | 10.74 s | 10.58 s |
| First update | 16.22 s | 13.86 s |
| Mean of five warm updates | 7.55 s | 8.53 s |
| Job wall time | 66.53 s | 69.28 s |
| Verified pairs / attempts | 20 / 48 | 31 / 72 |
| Verified boss pairs | 5 | 10 |
| Card menus | 4 | 5 |

Tactical verified five final boss pairs and one fight where only one
branch won in that turn cycle. All five card pairs came from Act 1.
The four later attempts missed the assigned offer or act. A separate
coverage check used the starting policy and 16 draws per later act
assigned to card menus before play. Twelve reached Act 2 and nine reached
Act 3 in their respective groups. Three and two pairs verified. All five
were at the first eligible menu. Monitor sparse late offers over a longer
run. The coverage check supplied no training data.

The [synthetic probe](../src/behavior_probe.py) gave the starting,
Focused and Tactical policies 31.0%, 31.0% and 39.1% probability of
choosing Strike with exact lethal. With one extra enemy HP the rates
were 28.1%, 27.9% and 34.0%. Tactical also increased aggression when
Strike fell short. Defend against a buff fell from 81.9% to 46.2%,
but against a defending enemy it remained 80.3%. In the pilot training
games Tactical played Defend in 128 of 312 estimated Strike finishes
and 1,390 of 7,486 quiet opportunities. The corresponding Focused
counts were 136/306 and 1,375/7,720. These are imperfect estimates.

All three frozen policies played the same 500 development cases with
the corrected returning-player builds. All 1,500 outcomes verified.

| Policy | Act 1 won | Act 3 reached | Final boss | Wins | Overgrowth wins | Underdocks wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starting update 2,000 | 409 | 237 | 127 | 13 | 5 | 8 |
| Focused after six updates | 396 | 231 | 127 | 12 | 4 | 8 |
| Tactical after six updates | 401 | 217 | 105 | 9 | 5 | 4 |

Keep the existing policy as the reference. Tactical took about 13%
longer per warm update and reached fewer final bosses. The stronger
single-Strike probe is insufficient reason to switch the live policy.
No pilot weights were deployed. The independent Act 1 speed check passed
at 56.18× against the 50× target. Build and verification took 5.226 s,
fresh processes 39.425 s, the first pooled batch 5.210 s, median warm
evaluation 0.702 s and median training including breeding and saves
0.880 s. Cold and reused traces matched and the checkpoint reloaded.

Reproduce in a new, separate directory.

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_v10 --isolated-simulator $game --history runs/ppo-baseline-1344261900747977-u2000 --folder runs/tactical-comparison --source 2000 --run-id 2256002 --updates 6 --tactical --cuda
```

### Returning campaign repairs

The original 498 valid update 2,000 records matched exactly. Overgrowth
`SPIREQ1712` progressed past Fabricator and later died. Underdocks
`SPIREQ2450` ended in a confirmed Trial abandonment. The five other
failures from the earlier checkpoint comparison also finished in targeted
replays. The original evaluations and histories remain unchanged.

Seventeen training failures could be matched to retained actors. Eleven
Trial cases included ten confirmed abandonments and one cancellation
followed by Accept and a later death. The six combat cases completed
twice with identical outcomes, verified replay packets and reward sums.
Do not extrapolate this to all 321 historical reserves. Unverified
Hemokinesis deaths, unfinished Flex Potion prompts and action budget
exhaustion still require a fresh trace or the original actor.

### Tactical replay at 100 updates

Mixed run `2103352025782436` warmed from Focused `1344261900747977`
update 2,000. Its 4,000 campaigns took 14 min 59 s on CUDA, averaging
8.21 s per warm update. All 100 updates saved. One Overgrowth slot
at update 23 needed a reserve after an unconfirmed first player
decision on `SPIREZ6466`. The 23 confirmed Trial abandonments were
terminal results.

The same corrected returning builds, draw 73001 and 250 development
seeds per area gave the following results. Each row has 500 valid
campaigns. Both areas share seeds. These are inspected maps, separate
from the introductory, recurring and rotating panels.

| Frozen policy | Act 1 clears | Act 3 entries | Final bosses | Wins |
| --- | ---: | ---: | ---: | ---: |
| Focused 2,000 | 409 | 237 | 127 | 13 |
| Tactical 25 | 390 | 208 | 115 | 10 |
| Tactical 50 | 365 | 191 | 92 | 13 |
| Tactical 75 | 393 | 214 | 104 | 11 |
| Tactical 100 | 398 | 211 | 108 | 12 |

At update 100, Overgrowth accounted for 23 of the 26 fewer Act 3
entries. Only two wins were shared. The difference in win rate was
−0.2 percentage points with an approximate 95% interval from −2.1
to +1.7, grouping the two areas of each seed together. This gives no
clear evidence of an improvement. Of 1,200 attempts, 479 verified
pairs included 344 fights, 13 changes in turn winner, 75 final bosses,
55 Act 1 card offers and eight later offers.

On synthetic one-energy Strike hands against attacks, exact damage
versus one short went from 31.0% versus 28.1% to 3.3% versus 3.2%.
Tactical played Defend with 68.4% probability against a buff at exact
damage, compared with 11.0% at higher HP. Swapping hand order changed
the probabilities by less than 0.000001 percentage points. The
[combat grid](../tests/analyze_combat_grid.py) also varies block,
energy and intent. It measures opening probabilities only.

### Coverage replay pilot

All arms used schedule `2286003`, a fresh optimizer and the same
Focused update 2,000 actor. Each ran six updates of 40 campaigns. The
[isolated comparison](../tests/check_v10_ablation.py) checked equal
initial learner bytes, first-batch campaign traces, and identical
first replay pairs for arms sharing a sampler. Subsequent actions
and training trajectories can diverge. One unconfirmed first player
decision in the conditioned arm required a replacement on update 3
(Overgrowth `SPIREZ4953`, draw 3286323). No failed alternative
contributed to training.

| Sampling and learning | Verified pairs | Combat pairs | Turn wins changed | Later cards | Exact Strike | One short |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Focused | 19 | 2 | — | — | 26.1% | 21.3% |
| Tactical sampling, Focused learning | 27 | 19 | 2 | 2 | 33.0% | 29.4% |
| Tactical base | 26 | 17 | 1 | 2 | 33.2% | 29.5% |
| Base plus turn-win target | 28 | 18 | 1 | 3 | 21.0% | 18.2% |
| Base plus paired prediction | 27 | 17 | 1 | 3 | 29.1% | 24.7% |
| Both changes, full Tactical | 29 | 20 | 1 | 2 | 39.4% | 35.6% |
| Coverage sampling, Focused learning | 42 | 25 | 4 | 12 | 26.4% | 22.9% |

The Tactical base uses the Tactical sampler, action-conditioned future
outcomes and 0.99 menu decay. Its two switches change the target for
the turn prediction and the extra prediction step respectively.
The combined change moved in the opposite direction to the individual
changes on this schedule. One short trial cannot identify a single
cause for the 100-update regression.

With the same Focused learning rules and 72 attempts each, Coverage
assigned 20 later card slots and verified 12. Tactical assigned eight
and verified two. The Coverage sampler reached 16 of 17 low-HP targets.
Those pairs accounted for three of the four turn-win changes. The earlier
Focused sampler can branch while gold or potions remain and does not
measure equivalent card-only offers.
Use the separate dashboard pilot for training timings.

With Focused learning, verified later offers increased from 2.0 per
minute with Tactical sampling to 10.5 with Coverage sampling. Those
rates include the first batch and exclude setup and serialization.
The small counts and other offline work running at the same time make
them approximate.

#### Matched dashboard jobs

[The dashboard comparison](../tests/check_v10.py) loaded the same
Focused backup into two isolated stores. The cold and reused checks
reproduced 16 control campaigns and all 11 verified pairs. Both jobs
used 240 matching seeds and draws. The first 40 cases were identical,
both learners reloaded exactly and neither needed a reserve. Repeating
Focused in the standalone comparison reproduced all 240 traces and
1,152 optimizer steps. The two separately trained copies differed by
at most 6.7 × 10⁻¹² in model parameters.

| Six updates on CUDA | Focused | Coverage |
| --- | ---: | ---: |
| Pool setup | 12.75 s | 14.49 s |
| First update | 19.61 s | 18.61 s |
| Warm update mean | 8.91 s | 9.23 s |
| Warm update median | 8.66 s | 9.15 s |
| Warm rollout mean | 6.03 s | 6.30 s |
| Warm learning mean | 2.43 s | 2.50 s |
| Full job including setup and shutdown | 78.87 s | 80.87 s |
| Simulator steps | 131,619 | 131,059 |
| Verified pairs | 19/48 | 40/72 |
| Estimated Strike finishes with Defend | 114/246 | 114/270 |
| Defend on quiet turns | 1,493/7,838 | 1,604/7,962 |

Coverage cost 3.6% more per warm update in this five-update timing
window. The dashboard restarted during Coverage setup. The short jobs
had no periodic assessments. The 40 Coverage pairs included 24 fights
with five Act 3 bosses, five early and ten late deck offers, and one
rest. Of the fights, four differed in turn win, eight in HP loss and
one in fight winner. These counts overlap.

Synthetic one-Strike probabilities at exact damage and one short were
30.5% and 26.1% for Coverage. The original policy gave 31.0% and 28.1%.
The opening two-Strike choice was 27.5% versus 26.6% for Coverage.
At exact damage Coverage still chose Defend 80.3% against buffs and
95.3% against defense. Additional coverage alone has yet to resolve
the low-HP problem.

In the separate matched Act 1 benchmark, build and verification took
5.266 s, fresh processes 39.880 s, and the pooled first batch 4.764 s.
The warm evaluation median was 0.682 s, or 58.47× against the 50× gate.
The median including breeding and saves was 0.905 s. This measures the
Act 1 benchmark only. Use the table above for V10 campaign training.

#### Frozen development campaigns

The three policies replayed the same 250 development maps in both
areas, using the same draw and host builds as the 100-update analysis.
All 500 starting-policy records matched the earlier reference exactly
by seed and area. Overgrowth `SPIREQ3704` at draw 73001 in the six-update
Focused control had no confirmed first player decision. The native host
reported a dead player at turn one. The incomplete result was excluded
for all three policies. Preserve the frozen actor and reject partial
scores until the room transition is verified.

| Frozen policy, 499 matched | Act 1 clears | Act 3 entries | Final bosses | Wins | Act 3 via Overgrowth | Act 3 via Underdocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Focused 2,000 source | 408 | 237 | 127 | 13 | 126/249 | 111/250 |
| Focused warm start +6 | 397 | 232 | 122 | 18 | 108/249 | 124/250 |
| Coverage warm start +6 | 415 | 228 | 124 | 13 | 106/249 | 122/250 |

On all 500 valid source and Coverage campaigns alone, Act 1 clears
were 409 versus 416 and Act 3 entries were 237 versus 229. Both won
13. In the matched three-way comparison, each of these two policies
had 11 unique wins. The win-rate difference was 0.0 percentage points
with an approximate 95% interval of −1.9 to +1.9. The Act 3 difference
was −1.8 points with an interval of −6.7 to +3.1. These intervals group
the two areas by seed. Coverage won 11/39 against Aeonglass, 2/38
against Queen and 0/47 against Test Subject.

Both warm starts lost ground in Overgrowth. The gains in Underdocks
partly offset that drop. The comparison does not establish that warm
start itself caused it. Keep Focused 2,000 as the reference and hold
off on overnight Coverage training. Next isolate reset effects using
a full-state copy and a policy-only copy on matching draws. Keep the
original history and reserved maps intact.

Run each command with a different unused output directory. The first
writes per-arm evidence and a `comparison.json` summary. The second
uses full dashboard learners and a separate frozen evaluation.

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_v10_ablation --isolated-simulator $game --history runs/ppo-baseline-1344261900747977-u2000 --update 2000 --run-id 2286003 --folder runs/coverage-ablation-repeat --updates 6 --backend cuda --modes focused tactical-sampling conditioned turn paired tactical coverage-sampling
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_v10 --isolated-simulator $game --history runs/ppo-baseline-1344261900747977-u2000 --source 2000 --run-id 2286003 --folder runs/coverage-repeat --updates 6 --coverage --cuda
```

## Checking missed finishes

[The turn audit](../tests/check_turns.py) replayed the same 240 training
campaigns per frozen actor, six batches on schedule `2376003`. All 960
cases matched by area, seed and draw. A strict opportunity requires one
energy, legal basic Defend, one enemy, no active powers, only one-cost
playable cards, no usable potion and enough printed Strike damage to
cover enemy HP and block. This is a diagnostic filter, never a policy
input or training label.

[The branch audit](../tests/check_turn_forks.py) repeated the 55 campaigns
containing strict Defends. Each of 56 different decision prefixes matched
the original trace, hand, menu and sampled action. All 161 other legal
branches ran to completion. A second pass reproduced every full campaign
trace. Every legal basic Strike in these hands immediately defeated the
enemy. Every original Defend also led to a fight win, one in the same
turn cycle. These results concern the simulator.

| Frozen actor | Defends / strict opportunities | Won this cycle after Defend | Extra player turns | Less HP after fight | Fights with less HP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Focused 2,000 | 19/37 | 1 | 20 | 6 | 3 |
| Tactical 100 | 6/15 | 0 | 7 | 0 | 0 |
| Focused warm +6 | 17/37 | 0 | 22 | 17 | 4 |
| Coverage warm +6 | 14/32 | 0 | 16 | 11 | 3 |
| Total | 56/121 | 1 | 65 | 34 | 10 |

The HP comparison uses the completed fight on both sides because a
turn ending in victory can already include healing. All Strike copies
agreed on fight HP. Defend finished at equal HP in 46 cases and lower
HP in ten. The average probability of any Defend was 57.8% and any
Strike 39.2% in this subset selected for actual Defends. The four
policies saw different hands even on the same maps. Do not extrapolate
these conditional probabilities to arbitrary combat.

Changing an action also changes the later trajectory. Against the first
legal Strike in menu order, the original continuation had two unique
campaign wins, the alternative had one, and both won once. A faster
fight alone does not establish better campaign play.

On 36 synthetic attacked hands with one energy and exact damage, Tactical
100 estimated a 41.84% turn win after Strike and 15.02% after Defend.
The actor assigned 3.31% to Strike. With one extra enemy HP it assigned
3.22%. Auxiliary predictions share training features with the policy.
They do not directly select a move. Use
`tests.analyze_combat_grid --predictions` for this synthetic diagnostic.
The older Focused head estimates a defeat during the turn, which can
leave another enemy alive.

To reproduce, use the four frozen stores from the original comparison
and two unused output directories.

```powershell
$game="D:\Steam\steamapps\common\Slay the Spire 2"
$models=@("runs/ppo-baseline-1344261900747977-u2000","runs/ppo-baseline-2103352025782436-u100","runs/coverage-check-2286003/focused","runs/coverage-check-2286003/coverage")
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_turns --isolated-simulator $game --history @models --run-id 2376003 --batches 6 --folder runs/turn-repeat
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_turn_forks --isolated-simulator $game --history @models --audit runs/turn-repeat --folder runs/branches-repeat
```

## Focused reset comparison

Three six-update schedules started with the same Focused 2,000 actor
and the same objective. Each compared the full learner, an Adam reset
that retained predictions, and a policy-only warm start. Across 2,160
training campaigns there were no replacements. The first 40 campaigns
and verified alternatives matched within each schedule. The control
kept learner state but used the same new schedule as its two peers.

The development panel yielded 4,999 valid cases out of 5,000. The
policy-only arm on schedule `2286003` reproduced the earlier
`SPIREQ3704` failure. All ten actors are compared on the same 499 cases.
Rows below average counts across schedules. Each area reuses the same
250 seeds, with the single excluded case in Overgrowth.

| Initialization | Act 1 clears | Act 3 entries | Final bosses | Wins | Act 3 via Overgrowth | Act 3 via Underdocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source, before updates | 408 | 237 | 127 | 13 | 126 | 111 |
| Full learner | 410.7 | 239.0 | 132.7 | 16.0 | 119.3 | 119.7 |
| Reset Adam only | 411.0 | 235.3 | 127.7 | 14.0 | 111.0 | 124.3 |
| Policy only | 398.3 | 234.7 | 125.0 | 15.7 | 115.7 | 119.0 |

Act 3 entries for the full learner were 233, 245 and 239. The policy-only
arm reached 232, 235 and 237. Its average difference was −0.87 percentage
points with an approximate 95% interval of −4.01 to +2.27. The win-rate
difference was −0.07 points (−1.33 to +1.20). Resetting Adam alone yielded
−0.73 points for Act 3 (−3.83 to +2.36) and −0.40 for victories (−1.42 to
+0.61). These intervals average paired differences across schedules and
group both areas by seed. They describe map uncertainty conditional on
these schedules. Three short runs cannot establish long-term superiority.
There is no clear evidence for restarting training to improve transfer.

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_focused_reset --isolated-simulator $game --history runs/ppo-baseline-1344261900747977-u2000 --runs 2286003 2316003 2346003 --folder runs/reset-repeat --updates 6 --backend cuda
.\.venv\Scripts\python.exe -B -u -W error -m tests.analyze_focused_reset --folder runs/reset-repeat
```

## Intact continuation and averaging

[One isolated continuation](../tests/check_focused_continuation.py)
restored the full Focused 2,000 learner, retained the run ID and trained
to 2,100 with CUDA. All 4,000 campaigns completed without replacements.
The reloaded learner matched the in-memory bytes. For evaluation only,
average each actor parameter at updates 2,025, 2,050, 2,075 and 2,100
with equal weights. The average has no optimizer, never collected
training data and was never deployed.

The full 100 updates took 1,010.5 s including 16.9 s setup and 49.6 s
assessments. The first update took 16.38 s and warm updates averaged
9.34 s. Other diagnostics and the regression suite shared the machine
for part of this run. Use a separate benchmark for speed comparisons.

The 2,100 actor won six of 100 recurring campaigns and six of 100
rotating campaigns with no invalid cases. It cleared 46/50 introductory
Act 1 maps. These checks have different maps and objectives. The
training log counted 249 Defends on 585 strict opportunities and
no same-cycle wins following those Defends. The synthetic single-Strike
exact-damage probability under attack moved from 31.0% to 26.1%.
The average gave 29.2%. The same hands with one extra enemy HP gave
28.1%, 22.2% and 25.9%, respectively.

### Development positions 951–1000

All three policies finished 500/500. The source reproduced every
campaign in the reset comparison. Each panel uses 250 maps in both
areas and draw 73001.

| Actor | Act 1 clears | Act 3 entries | Final bosses | Wins | Act 3 via Overgrowth | Act 3 via Underdocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source 2,000 | 409 | 237 | 127 | 13 | 126 | 111 |
| Continued 2,100 | 418 | 241 | 131 | 14 | 122 | 119 |
| Four-policy average | 416 | 246 | 153 | 17 | 122 | 124 |

The average reached 92 final bosses the source missed and missed 66
the source reached. Its difference of +5.2 percentage points has an
approximate 95% interval of +0.3 to +10.1, grouping areas by seed.
The win difference was +0.8 points (−1.2 to +2.8). These exploratory
intervals cover one schedule and multiple metrics on a frequently
inspected panel. Most additional final bosses came via Underdocks
(82 versus 60), with a smaller increase via Overgrowth (71 versus 67).

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_focused_continuation --isolated-simulator $game --history runs/ppo-baseline-1344261900747977-u2000 --run-id 1344261900747977 --update 2000 --cuda --folder runs/intact-repeat
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_focused_continuation --confirm --isolated-simulator $game --history runs/intact-repeat --run-id 1344261900747977 --update 2000 --folder runs/second-repeat
```

### Second development panel and combined results

The confirmation loaded the three frozen actors by digest and used
positions 901–950 in each group. The 250 additional seeds were disjoint
from the first panel, the 25 rotating windows, recurring checks, training
pool and reserved final maps. Each actor completed all 500 additional
campaigns. The average again had more wins, but the first panel's increase
in final boss visits did not repeat.

| Actor | Second Act 1 clears | Second Act 3 entries | Second final bosses | Second wins |
| --- | ---: | ---: | ---: | ---: |
| Source 2,000 | 412 | 222 | 125 | 10 |
| Continued 2,100 | 404 | 232 | 120 | 10 |
| Four-policy average | 418 | 238 | 124 | 13 |

| Actor, 1,000 matched | Act 1 clears | Act 3 entries | Final bosses | Wins | Overgrowth wins | Underdocks wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source 2,000 | 821 | 459 | 252 | 23 | 10 | 13 |
| Continued 2,100 | 822 | 473 | 251 | 24 | 13 | 11 |
| Four-policy average | 834 | 484 | 277 | 30 | 14 | 16 |

Across 500 distinct seeds in two areas the average won 26 campaigns
the original lost and lost 19 it won. The paired win difference was
+0.70 percentage points (approximate 95% interval −0.61 to +2.01).
The Act 3 difference was +2.5 points (−1.22 to +6.22). Grouping both
areas by seed accounts for the repeated maps. These estimates describe
one training block. Keep the original Focused learner and test averaging
across more blocks before deploying anything. No live play was involved.

The separate matched Act 1 speed check verified cold and reused traces.
Build and verification took 5.288 s. Fresh processes took 38.540 s,
the first pooled batch 4.400 s and the median warm evaluation 0.660 s.
That passes the 50× gate at 58.42×. Warm training with breeding and
saves took a median 0.840 s. These timings apply only to the Act 1 benchmark.

## Duration pilot

The [test driver](../tests/check_v10_ablation.py) warmed both learners
from Focused 2,000 on schedule `2286003` with six CUDA updates each.
The initial learner, first 40 training outcomes and sampled branches
matched. Only the extra numeric projection step changed. A unit contrast
favored the faster fight when both branches won the fight, the faster
one ended with at least as high an HP fraction and both campaign victory
flags agreed. The comparison used randomly sampled alternatives. No
diagnostic Strike or Defend cases were supplied to training.

| Result | Coverage | With duration |
| --- | ---: | ---: |
| Verified pairs / attempts | 40/72 | 38/72 |
| Combat pairs | 24 | 22 |
| Changed turn winner | 4 | 5 |
| Late card offers | 10 | 10 |
| Strict Defends on 240 frozen training draws | 14/32 | 13/29 |
| Single Strike probability at exact damage under attack | 30.5% | 21.9% |
| Single Strike probability one HP short | 26.1% | 18.7% |
| Act 1 clears / 500 development campaigns | 416 | 395 |
| Act 3 entries via Overgrowth | 107 | 109 |
| Act 3 entries via Underdocks | 122 | 113 |
| Final bosses | 124 | 119 |
| Campaign wins | 13 | 12 |

Seven pairs qualified over six updates. Neither arm replaced a training
case. Every reached alternative completed. All 1,500 frozen campaigns
including the source were valid. Against Coverage, Act 1 clears fell
4.2 percentage points (approximate paired 95% interval −8.15 to −0.25).
The win rate fell 0.2 points (−2.08 to +1.68). One schedule with seven
affected pairs is insufficient to estimate a lasting effect. Do not
promote the variant. The ordinary Coverage control reproduced all 500
cases from the prior pilot. Its largest absolute weight difference was
9.25 × 10⁻¹² or less. Each actor was verified against its own digest.

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_v10_ablation --isolated-simulator $game --history runs/ppo-baseline-1344261900747977-u2000 --update 2000 --run-id 2286003 --folder runs/duration-repeat --updates 6 --backend cuda --modes coverage coverage-duration --evaluate
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_turns --isolated-simulator $game --history runs/intact-repeat/continuation runs/duration-repeat/coverage runs/duration-repeat/coverage-duration --run-id 2376003 --batches 6 --folder runs/duration-turns-repeat
```

## Additional averaging windows

Compared the last retained policy with the mean of the four retained
policies in each of two nonoverlapping Focused blocks. Used positions
951–1000 of all five development groups in each area. All four actors
shared 499 valid area/seed pairs. One of 2,000 cases was invalid on the
original host. Keep the historical comparison on that common subset.

| End update | Policy | Act 1 clears | Act 3 entries | Final boss visits | Wins |
|---:|:---|---:|---:|---:|---:|
| 1,900 | Last | 399 | 211 | 114 | 6 |
| 1,900 | Mean | 407 | 233 | 119 | 11 |
| 2,000 | Last | 408 | 237 | 127 | 13 |
| 2,000 | Mean | 406 | 224 | 115 | 14 |

Averaging the paired differences across blocks and clustering by seed
gives +0.60 percentage points for wins (approximate 95% interval −0.64
to +1.84), +0.90 for Act 3 entries (−3.19 to +5.00) and −0.70 for final
boss visits (−4.22 to +2.81). The direction of the survival difference
changed between blocks. Keep averaging for evaluation only.
[Window check](../tests/check_averaging_windows.py) output including
area splits is in `runs/averaging-windows-2000/summary.json`.

## Two verified losses

- Overgrowth `SPIREQ3704`, draw 73001, six-update Focused control on
  schedule 2286003. Map entry at step 693 ended in a native Act 3 loss
  before the first player decision. The [opening check](../patches/divine-opening-defeat.patch)
  requires a verified first-turn loss without a pending choice.
- Underdocks `SPIREQ4674`, draw 73001, Focused update 1,900.
  The Waterfall Giant hit zero from thorns, then reset HP before
  Ironclad died on the same turn. The [reset check](../patches/divine-giant-reset.patch)
  requires that event sequence and terminal state. The repeated loss
  at step 290 gave no boss damage credit or kill.

Both checks concern reporting. Neither changes native game mechanics
or fills in a missing action. Retain prior host identifiers and results.

## Forecast pilot

[Forecast replay](../README.md#v10-forecast-replay) and Coverage each
started from Focused 2,000 via the retained previous policy in separate
copies of the Tactical dashboard. The [launcher](../tests/check_forecast.py)
used schedule 2286003. Both arms matched the first 40 campaigns and
pair counts, completed 240 training campaigns without a replacement
and reloaded exactly. CUDA timings in seconds follow.

| Six updates | Setup | First update | Warm mean | Total including setup |
|:---|---:|---:|---:|---:|
| Coverage | 12.52 | 19.59 | 9.26 | 80.39 |
| Forecast | 12.91 | 17.38 | 9.16 | 78.18 |

Five warm updates per arm cannot establish a speed advantage. At
9.16 seconds per update, 2,500 updates would take about 6.4 hours
before assessments. Allow 7–8 hours with assessments and variation.

All 1,500 frozen campaigns were valid across the same 500 development
cases, before the additional Giant check. The final evaluation maps
were not used.

| Policy | Act 1 clears | Act 3 entries | Final boss visits | Wins | Overgrowth wins | Underdocks wins |
|:---|---:|---:|---:|---:|---:|---:|
| Focused 2,000 | 409 | 237 | 127 | 13 | 5 | 8 |
| Coverage +6 | 416 | 229 | 124 | 13 | 7 | 6 |
| Forecast +6 | 415 | 231 | 117 | 15 | 6 | 9 |

Forecast won 14 cases that Focused lost and lost 12 that Focused won.
The paired win difference was +0.40 percentage points (approximate
95% interval −1.52 to +2.32, clustered by seed). Overgrowth Act 3
entries fell from 126 to 109 and Underdocks rose from 111 to 122.
A small win difference on reused maps does not establish generalization.

On the final hosts, each repaired loss reproduced twice and all
64 historical control traces matched. A separate copy resumed Forecast
from update six on the new hosts. Update seven had no replacements,
retained all six historical host pairs and reloaded exactly.

The separate matched Act 1 speed check took 5.794 seconds for build
and verification, 43.979 seconds for fresh processes and 4.584 seconds
for the first pooled batch. Five matching warm evaluations had a median
of 0.630 seconds (69.80× against the 50× gate). Warm population training
including breeding and saves took a median 1.418 seconds per generation.
Use the CUDA pilot above for overnight PPO estimates.

A [frozen turn comparison](../tests/check_turns.py)
used the same 240 scheduled draws per policy with no unmatched cases.
The choices encountered were different, so these are descriptive rates.

| Behavior | Coverage +6 | Forecast +6 |
|:---|---:|---:|
| Defend on strict last-energy Strike opportunities | 14/32 | 12/35 |
| Won that turn after those Defends | 0/14 | 0/12 |
| Defend with no incoming attack shown | 1,346/7,128 | 1,408/7,297 |
| Rest at full HP | 6/141 | 4/158 |
| Gold groups taken | 3,473/4,304 | 3,528/4,304 |

These checks do not prove a fix for missed finishes. In the synthetic
one-Strike attack probe the Strike probability rose from 30.52% to
36.11% at exact damage and from 26.09% to 32.14% one HP short.
Continue measuring both controls. No diagnostic choice is a target.

Reproduction requires the completed Tactical store with the same
parent. Use new output directories. Retain the original copies in
`runs/forecast-check-2286003` and `runs/forecast-turns-2376003`.

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
$game="D:\Steam\steamapps\common\Slay the Spire 2"
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_forecast --isolated-simulator $game --history runs/simulator-dashboard --run-id 2286003 --folder runs/forecast-repeat --updates 6 --cuda
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_turns --isolated-simulator $game --history runs/forecast-repeat/coverage runs/forecast-repeat/forecast --run-id 2376003 --batches 6 --folder runs/forecast-turns-repeat
```
