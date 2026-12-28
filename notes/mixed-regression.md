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
