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
