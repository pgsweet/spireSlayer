# Spire Slayer project plan

Build a Python agent that can finish and eventually win a single-player run of
Slay the Spire 2 using what a player can see on screen. The neural network
learns strategy from outcomes. We supply observations and enforce the rules
of the environment, but never prescribe which legal choice is good.

The checklists are a **capability inventory**, grouped by responsibility. Work on
any group with saved examples or synthetic inputs. The milestones below describe
what we can demonstrate when those pieces work together.

## Worker throughput

- [x] The [matched Act 1 check](worker-speed.md) verifies the 3,738-step
  trace, worker reuse and disposable training saves. Warm evaluation
  fell from 0.664 s to 0.543 s on the 16-thread machine.
- [ ] Reach 100× versus fresh launches. The latest paired ratio was
  67.09×. Retest both times after changes to the native host.
- [x] Run V10 replay with shared gradient storage and larger frozen CUDA
  prediction batches. Keep the optimizer at 256 and compare full campaign
  records on the [same schedule](worker-speed.md#v10-balanced-replay).
- [x] Include paired campaigns in the worker breakdown and track slow
  native choices and turn ends separately. Keep partial alternatives out.
- [x] Share immutable combat features, compact repeated GPU references and
  score independent V10 replay decisions in groups of 64. Limit each
  replay process to one BLAS thread and check parent settings separately.

## Live route and prompt checks

- [x] Observer 0.9.2 offline checks cover a filtered 31-card combat pile,
  stale copies, interrupted scrolls, prior selections and a single log
  message after a prolonged control wait.
- [ ] Verify a selection outside the initial visible rows in live play.
- [x] Observer 0.9.1 offline tests cover reordered hand controls after
  Armaments, complete draw offers in displayed order and transient
  request file locks. Incomplete or busy hands still block actions.
- [ ] Verify continued play on the same turn after Armaments and a
  Droplet of Precognition choice in a supervised game.
- [x] Observer 0.9.0 offline checks cover opening ordinary card offers
  before skipping, choosing a divination and covered cell, and matching
  offscreen copies on large removal and transformation grids.
- [x] Allow a verified Test Subject revival through the live projection.
  A synthetic V10 decision can still play a legal untargeted card or end
  the turn. The previous live exception occurred before inference.
- [ ] Verify these changes in live play, including both phase transitions.
  Compare actual room completion and native targets with the preview.
  First versus last HP cannot measure damage across revivals.

- [x] Rescore the route at each new map stop. Offline tests cover an HP
  change that shifts a later fork while the next room stays fixed, a stale
  reply, and stable retries. The revised HUD label counts visited Elite
  nodes in this act. Live verification remains open.
- [ ] Evaluate prior elite encounter identities as observations in a future
  training version. Keep the live and simulator inputs aligned and exclude
  future encounters.

## V10 Balanced replay readiness

- [x] Compare the retained Boss replay policies and Forecast on a
  [third disjoint development panel](balanced-replay.md). The 2,400 actor
  retained its lead in Act 3 boss visits and observed wins.
- [x] Add a direct mixed V10 warm start with a separate sampler and
  resume checks. Preserve 12 attempts per update and Forecast credit.
  The preset previews 2,400 on the tested run and waits for confirmation.
- [x] Report Test Subject transitions separately for measured fights.
  Display reach and deaths by form with coverage in the boss report.
  Chart verified boss and later card pairs per replay attempt.
- [ ] Compare longer-run results to the starting policy and check the
  unmeasured Test Subject transitions before interpreting phase rates.

## V10 Boss replay readiness

- [x] Warm-start [Boss replay](../README.md#v10-boss-replay) from the
  completed Forecast actor. The preset requires explicit confirmation.
  On 2,400 deterministic assignments, 1,199 targeted Act 3 bosses,
  including 572 redirected from card menus to later decisions.
- [x] Isolated CUDA cost check on two copies of Forecast 2,500, schedule
  2410091. Both arms matched the source, all 40 initial cases and 160
  schedule slots. Both reloaded exactly with no replacements or failed
  alternatives. A separate 16-case check reproduced traces across worker
  reuse and unchanged original outcomes with replay off.

| Four updates per arm | Setup | First update | Mean of next three | Verified pairs / attempts | Act 3 boss pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forecast | 10.74 s | 17.40 s | 9.03 s | 31/48 | 2 |
| Boss replay | 10.78 s | 14.92 s | 9.72 s | 34/48 | 7 |

The warm difference was +7.6% on this small sample. No assessments ran.
The separate matched Act 1 check measured 44.834 s fresh, 4.880 s pooled
cold, 0.703 s median warm (63.75×) and 1.000 s including breeding and
saves. Local comparison files are under `runs/boss-cuda-ready-2410091/`.

- [ ] Compare win rates, verified replay yields, early-act survival and
  deck choices on longer runs. This check does not establish a strength gain.

## Returning-player evaluation

- [x] Verify the native player history used by frozen V8 evaluation.
  The simulator creates a player with zero prior runs. Five different
  training maps offered the same first three sets of card rewards as the
  first live game on a new profile. Across 39 valid replays of batch
  1,976, every run took Setup Strike then Anger. Changing only the
  prior run count to one produced 40 different first card menus in
  40 runs. The five detailed comparisons had identical observations and
  selected actions until the first rewards. Introductory rewards can
  repeat even on held-out maps. On the 39 previously seen maps with
  valid results in both settings, the same actor and archived draws
  cleared Act 1 in 37 games with zero prior runs and 14 with one.
- [x] Add an [independent CLI check](../README.md#frozen-ppo-evaluation) for
  returning players. On 2026-12-27, frozen V8 update 1,976 ran on groups
  1–5 with 50 maps each and action draw 73001. Each host reproduced
  its own five group result digests in a second evaluation.

| Prior runs | Valid | Invalid | Reached first boss | Cleared Act 1 | Cleared Act 2 | Won |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 246 | 4 | 228 | 203 | 144 | 9 |
| 1 | 250 | 0 | 134 | 72 | 18 | 0 |

Among the 246 pairs with both outcomes verified, Act 1 clears fell from
203 to 71. The original host alone cleared 142 maps and the returning
player alone cleared 10. The four invalid original runs reached an
abandon confirmation. They count separately from losses. These are
simulator results. Random live runs on a progressing profile have
different unlocks and draws. The live test profile had no seed field
in Standard mode and Custom was locked.

- [x] Check the alternate first area. The live test profile unlocked
  Underdocks after reaching Act 3. Two subsequent random runs reached
  Waterfall Giant and Soul Fysh respectively and lost. Neither boss
  appeared in either Overgrowth panel. The simulator uses the default act
  list even with one prior run.
- [x] Add a frozen `--underdocks` panel using the game's Underdocks epoch
  and act model. On the same 250 independent seed strings and fixed draw,
  the original observer rejected 20 trials during Waterfall Giant fights.
  The first group reproduced four duplicate death notifications on the
  same zero-HP boss. The [area-specific observer](../patches/divine-underdocks.patch)
  counted each confirmed defeat once. All 230 previously valid records
  stayed identical. The 20 recovered trials yielded eight Act 1 clears
  and twelve losses. The CLI reproduced all five diagnostic group digests.

| First area, one prior run | Valid | Reached first boss | Cleared Act 1 | Cleared Act 2 | Won |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overgrowth | 250 | 134 | 72 | 18 | 0 |
| Underdocks | 250 | 92 | 22 | 4 | 0 |

These are separate scenarios. Area selection changes the maps, encounters
and available content. Neither simulates the full unlock history of a
progressing player.

## Mixed V8 training

- [x] Preserve [update 1,976](handoff.md#resume-safely) and introduce
  [schema 13](../CODE_BIBLE.md#mixed-v8-training) for a separate returning-player
  learner. Split each 40-game update evenly between Overgrowth and Underdocks.
  Keep seven reserves per slot, disable targeted revisits and relic bonuses,
  and preserve original settings when resuming older checkpoints.
- [x] Verify native rewards and reuse on 2026-12-28. Each area produced eight
  distinct first card menus in eight games and all three expected first bosses.
  All 16 complete traces matched on reuse with zero replacements. The original
  actor on the new recurring panel cleared Act 1 in 18/50 Overgrowth and
  3/50 Underdocks games. All 100 were valid. Three reached Act 3, none won.
- [x] Compare two 25-update CUDA runs on temporary stores with the same
  run ID `1976001`. Warm start copied only the policy from 1,976. Both
  reloaded with identical learner bytes, histories and assessments. All
  1,000 primary slots matched by area, seed and draw. After replacements,
  992 matched. Four abandon confirmations, three nested event fights and
  one combat ID mismatch were rejected during training.

| Start | Act 1 clears in training | Replacements | Setup | First update | Later mean | Steps/s | Evaluation | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Policy from 1,976 | 283/1,000 | 5 | 17.99 s | 16.00 s | 4.77 s | 2,142 | 7.51 s | 159.39 s |
| Fresh | 1/1,000 | 3 | 18.11 s | 6.72 s | 2.06 s | 1,814 | 6.04 s | 83.73 s |

Steps/s uses update time only. Total includes simulator setup and the
25-update Act 1 assessment. The separate independent panels below ran after
timing. The warm start played 279,770 steps versus 102,084 from scratch.
The separate matched Act 1 speed check passed the 50× gate at 64.23×.
Build and verification took 6.505 s, fresh execution 42.623 s, first pooled
execution 5.281 s, warm median 0.664 s and warm training with save 0.880 s.

**Independent simulator results.** Five groups of 50 maps per area, draw
73001. Boss entries are counts for Acts 1, 2 and 3 respectively.

| Area | Policy | Valid | Invalid | Boss entries | Act 1 clears | Act 2 clears | Wins |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Overgrowth | Original 1,976 | 250 | 0 | 134 / 35 / 9 | 72 | 18 | 0 |
| Overgrowth | Warm 25 | 248 | 2 | 159 / 39 / 9 | 91 | 23 | 1 |
| Overgrowth | Fresh 25 | 250 | 0 | 7 / 0 / 0 | 0 | 0 | 0 |
| Underdocks | Original 1,976 | 250 | 0 | 92 / 9 / 2 | 22 | 4 | 0 |
| Underdocks | Warm 25 | 247 | 3 | 131 / 20 / 2 | 42 | 8 | 1 |
| Underdocks | Fresh 25 | 250 | 0 | 13 / 0 / 0 | 0 | 0 | 0 |

On common valid maps, the warm start improved Act 1 clears from 71 to 91
of 248 in Overgrowth and 22 to 42 of 247 in Underdocks. Two abandon
confirmations and three nested event fights were excluded without replacement.
This is one short run per initialization on previously inspected groups.
The two wins are too few to establish a reliable win rate. Live transfer
and the effects of further unlocks remain open.

Reproduce the [pilot](../tests/check_mixed_ppo.py) from the verified backup.
The second command checks traces, rewards and the recurring panel only.

```powershell
$env:PYTHONPATH = (Resolve-Path runs/torch-prototype).Path
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_mixed_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --history runs/ppo-baseline-3322684396578780-u1976 --cuda --updates 25
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_mixed_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --history runs/ppo-baseline-3322684396578780-u1976 --verify-only
```

## Mixed V8 learning experiments

- [x] [Analyze the mixed run](mixed-regression.md) by area, combat
  decisions, boss entry, cards and relics. Archive full learner states
  every 100 updates going forward. The dashboard compares recurring
  campaign results and flags sustained declines.
- [x] [Run four isolated experiments](mixed-regression.md#matched-training-experiment)
  for 100 updates each. Compare V8, a lower learning rate, seven
  action-conditioned predictions and one alternative play per selected
  campaign. Check optimizer resets separately.
- [x] [Evaluate five frozen policies](mixed-regression.md#frozen-comparison-after-100-updates)
  on common returning-player maps. The lower rate tied the source for
  Act 1 clears and won four games versus two for the source. The evidence
  is too limited to change training defaults. Keep the fresh panel reserved.
- [x] [Repeat the lower-rate comparison](mixed-regression.md#independent-rate-replications)
  on two independent schedules, checking all possible replacement draws.
  Rate 0.00003 beat control on both areas and reached Act 3 more often on
  all three schedules. All seven distinct frozen policies share 496 valid
  area and seed pairs. The source and rate policies averaged 31 final
  boss visits each. Full-HP healing remained above 99% in training.
- [x] [Measure late-game survival](mixed-regression.md#where-the-lower-rate-policies-died)
  by map room, boss, entry HP and available damage evidence. About two
  thirds of lower-rate Act 3 entries ended before the boss.
- [x] [Collect rest and late-combat alternatives](mixed-regression.md#prompt-pilot-results)
  and compare the frozen learner on 498 common campaigns. The pilot
  reached more final bosses but won three games versus four for the
  rate policy. Heal probability increased on the same 47 full-HP probes.
  Median warm training took 6.10 s and the matched Act 1 gate passed
  at 63.44×. This mode is isolated from the dashboard.

## V10 training

- [x] Transfer the V8 actor without changing initial probabilities. The
  [numeric attention projection](../CODE_BIBLE.md#v10-targeted-replay)
  adds 16,320 learned parameters. NumPy, Torch CPU and CUDA agree on
  shuffled menus, combat, rest alternatives and optimizer updates.
- [x] Expose lower-rate V8 and V10 in the [dashboard](../README.md#v10-targeted-replay).
  Preserve existing V8 and V9 resumes. Verify active and retained sources,
  cancellation, archive export, reload and frozen observer replies.
- [x] Run the [isolated comparison](mixed-regression.md#v10-pilot).
  On 1,000 V10 campaigns, 54 verified pairs included 18 full-HP rests,
  24 injured rests, five elites, five bosses and two later card menus.
  All 408 full-HP opportunities with Smith available still selected Heal.
- [x] Check [update 100](mixed-regression.md#v10-update-100) on the same
  development panel. Act 1 improved, but the policy won 0/500 and still
  healed at full HP in more than 99% of observed training opportunities.
- [x] Add [V10 Weighted replay](mixed-regression.md#v10-weighted-replay), an
  opt-in objective for surprising replay outcomes, and compare both
  warm starts. Record better, worse and tied outcomes of verified replays.
- [x] Measure the [second 100 updates](mixed-regression.md#v10-second-100-updates).
  Training wins increased from seven to sixteen. The policy still won
  none of the 500 development campaigns.
- [x] Test [Focused replay](mixed-regression.md#v10-focused-replay) with
  the same eight replay targets and a capped numeric attention update.
  The ten-update pilot traded fewer Act 3 entries for three wins.
- [x] Display 100-update blocks and validate a separate rotating panel
  in both areas on an isolated copy. Check failures resume from the
  original saved policy. See [rotation](../CODE_BIBLE.md#rotating-development-maps).
- [x] Review [2,000 Focused updates](mixed-regression.md#focused-replay-at-2000-updates)
  and compare [decks at boss entry](mixed-regression.md#deck-composition-at-boss-entry).
  Keep the 500 reserved maps sealed.
- [x] Verify [Trial, Fabricator, Test Subject and Battleworn Dummy](mixed-regression.md#returning-campaign-repairs)
  on the returning builds. Keep confirmed abandonment distinct from death.
- [x] Add [Tactical replay](../CODE_BIBLE.md#tactical-replay), verify action-conditioned
  predictions on NumPy and CUDA, and run a [matched pilot](mixed-regression.md#tactical-replay-pilot).
- [x] Measure [100 Tactical updates](mixed-regression.md#tactical-replay-at-100-updates)
  including late card coverage, final boss reach, wins and update timing.
- [x] Add [Coverage replay](../CODE_BIBLE.md#coverage-replay) with
  low-HP combat and late offer sampling, paired outcome differences and
  an explicitly selected, verified previous policy. Isolate Tactical training
  changes and check HP, block, intent and order on synthetic openings.
- [x] Compare [two more averaging windows](mixed-regression.md#additional-averaging-windows)
  and verify [two native losses](mixed-regression.md#two-verified-losses).
- [x] Add [Forecast replay](../CODE_BIBLE.md#forecast-replay) and an
  [overnight preset](../README.md#v10-forecast-replay) with explicit
  confirmation. Verify the previous policy, warm start, CUDA training,
  checkpoint reload and [500 matched campaigns](mixed-regression.md#forecast-pilot).
- [x] Compare [three reset strategies](mixed-regression.md#focused-reset-comparison)
  on matched training schedules and replay the
  [intact continuation and four-actor average](mixed-regression.md#intact-continuation-and-averaging)
  separately from the dashboard.
- [x] Separate [quiet Defends by playable alternatives and order](../README.md#defend-with-no-incoming-attack)
  and [verify both frozen policies](forecast-2500.md#defend-when-another-card-was-playable)
  on 400 matched simulator draws apiece.
- [x] Measure [last-energy decisions](mixed-regression.md#checking-missed-finishes)
  and replay all legal alternatives to 56 observed Defends. Separate
  immediate defeats, same-cycle wins and final fight HP.
- [x] Verify the [second panel](mixed-regression.md#second-development-panel-and-combined-results)
  on disjoint seeds and run a [duration comparison](mixed-regression.md#duration-pilot)
  using only sampled outcome pairs. Both are offline experiments.
- [ ] Test whether any gain on the [short pilot](mixed-regression.md#coverage-replay-pilot)
  persists across schedules, development campaigns and both areas.
  Leave final evaluation seeds sealed.

## Mixed recovery and V9

Mixed V8 run `4060282957518679` reached 2,500 updates. The following
replays used the saved actors, five groups of 50 maps per starting area
and draw 73001. These are 500 map and area combinations per checkpoint
on previously inspected groups. They are separate from training history.

| Mixed update | Valid after recovery | Act 1 clears | Act 3 reached | Wins |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 500 | 315 | 92 | 2 |
| 1,000 | 500 | 295 | 91 | 0 |
| 2,000 | 500 | 293 | 81 | 2 |
| 2,500 | 495 | 290 | 92 | 0 |

All 1,964 previously valid records matched exactly, including trace hashes.
Of 36 invalid games, 29 recovered through Punch Off, one through Living
Fog's summoned Gas Bomb and one through a Lord's Parasol reward follow-up.
The other five were Trial Double Down abandon confirmations at 2,500.
Leave these invalid. Never confirm, cancel or assign a defeat automatically.
The separate matched Act 1 speed check measured 5.682 s build and validation,
43.340 s fresh processes, 4.417 s first pooled batch and 0.600 s warm median
(72.20× against a 50× target). With breeding and persistence the warm median
was 0.839 s. This benchmark is separate from PPO.

### Paired V9 pilot

Both disposable learners imported the policy from mixed update 500.
Each started with fresh value estimates, turn projection and optimizer
and used run ID 1976001 in separate temporary stores. CUDA timings for
ten updates including collection, optimization and saves are below.

| Learner | Setup | First update | Mean of next nine | Act 1 clears during training | Replacements |
| --- | ---: | ---: | ---: | ---: | ---: |
| V8 | 12.06 s | 14.04 s | 5.24 s | 259/400 | 1 |
| V9 | 11.69 s | 11.68 s | 5.12 s | 235/400 | 0 |

Both restored exactly. 399 of 400 final slots matched. The V8 control
replaced an unverified Act 3 combat end on `SPIREZ0321`, draw 2976498.
Training costs depend on campaign length and CUDA startup. A single
short comparison cannot establish a speed or strength advantage.

In a second run, both learners were frozen after ten updates and tested
on the same 500 map and area combinations. All 1,000 results were valid.
Training draws were paired but the retrained V8 weights varied, so keep
these separate from the timing pass.

| Frozen policy | Overgrowth Act 1 | Underdocks Act 1 | Act 3 reached | Final boss reached | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| V8 control | 152/250 | 124/250 | 84 | 12 | 0 |
| V9 experiment | 147/250 | 117/250 | 65 | 17 | 1 |

The control alone cleared Act 1 on 100 pairs and V9 alone on 88.
Neither improved on the source's 315/500. The single win cannot establish
an advantage. During collection V9 still rested on 148 of 151 full-HP
visits and chose Defend in 159 of 492 possible basic Strike kills.
Those combat counts are estimates. Keep V9 optional and avoid a long
training commitment based on this pilot.

The Act 3 failure also reproduced cold at step 551. Fabricator had 1 HP
and an attack plus summon intent. Ironclad had 72 HP, 28 block and 3
Thorns. Native turn progress stopped with both sides reporting living
creatures. A win, death or summon outcome cannot be inferred from this
screen. Keep the trial invalid pending native post-turn evidence.

Reproduce with the [paired pilot](../tests/check_mixed_ppo.py).

```powershell
$env:PYTHONPATH = (Resolve-Path runs/torch-prototype).Path
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_mixed_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --history runs/ppo-baseline-4060282957518679-u2500 --updates 10 --cuda --compare-v9 500
```

## Live V8 audit

On 2026-12-27, frozen PPO update 1,976 played 14 solo Ironclad games at
Ascension 0 on a separate modded profile. The introductory run cleared
Act 1 and ended on floor 31. Its locked opening required selecting the
only starting fight. The following results exclude that run. Standard
offered no seed entry and Custom remained locked. The profile gained
unlocks between games, so these are descriptive results on random seeds.

| First area | Games | Reached first boss | Cleared Act 1 | Cleared Act 2 | Won |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overgrowth | 11 | 7 | 4 | 1 | 0 |
| Underdocks | 2 | 2 | 0 | 0 | 0 |

The longest run reached floor 44. The 13 ordinary runs needed no manual
strategy choices after starting the pilot. The companion sent 3,753
actions, including 2,836 decisions with multiple options, plus 171 separate
navigation actions. It handled both successive Precarious Shears removals
and the card prompt after Neow's Fury. Menu navigation and mandatory
postgame unlocks were manual.

- The model took 97 of 126 room gold rewards and left 544 gold behind.
  All 126 subsequent balance changes matched. Take Gold had the highest
  individual probability in 13 of the 29 skips.
- At all three full-health rest sites offering Smith, the model chose
  Heal with at least 99.8% probability. HP and deck stayed unchanged.
- Of 224 decisions with a legal Defend and only known nonattacking
  intents, 46 played Defend. Strike was available in 36. In eight cases
  it spent the last energy on Defend and ended the turn. Block fell to
  zero and both sides' HP stayed unchanged. Defend was the most probable
  individual action in five of the eight.
- The [basic Strike check](../src/training/decision_stats.py) found nine
  possible finishes and the model chose a finishing Strike in all nine.
  This estimate excludes fights with active powers or multiple living
  enemies and only considers damage from one or two basic Strikes.
  In the introductory run it blocked before killing a Twig Slime that turn.

Across all 14 runs, applying the training observation filter preserved
the input vector, legal mask and action slots on 4,313 live offers.
All 4,312 dispatched actions had positive probability under the frozen
model. One preview was interrupted by a player pause. Reformatting 1,420
combat decisions from five known simulator seeds as live offers also
preserved the vectors, masks and action mappings. These checks cannot
establish full game parity or verify every native effect.

**Interpretation.** The native simulator and live companion share a
policy representation. Starting conditions can still produce very
different games. The 30.8% live Act 1 clear rate (4/13 across both areas)
and 28.8% returning-player Overgrowth result (72/250) come from different
samples. Their similarity cannot establish identical mechanics or rule
out seed overfitting. The paired simulator results isolate player history
more directly than the live percentages.

## Where we are

See [current handoff](handoff.md) for the active run. The experiments below
are historical unless stated otherwise. The dashboard now trains through
death or Act 3 victory, not just the first battle or the Act 1 boss.

- [x] Benchmark resumed campaign training with real workers and disposable
  checkpoint writes. Verify trace equivalence and reload. The [16-generation
  check](handoff.md#speed-checks) reduced warm median time from 2.67 s to
  1.99 s on two maps. The two-second maximum remains unmet.

- [x] Give it eyes. Capture a monitor or a named window region with `mss`.
- [x] Expose a Pillow RGB image and a NumPy BGR frame through `ScreenCapture`.
- [x] Run `py src/main.py`, wait five seconds, and save one `screen.png` when
  the game is visible. The next successful run overwrites it.
- [x] Exclude window decorations and clip the observed two-pixel display
  overflow. See [capture findings](#capture-findings) for remaining checks.
- [x] Replay PNGs offline and annotate candidate health bars on the opening hand.
- [x] Read HP, energy and visible cost digits on the saved opening hand.
- [x] Read the opening attack amount and debuff marker. Check optional card
  numbers separately against the user's hand crop.
- [x] Match the opening hand's English titles to printed card definitions
  and export partial observations as JSON Lines with `--json`.
- [x] Encode those observations as fixed-size numeric inputs without strategy,
  outcome labels or run metadata. See [decision making](#decision-making).
- [x] Learn opposite reward assignments offline in a synthetic one-step task.
- [x] Read three opening offer titles on one real event and run a separate
  [synthetic genetic experiment](#first-battle-experiment).
- [x] [Monitor synthetic evolution locally](../README.md#training-dashboard).
  Four dashboard runs (seeds 42, 13, 89 and 2026; 30, 45, 60 and 80
  generations respectively) produced 430,000 training trials. Seed 2026's
  fixed joint evaluation rose from 11.8% to 68.0%. Different seeds also
  change the task. This is neither a controlled comparison nor game evidence.
- [x] Train and evaluate a policy on verified isolated simulator transitions.
- [x] Verify an opt-in live combat turn using the game mod. The screenshot
  reader remains diagnostic only.
- [x] Compile the [standalone observer](../live/README.md) against v0.111.1
  and verify C# observation replacement and Python reading on synthetic turns.
- [x] Verify mod loading and a turn-start snapshot against the visible hand.
  The generation 497 champion played Strike, Defend, Defend and End turn
  against Fuzzy Wurm Crawler. Confirmed F7/F9 changes during the preview,
  F8 pause and four completed moves on the turn two overlay.
- [x] Compile Spire Observer 0.3.0 and compare synthetic opening and map
  frames against the campaign policy in both network layouts. Preserve
  run-level pause, delay and history across rooms.
- [x] Compile 0.4.0 with treasure voting and in-combat selection support.
  Offline tests check incomplete holder sets, duplicate cards, pending
  combat actions and stale previews. The [optional audit](../live/README.md#optional-decision-log)
  distinguishes offers, model previews, local dispatch and navigation.
- [ ] Verify live Neow options, routing, rewards, rest, shops, treasure,
  multi-enemy targeting, potion actions, prompts and fight
  boundaries in future authorized tests. Keep unsupported menus manual.

**Live capture conditions only.** Use Windows, a visible unobstructed game, English UI,
one character (Ironclad, single-player Standard), and one recorded window
size and UI scale. Start at the first act's opening offer, before combat.
Let a human launch the game and start runs. No multiplayer or background play.

## Campaign playtest follow-up

**First 0.4.0 audit.** Run `1005279504291770`, generation 472, model #19.
There were 76 previews and 75 dispatches. A player pause cancelled
one map preview. The final event was Room Full of Cheese, Search on
floor 7. No subsequent observation confirmed the outcome.

- [x] All four reward rooms offered gold. Floor 2 explicitly skipped it.
  Floors 4, 5 and 6 proceeded with gold available. No gold gain appeared
  in subsequent observations. The model saw card offers in all four rooms.
  Perfected Strike, Unrelenting and Cinder appeared in the next deck
  observations. Floor 6 left the card offer untouched.
- [x] All 13 End Turn moves were forced at zero energy. The model used
  Mazaleth's Gift and discarded Attack Potion. This one session cannot
  establish a general rate. No treasure, in-combat hand selection or
  Hefty Tablet prompt occurred.
- [x] [Provisional path planning](../live/README.md#plan-a-route-before-combat)
  uses the same policy on the visible map through the boss. Offline replay
  of seven recorded map requests checked six actual map moves and a
  cancelled preview. With planner seed 1 the opening projection reached
  Vantom's row 16, matching the first four actual destinations and
  diverging on row 5. This projection held inventory fixed and simulated
  no fights. The recorded game used per-room sampling. All 69 non-map
  replies matched the original sampler on identical offline draws.
- [x] Observer 0.5.0 draws the checked route on a separate map layer.
  All seven recorded requests produced full routes in an offline
  Python-to-C# replay. Pausing cancelled all seven moves. A standalone
  headless Godot scene checked drawing callbacks, scrolling, scale,
  visibility, replacement of the map parent and unchanged button order.
- [x] The first overlay screenshot showed six normal rings about 37 px
  above and left of their icons. A synthetic 56-unit button at 4/3 scale
  reproduced a 37.33 px error on both axes. The pivot-based correction
  passed the standalone Godot check at 75%, 100%, 133⅓% and 200% scale.
- [ ] Verify corrected in-game alignment, contrast, the paused map and revisions after rooms during
  a supervised playtest. Test route quality separately before any
  change to training.

These are player observations. Check the offers the model received, its
chosen actions and what the game actually applied before assigning a cause.

**Live V8 spot check (2026-12-27).** The first new-profile Ironclad A0
game opened with a forced fight. Keep it separate from standard starts.
Replaying the recorded offers through frozen update 1976 gave these
probabilities for decisions dispatched in the real game.

- Against a buffing Nibbit, two copies of Defend together had 45.9%
  probability on one turn and 46.2% on another. The model played one
  on each turn.
- Against a 5 HP Twig Slime, Defend had 38.6% and Strike had 26.9%.
  The pilot played Defend and then killed the slime with Strike that
  turn. Count the ordering separately from losing a kill.
- With only 16 gold left to take on floor 6, Take had 15.6%, Skip
  had 47.1% and Leave had 37.4%. The pilot chose Leave. The next
  map request still showed 155 gold. All four earlier Take Gold
  dispatches increased the balance.

These individual cases establish that the policy can choose these actions.
Measure frequency and survival separately across independent runs.

The first test beat Vantom and died to Entomancer on floor 31. The next
Standard run started at Neow. Observer 0.8.0 missed two short F8 taps
there. A standalone Godot check reproduced a tap lost between frames.
Observer 0.8.1 started on the first tap after reloading that same opening.
The audit showed option 2 (Neow's Torment) dispatched and Neow's Fury
added to the deck. The run continued to combat without manual picks.

**Offline evidence.** The [frozen probe](../live/README.md#inspect-a-frozen-model-offline)
used run `1005279504291770`, generation 472, model #19 at a synthetic
floor 6 with 58/80 HP and 115 gold. On a gold-only menu it assigned
97.35% to leaving, 2.23% to taking gold and 0.43% to skipping gold.
With gold available, the mean chances of taking each card position
across all orders of Pommel Strike, Shrug It Off and Anger were
67.2%, 3.0% and 7.2%. Marking gold resolved with inventory unchanged
shifted those to 3.0%, 0.8% and 81.0%. Compare this position sensitivity
when testing models that share weights across card options.

The ten distinct retained champions (generations 472, 468, 467, 487,
485, 500, 499, 466, 486 and 479) all assigned their highest probability
to leaving the gold-only menu, with a range of 97.3% to 98.7%. In each
of the six orders, every model gave its highest **card** probability
to the first card with gold available and the third card with gold
resolved. Both occupy the third action slot because Take Gold and Skip
Gold precede the cards. All ten favored taking the example Anchor.
These policies share ancestry and the menus are synthetic.

The example Anchor chest gave Take 98.2%. A skippable three-rare
Hefty Tablet example before Injury gave Skip 16.2%. The local build
offers the rare choice before adding Injury, including when skipped.
End turn was legal at both 1 and 3 energy. Immediate Fire Potion use
had 21.7% and 22.2% probability respectively. These are individual
synthetic menus. Actual play frequencies and the reasons for earlier
missed rewards remain open.

- [ ] Measure skipped gold and untouched card offers across independent runs.
- [ ] Some reward sequences end early. With Hefty Tablet, the pilot took
  the Injury but left the rare card behind. Trace both steps.
- [ ] In chest rooms, the pilot leaves without taking the relic.
- [ ] Verify both the upgrade and exhaust prompts in the game and the
  return to normal combat on 0.4.0.
- [ ] A model need not spend all its energy every turn. Check whether it
  can end a turn when playing more cards would hurt. Treat leftover
  energy as a diagnostic, not an automatic penalty.
- [ ] Models appear to use most potions as soon as they get them.
  Compare immediate use with saving potions for later fights.

### Reward order experiment

The [v4 policy](#reward-curriculum-and-shared-menu-scoring) shares scores
across reward slots. Menu permutation tests pass. A matched comparison
of reward choices against the earlier policy remains open.

### PPO training

See [future experiments](next-steps.md) for the speed, generalization,
model and live-control backlog.

#### V8 CPU scheduling and attention

- [x] Run the [CPU comparison](../README.md#cpu-worker-comparison)
  on the frozen recovery copy at 1,600. Discard the first sweep because
  a game was running during part of it. In the clean sweep each simulator
  pool ran 40 cold games and all three replay configurations ran the
  same 80 warm games. All 1,400 games matched the archived trace digests
  without retries. These are repeated schedules, not independent evaluations.

  | Simulator processes | 3 replay | 4 replay | 6 replay |
  | ---: | ---: | ---: | ---: |
  | 8 | 7.919 s | 7.474 s | 7.459 s |
  | 10 | 6.645 s | 7.058 s | 6.667 s |
  | 12 | 6.246 s | 6.147 s | 6.753 s |
  | 14 | 5.930 s | 6.189 s | 6.399 s |
  | 16 | 6.524 s | 6.224 s | 5.945 s |

  Cells are mean seconds per 40 campaigns, including the replay wait,
  on schedules 1,596 and 1,597. Compare within this table. The full
  six-panel test includes three shorter schedules. The two fastest
  cells differed by 15 ms. CPU usage was approximately 65% at eight
  simulator processes and 87–93% at sixteen. Three replay processes
  at sixteen simulators left 0.977 s of replay on the critical path.
- [x] Broadcast a single attention query over its legal choices and
  reuse the row indices for combat, map, menu and sphere observations.
  On synthetic V8 inputs the median forward pass went from 134 to
  120 µs for combat, 113 to 102 µs for the map, and 104 to 92 µs for
  the picker. Compare V5–V8 hidden states, action probabilities and
  V8 singleton gradients exactly against the general path. Retain
  the original reduction order, simulator rules and checkpoint format.
- [x] Recheck the full six panels after closing the competing game.
  Each run matched all 144,219 steps across 240 campaigns with no
  retries. The original 16 + 4 baseline took 6.327 s to prepare, 12.398 s
  for the first batch and 5.807 s per warm batch. The following trials
  include the single-observation optimization and prestart replay processes.
  Cold times in that harness exclude replay pool startup.

  | Simulator + replay | Scheduling | Cold | Warm mean | Final replay wait |
  | --- | --- | ---: | ---: | ---: |
  | 16 + 4 | Normal | 12.025 s | 5.757 s | 0.266 s |
  | 16 + 4 | With replay profiling | 12.295 s | 5.634 s | 0.255 s |
  | 14 + 3 | Normal | 11.432 s | 5.899 s | 0.296 s |
  | 16 + 6 | Normal | 11.930 s | 5.606 s | 0.233 s |
  | 16 + 6 | Repeat | 12.173 s | 5.742 s | 0.243 s |
  | 16 + 4 | Two cores reserved for replay | 13.849 s | 6.267 s | 0.228 s |
  | 16 + 4 | Longer maps first | 12.032 s | 5.638 s | 0.224 s |
  | 16 + 6 | Longer maps first | 12.082 s | 5.625 s | 0.221 s |

  The six-encoder results overlap the four-encoder results. Gains are
  small and may vary by machine. The partition kept SMT siblings together.
  Windows confirmed the masks on all 16 Godot hosts and four replay
  processes. Ordering used each seed's mean steps over the previous 50
  updates with 575 for unseen seeds. Only dispatch order changed.
  Keep normal Windows scheduling and the existing dynamic assignment.
  Neither historical ordering nor affinity earned a production change.

  With four encoders, submission to start averaged 477 ms per warm
  campaign including queueing. Encoder completion to the parent's
  result callback averaged 20 ms. Python garbage collection during replay
  took 0.294 s of the pooled 15.37 s per warm batch. These overlap
  simulation. This check did not measure .NET garbage collection or
  the isolated native host's pipe latency separately.
- [x] Keep 16 simulators and four replay workers. Each CUDA test started
  at 1,600 on a separate temporary copy. Both produced 87,375 decisions
  across 200 games. Each checkpoint reloaded exactly, and the first four
  training cases matched cold and reused hosts. CUDA training can yield
  different weights. The fixed-actor panels above check gameplay parity.

  | Seconds | Earlier 16 + 4 | New 16 + 6 | Final 16 + 4 |
  | --- | ---: | ---: | ---: |
  | Setup | 5.467 | 6.281 | 6.444 |
  | First update | 16.786 | 18.458 | 16.728 |
  | Warm collection | 5.211 | 5.313 | 5.129 |
  | Warm replay wait | 0.267 | 0.219 | 0.257 |
  | Warm learning | 2.342 | 2.445 | 2.425 |
  | Warm save | 0.110 | 0.111 | 0.110 |
  | Warm update | 7.993 | 8.154 | 7.987 |
  | Full five updates | 55.97 | 59.18 | 56.87 |

  Warm means cover four updates. The earlier job is historical context.
  The two new jobs ran after closing the game. The extra encoders reduced
  waiting but increased total time. The final collection plus wait
  averaged 5.386 s. No material end-to-end speedup has been established.
  The separate Act 1 gate measured 45.412 s fresh, 4.728 s pooled cold,
  0.615 s warm median (73.80×), and 0.863 s warm training with saves.
  This compares worker reuse against launching fresh processes.

#### Headless campaign dispatch

- [x] Share compiled .NET readers only after resolving the property or
  field on the concrete type. The dedicated headless server blocks on
  its input pipe between requests and now uses a 100 µs idle sleep
  setting. The engine still handles continuations on its own context.
  No edits to the gameplay core, map generation, legal moves, combat,
  RNG, rewards, policy or V8 checkpoint format.
- [x] Use the [matched benchmark](../README.md#matched-simulator-benchmark)
  on the saved 1,600 recovery copy with the last six schedules, updates
  1,595–1,600. The actor was frozen for all 240 games. All 144,219
  steps matched through the action and state trace digests, with zero
  retries. Expected digest for that exact actor and history is
  `d076a7f14edbb97663bb833d25ca633eb1cf3dc2fb54963e8fef0dd88ed09542`.
  Collection includes replay wait. One cold batch precedes five warm
  batches with different schedules.

  | Measurement | Previous | Shared readers and shorter idle sleep |
  | --- | ---: | ---: |
  | Build and verify | 6.244 s | 5.477 s |
  | Cold collection | 12.294 s | 11.824 s |
  | Warm collection mean | 5.971 s | 5.642 s |
  | Warm collection median | 5.550 s | 5.268 s |
  | Warm steps per second | 4,016 | 4,250 |

  A repeat matched the same digest with no retries. It took 12.861 s
  cold and 5.738 s per warm batch (4,179 steps/s). The two optimized
  runs reduced warm collection wall time by 3.9–5.5%. Aggregate native
  processing across workers was close (43.63 s before, 43.58 and 42.46 s
  after). Host and pipe waiting varied. The 12-worker
  variant averaged 5.883 s. More constructor and two-argument method
  caching averaged 5.749 s at 16 workers. Both alternatives matched
  the same digest and were left out.
- [x] On a disposable five-update CUDA continuation, setup took 5.467 s,
  the first update 16.786 s, and the full job 55.97 s. The four warm
  updates averaged 7.993 s (5.211 s collection, 0.267 s remaining replay
  wait, 2.342 s learning, 0.110 s saving). The earlier CUDA job averaged
  8.273 s warm. Both had 87,375 decisions. GPU weights can differ across
  runs. The new checkpoint reloaded exactly and four training campaigns
  reproduced on cold and reused workers. These are short timing samples.
  The separate Act 1 gate measured 40.852 s fresh, 4.626 s pooled cold,
  0.655 s warm median (62.33×) and 0.891 s training including saves.

#### V8 CUDA and native profiling

- [x] Run [optional CUDA learning](../README.md#optional-cuda-learning)
  on the RTX 5070 Ti using PyTorch 2.11.0+cu128. The matched test used
  40 campaigns from update 1,600, 17,456 decisions and 207 optimizer
  steps per pass through the benchmark. Three warm repetitions gave
  median learning times of 3.934 s on NumPy and 2.407 s on CUDA
  (38.8% lower). Maximum absolute weight difference was 2.05e-10 or
  less. Long-run equality and policy quality remain untested.
- [x] Instrument 20 exclusive native campaign stages. Reuse hashing
  buffers, cache type and serializer metadata, and avoid grouping small
  menus with distinct action IDs. All five CPU learner hashes matched
  the earlier V8 turn pilot. Warm collection averaged 5.335 s versus
  5.246 s previously, so a simulator speedup is unproven. End turns
  (16.4%), card plays (15.5%), choices (10.3%) and map setup (9.3%)
  led the CPU run's aggregate native time. Parallel stage times overlap.
- [x] Compare isolated five-update continuations on this host. All
  87,375 decisions across the 200 games matched in count by update.
  Both learners reloaded exactly and four opening campaigns reproduced
  across cold and reused workers. Each warm mean covers four updates.
  Setup, shutdown and the first update are included in the job total.
  Some verification overlapped the jobs. Treat the short timings as
  indicative and use the fixed-rollout benchmark to isolate learning.

  | Seconds | NumPy | CUDA |
  | --- | ---: | ---: |
  | Setup | 5.517 | 5.643 |
  | First update | 15.162 | 17.524 |
  | Warm collection | 5.335 | 5.304 |
  | Warm replay wait | 0.247 | 0.333 |
  | Warm learning | 4.186 | 2.376 |
  | Warm update | 9.957 | 8.273 |
  | Five updates overall | 62.30 | 58.08 |

  The Act 1 speed gate measured 39.460 s fresh, 4.589 s pooled cold,
  0.635 s warm median (62.19×), and 0.899 s median training with saves.
  This gate uses its own CPU host.

#### V8 job timings

- [x] Reuse policy bytes within one worker pipe, buffer host replies, gather
  entity blocks, accumulate action gradients in order and reuse Adam scratch.
  On the same five updates from 1,600, all five saved hashes matched.
  Setup took 6.112 s, the first update 15.121 s and four warm updates
  averaged 9.694 s versus 10.056 s before (3.6% lower). Overall elapsed
  was 61.80 s versus 63.75 s. The separate Act 1 gate measured 45.682 s
  fresh, 4.563 s cold pooled, 0.627 s warm (72.88×) and 0.885 s training.
  Recheck on longer jobs before treating this small gain as stable.
- [x] Measure real campaign, replay, learning, save and assessment time
  independently. Two isolated continuations from update 1,600 produced
  identical learner hashes at all five saves, including one reserve trial.
  The baseline took 65.74 s overall and the instrumented run took 63.75 s.
  Median warm updates were 10.388 s and 10.120 s respectively. This short
  comparison does not establish a speedup.
- [x] Average the four instrumented warm updates. Campaign collection took
  5.437 s, remaining replay wait 0.219 s, learning 4.230 s and checkpoint
  saves 0.112 s. Within learning, forward passes including minibatch setup
  averaged 2.057 s, backpropagation 1.524 s, Adam 0.453 s and loss 0.166 s.
  The replay encoders performed 15.181 s of combined work in parallel.
- [x] On a separate disposable copy, repeat the saved update 1,600 evaluation.
  Cold pools took 6.778 s for Act 1 and 16.080 s for campaigns after build.
  Combat probes took 0.056 s. The stored report, next learner and four
  campaign trajectories across cold and reused workers matched.
  The separate matched Act 1 benchmark measured 45.465 s fresh, 4.563 s
  pooled cold and 0.643 s warm (70.68×), with 0.862 s median full training.

#### V8 action outcomes

- [x] Extend the training-only predictions for turn defeat, player HP loss
  and remaining fight duration with the selected choice. The 192 added
  weights start at zero and preserve all existing predictions on upgrade.
  On a disposable continuation from 1,600, setup took 6.165 s and the
  first update 15.548 s. The four warm updates averaged 9.519 s (median
  9.406 s), including 5.246 s collection, 0.314 s replay wait, 3.770 s
  learning and 0.115 s saving. The five-update job took 61.56 s including
  setup and shutdown. The warm updates had 2.1% fewer decisions than
  the speed-only control. Only the speed-only comparison holds play fixed.
- [x] Freeze each learner and run the same 50 independent maps from each of
  five groups on draw 73001. The original checkpoint reached 70 final
  bosses and won 6/250 (95% Wilson interval 1.1–5.1%). The disposable
  update 1,605 reached 75 final bosses and won 5/249 (0.9–4.6%).
  SPIREQ1546 reached an unsupported abandon confirmation and remained
  invalid. The two panels took 32.66 and 36.48 s plus builds, with
  other checks running during the second panel. The larger stages were
  tested on synthetic cases. The separate 500 fresh maps remain reserved.
- [ ] Check for a sustained improvement over more updates. The short pilot
  still chose Defend on 83/220 estimated Strike finishes and 845/5,964
  nonattacking opportunities, and healed at 161/163 full-health rest
  opportunities. These are diagnostic counts across training decisions.
  They do not demonstrate a benefit from the new predictor.

- [x] Compare Act 2 and Act 3 boss reach and wins, boss entry conditions,
  and observed card and relic additions across training windows or the latest
  held-out panel. Rechecked boss attempts and final inventory copies against
  4,000 saved training campaigns from updates 1,401–1,500. Earlier inventory
  snapshots can miss transient items. Offer rates are unavailable.

- [x] Default to V8 in the [dashboard](../README.md#ppo-training), isolate
  pre-upgrade history, and show campaign progression, combat and reward
  choices, prediction loss and held-out rates. Check V8-only PPO selection
  in [Live Play](../tests/live_play.test.cjs) with offline fixtures.

- [x] Compare frozen V7 update 1,500 against update 1,100 on 500 independent
  maps with the same two draws. The V7 phase ended at 1,500.
  Training slots reserved for revisits disproportionately reach later acts.
  In a separate uniform sample of 320 familiar maps, 318 were valid, 95
  reached the final boss and four won. This offers limited evidence for
  memorization. The win counts are small.

  | Update | Valid | Act 1 clears | Reached Act 3 | Reached final boss | Victories |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 1,100 | 992 | 903 | 478 | 217 | 18 |
  | 1,500 | 998 | 899 | 528 | 273 | 14 |

- [x] Check blocking in the 318 familiar campaigns. Of 298 Defends on
  possible Strike finishes, 160 were followed by a kill in the turn cycle.
  With one energy remaining, 29 of 31 Defends left the fight ongoing.
  All 25 finishing Strikes in that subset led to a confirmed kill. These
  are different states. Unchosen moves were not replayed.
- [x] Add a [596,656-parameter actor](../src/training/attention.py) with
  finer numeric representations and three immediate outcome predictions
  conditioned on the chosen move. Keep PPO rewards, legal actions and
  the state-only value baseline intact. Add 8,000 total training maps
  and reserve a new 500-map independent panel behind `--fresh`. Test
  the new panel using synthetic replies only. Keep the native panel unused.
- [x] Migrate a disposable copy of the saved learner. Before learning,
  V8 reproduced all 50 Act 1 results, 100 recurring campaigns, eight
  complete training trajectories and the [180 paired examples](../src/behavior_probe.py).
  The new training range endpoints both completed in the simulator.
  Probe results now accompany every 25th V8 update, including a separate
  pre-upgrade V7 comparison when available.
- [x] Compare four expanded updates on V7 and V8 copies with the relic
  bonus off. Each ran its own training schedule. Both restored the learner,
  retained the earlier actor and matched four fresh and reused trajectories.
  No experimental weights were deployed.

  | Measure | V7 | V8 |
  | --- | ---: | ---: |
  | Build and verification, seconds | 6.398 | 6.102 |
  | First full update, seconds | 15.987 | 15.689 |
  | Median subsequent update, seconds | 10.451 | 10.209 |
  | Four updates including learning and saves, seconds | 47.118 | 46.561 |
  | Decisions | 70,638 | 67,816 |
  | Reached Act 3 | 99 | 98 |
  | Victories | 5 / 160 | 0 / 160 |
  | Defend with a possible Strike finish | 166 / 275 | 131 / 231 |
  | Defend against nonattacking intents | 860 / 5,102 | 738 / 5,042 |

  The V7 run replaced a confirmation to abandon. V8 replaced an
  unexpected combat end in Act 3. Wall time was similar, with fewer
  decisions in the V8 sample. Different maps limit strategic comparisons.
- [x] The separate matched Act 1 check passed the 50× threshold at
  70.47×. Build and verification took 6.376 s, fresh processes 45.817 s,
  first pooled batch 4.667 s, median warm evaluation 0.650 s and median
  warm training including breeding and saves 0.888 s. Three two-room
  200-case batches matched the baseline at 16.82×, 16.64× and 16.93×.
  The first including preparation took 14.399 s. Eight reused trials
  matched fresh traces. The worker rejected a mid-trial reset.

- [x] Repeat four updates with the same map and action draw in each
  training slot for V7 and V8. Both used the frozen update 1,500 learner
  as the starting point. Draw 1,280 maps without replacement from the
  shared 2,000 in their listed order using Python 3.13 `Random(8851500)`
  and `sample`. Pair them with draws starting at 81000. Use the first 160
  as four 40-game batches, the rest as seven reserve rounds. If either
  model cannot complete a trial, use the next reserve for both. This
  happened once at a confirmation to abandon. Use expanded credit without
  a relic bonus. The first 40 trajectories matched before learning.
  The paired experiment used separate worker pools for the two model
  sizes after a shared encoder buffer rejected the size change.

  | Measure | V7 | V8 |
  | --- | ---: | ---: |
  | Training victories | 2 / 160 | 2 / 160 |
  | Defend on possible Strike finish | 117 / 206 | 115 / 217 |
  | Defend against nonattacking intents | 790 / 5,071 | 843 / 5,175 |
  | Frozen recurring panel reached Act 3 | 56 / 99 | 56 / 100 |
  | Frozen recurring panel reached final boss | 32 / 99 | 33 / 100 |
  | Frozen recurring panel victories | 1 / 99 | 1 / 100 |
  | Strike probability at exact damage | 38.22% | 22.54% |
  | Strike probability one short | 37.73% | 22.10% |

  One recurring V7 trial stopped at an unconfirmed first combat decision
  without a living enemy. No assessment map was replaced. Both models
  showed less than a one-point change in Strike probability at the kill
  threshold. Neither short comparison demonstrates stronger play.
- [x] Verify the saved V8 assessments on the original environment. Act 1
  clears were 44/50 at 1,525, 47/50 at 1,600 and 46/50 at 1,975.
  The recurring 100-game campaigns recorded one win at 1,600 and zero
  at 1,900. See [returning-player results](#returning-player-evaluation)
  for the separate frozen comparison.
- [ ] Compare the saved 1,525 combat probe with the V7 baseline.
  Keep the fresh panel out of tuning.

#### V7 combat and live follow-ups

- [x] Add [V7 combat attention](../README.md#v7-combat-attention) with 591,664
  actor parameters and ten training-only outcome predictions. Track
  possible basic Strike finishes, defensive choices, full HP rests, gold
  and the Cheese event outside learning. Expanded updates sample 40
  distinct maps from 2,000, with at most eight Act 3 revisits. The recurring
  campaign panel has 100 maps. The two-draw independent panel has 500.
- [x] Install Observer 0.8.0 with verified combat overlay support for
  generated cards, simple grids, discard and exhaust choices. The
  previous 0.6.0 files are backed up. Offline fixtures cover selection,
  follow-ups and parent action completion.
- [ ] Verify Skill Potion, Attack Potion, Headbutt and partial selections
  in a supervised game. The [live V8 audit](#live-v8-audit) covered
  other follow-ups, including Neow's Fury.
- [x] Recover genuine row-17 boss layouts and turn-start kills using
  verified map edges and independent opening rosters. On the original
  200-map panel, replay both fixed draws with each frozen V6 actor.
  The table uses all valid trials after these fixes. No replacements.

  | Saved update | Invalid before | Invalid after | Act 1 clears | Reached Act 3 | Reached final boss | Won |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 900 | 32 | 1 | 350 | 177 | 77 | 4 / 399 |
  | 1,000 | 36 | 0 | 339 | 168 | 68 | 2 / 400 |

  The sole remaining invalid was Trial Double Down on `SPIREY031`,
  draw 73001. Confirming would abandon the run. It remains unscored.
  These few wins give limited evidence about differences in strength.
- [x] Upgrade a disposable copy of V6 update 1,000. Action probabilities
  matched on all 17 synthetic scenarios before learning. All 50 Act 1 trials and
  49 previously valid recurring campaigns matched exactly. `SPIREX049`
  changed from invalid to confirmed death. On 100 recurring campaign
  maps the upgraded actor cleared Act 1 in 87 games, reached Act 3 in
  51 and won none. All trials were valid.
- [x] Recheck boss card choices using the same model that collected
  the trial. The independent panel exposed a larger potion belt on
  `SPIREV016` (draw 73001) that the legacy five-slot limit rejected
  after the fight. The replay now completes. The legacy limit remains
  in force for older policies.
- [x] Run the frozen V6 update 1,000 actor after migration to V7, before
  any further learning, on 500 independent maps with two fixed draws.
  All 400 results on the original 200 maps matched V6 exactly. Of 997
  valid campaigns, 833 cleared Act 1, 435 reached Act 3, 179 reached
  its boss and six won. Three abandon confirmations remained unscored
  (`SPIREV067` and `SPIREV119` on draw 73001, `SPIREV191` on 73002).
  No maps were replaced and the learner remained byte-identical.
- [x] Compare four expanded updates on copies of the same V6 learner
  with the relic bonus off. Both checkpoints reloaded exactly, retained
  the original actor and reproduced four trajectories with fresh and
  reused workers. Each model used its own training schedule.

  | Measure | V6 | V7 |
  | --- | ---: | ---: |
  | Build and verification, seconds | 5.353 | 5.585 |
  | First full update, seconds | 14.829 | 16.157 |
  | Median subsequent update, seconds | 8.331 | 9.387 |
  | Four updates including learning and saves, seconds | 40.987 | 43.465 |
  | Decisions | 66,015 | 67,876 |
  | Later-act revisits | 64 | 32 |
  | Invalid attempts replaced | 2 | 1 |
  | Reached Act 3 | 75 | 82 |
  | Campaign victories | 2 / 160 | 2 / 160 |

  V7 took 6.0% longer overall. Its 160 games included 74 Defends
  and 42 finishing Strike choices in 166 estimated finish opportunities,
  897 Defends in 4,488 choices with known nonattacking intents,
  153 heals at 153 full-health sites offering Smith, 1,752 gold takes
  and 1,339 skips, and 10 Search versus 11 Gorge choices. Finish
  estimates exclude powers and omit relics and on-play effects.
  These are decisions from a short pilot. Improved play is unproven.
- [x] The final matched Act 1 speed check passed the 50× gate at
  64.52×. Build and verification took 5.204 s, fresh processes 38.194 s,
  the first pooled batch 4.414 s, median warm evaluation 0.592 s and
  median warm training including breeding and saves 0.840 s. The PPO
  timings above measure separate three-act training jobs.
- [x] Repeat the two-room check. Three 200-case batches matched the
  baseline at 20.10×, 20.16× and 20.37×. Cold start including setup
  took 12.190 s. Eight reused traces matched fresh workers. The
  mid-trial reset was rejected.

#### Earlier PPO experiments

- [x] Evaluate V5 update 500 on 200 independent maps with two fixed
  draws. Of 396 valid campaigns, 325 cleared Act 1, 57 cleared Act 2,
  nine reached the Act 3 boss and one won. Two Trial abandonment prompts
  and two invalid map layouts remained unscored. This panel stays outside
  the practice schedule.
- [x] Add [V6 attention](../README.md#v6-attention) with 578,688 actor
  parameters, visible act and offer details, next connected map symbols,
  upgrade counts and learned card and relic interactions. Observer 0.7.0
  and both simulator hosts built successfully. Actual simulator rewards
  contained gold amounts, card upgrades and next rooms. Observer projection
  tests were offline. No live play was performed.
- [x] Predict HP after the next fight, reaching the next boss, finishing
  five subsequent floors and remaining completed campaign progress. The
  four training targets use verified outcomes and do not enter the actor.
  Expanded practice now reserves up to 16 of 40 starts for recent later-act
  maps with priority for repeated boss and elite deaths. Every trial still
  starts at Neow.
- [x] Verify the optional upgrade on copies of V5 update 500. The initial
  V6 actor reproduced all 50 saved Act 1 and 50 saved campaign cases.
  The dashboard training job resumed to 501, saved 40 games with one
  replacement and reloaded the same learner and history. Failed saves
  leave the previous learner intact. Earlier assessed V5 weights remain
  selectable. The original run stayed at update 500.
- [x] Time [five disposable expanded updates](../tests/check_ppo.py)
  per arm, starting at update 500 with no relic bonus. These are the final
  measurements. Both arms reloaded exactly and replayed four complete
  trajectories on fresh and reused workers.

  | Measure | V5 | V6 |
  | --- | ---: | ---: |
  | Build and verification, seconds | 6.006 | 6.696 |
  | First full update, seconds | 12.856 | 13.161 |
  | Median subsequent update, seconds | 6.217 | 8.314 |
  | Five updates including learning and saves, seconds | 37.354 | 47.139 |
  | Completed campaigns | 200 | 200 |
  | Decisions | 60,562 | 64,048 |
  | Later-act revisits completed | 50 | 76 |
  | Invalid attempts replaced | 2 | 6 |
  | Act 3 reached | 37 | 46 |
  | Victories | 0 | 0 |

  The two versions have distinct practice schedules. V6 took 26.2% longer
  overall. Three V6 replacements followed invalid map points and three
  followed incomplete enemy records involving Living Shield and Turret
  Operator. Both checks rejected those cases at that time. A first pass before
  reusing the training buffer took 37.382 and 44.712 seconds respectively
  with the same counts. Buffer reuse improved an isolated 12,320-decision
  optimizer test with byte-identical results. A full-session speedup and
  a win-rate improvement remain unproven.
- [x] Repeat the matched Act 1 gate with the new host. Build and verification
  took 6.079 s, fresh processes 45.103 s, the first pooled batch 4.621 s,
  median warm evaluation 0.634 s (71.19×) and warm training including saves
  0.872 s. The two-room benchmark matched all 200 cases in each of three
  batches at 16.37×, 17.28× and 17.10×. Cold start including preparation
  took 14.981 s. Eight reuse trials matched fresh traces and a mid-trial
  reset was rejected.
- [x] Add the optional [V5 attention policy](../README.md#v5-attention).
  It has 192 hidden units, four attention heads and 541,504 actor
  parameters versus 48 units and 496,583 parameters for V4. It jointly
  trains fight survival, act clear and campaign victory predictions.
  The action mask and strategy remain independent of the training targets.
  In a disposable expanded test the dashboard job started V5, saved
  40 games, restarted, resumed for 40 more games, completed accelerated
  50-map Act 1 and campaign assessments with no invalid attempts and
  reloaded the same optimizer and weights. No test weights were deployed.
- [x] Compare [fresh learners](../tests/check_ppo.py) on run ID 7 with
  the original paired schedule, no relic bonus and no retries. The first
  V5 prototype used attention only for the pooled context. It averaged
  floor 7.28 after 25 updates. The final model also uses the state and
  action dot products in its score. The table shows the final comparison
  with 1,000 training games per model and 50 valid frozen Act 1 games per
  model on draw 71001. Each learner reloaded exactly. Four trajectories
  per arm matched across warm, fresh and reused workers.

  | Measure | V4 | V5 |
  | --- | ---: | ---: |
  | Build and verify, seconds | 6.044 | 6.147 |
  | First full update, seconds | 5.985 | 6.948 |
  | Median subsequent update, seconds | 1.426 | 1.656 |
  | All 25 updates with saves, seconds | 45.085 | 53.838 |
  | Training decisions | 85,045 | 82,546 |
  | Mean floor on held-out maps | 8.82 | 10.56 |
  | Act 1 bosses reached | 2 | 9 |
  | Act 1 wins | 0 | 0 |

  Training excludes setup and separate assessments. V5 took 19.4% longer
  overall on this comparison. Avoiding copies of unused menu rows preserved
  both actor digests across runs. V5 warm median dropped from 1.716 s,
  while total training rose from 52.655 s. The final V5 training log loss
  for the three predictions was 0.1182. This is one initialization on
  recurring maps. Neither generalization nor prediction calibration has
  been established.

  The two **update 25** synthetic probes gave Defend probabilities of
  24.3% (V4) and 38.4% (V5) against Attack 12, 30.9% and 14.8% against
  Buff, and 30.7% and 35.9% against Defend. V5 preserved probabilities
  under hand swaps. At full HP Heal remained likely at 65.2% and 84.5%.
  The probability of taking a lone gold offer was 25.7% and 33.0%.
  Continue to check these behaviors separately from floor progression.
- [x] Reproduce all three reported behaviors in [offline probes](../live/ppo_probe.py)
  of V4 update 1500. With Strike, Defend, End Turn and one energy, Defend
  had 92.4% probability against Attack 12, 24.2% against Buff and 30.0%
  against Defend. Reversing the cards changed those to 78.4%, 32.9% and
  19.7%. Heal had 99.997% at 80/80 HP with Smith available. A lone gold
  offer had 68.5% take probability. A card pick in a mixed offer leaves
  gold unresolved. These are synthetic decisions, not play frequencies.
- [x] Replay all 40 invalid attempts from the ten historical campaign
  panels with their recorded actors, maps and draw 72001. After the
  [encounter fixes](../patches/divine-campaign-encounters.patch) and
  full-belt pickup check, 21 produced verified deaths twice each, including
  three of six at update 1500. Ten previously valid `SPIREX000` controls
  matched their complete stored cases. The remaining 19 reached Trial →
  Double Down. The native confirmation abandons the run. These attempts
  remain unscored. Historical reports were left intact.
- [x] Run [independent evaluation](../src/ppo_evaluation.py) on V4 update
  1500. Both draws had 197 valid, three invalid and one victory. 194 of
  200 new maps completed on both draws. All six invalids reached the
  Abandon Run confirmation. The two wins were against Glass and Test
  Subject. The table counts attempts on both draws, excluding invalids.

  | Act | Entered | Reached boss | Cleared |
  | --- | ---: | ---: | ---: |
  | 1 | 394 | 373 | 332 |
  | 2 | 332 | 156 | 71 |
  | 3 | 71 | 28 | 2 |

- [x] Restore the standalone Act 1 speed gate with startup presentation
  guards. The matched 600-trial check went from 46.20× to 71.60× with
  identical traces and verified checkpoint reload. The optimized build
  took 6.038 s, fresh processes 45.076 s, first pool 4.647 s, warm median
  0.630 s and training with saves 0.866 s. The earlier medians were
  0.985 s and 1.224 s. A final rerun with the room potion mask verified
  all 600 trials and checkpoint reload at 71.13×. It measured 5.896 s
  build, 45.288 s fresh, 4.705 s first pool, 0.637 s warm and 0.874 s
  training with saves. These measure Act 1 only. Eight separate two-room
  reuse traces matched and the host rejected a mid-trial reset. Three
  200-cell batches matched all cases and openings in 8.465, 8.225 and
  8.317 s after 6.551 s of preparation.

- [x] Run `1855907281086845` completed update 1500 with expanded training
  and the optional relic bonus off. The dashboard recorded 97 campaign
  victories in training, starting at update 663. The final frozen Act 1
  assessment had 43 wins in 49 valid games and one invalid trial.
  The separate full-campaign assessment at 1500 had 44 valid and six
  invalid games. Of the valid games, 39 cleared Act 1, nine reached
  Act 3 and none won the campaign. Across all ten full-campaign reports
  (600–1500), 70 of 460 valid games reached Act 3 with zero victories.
  The reports reuse the same 50 holdout maps. Exclude the 40 invalid
  games from outcome rates.
- [x] Recover exhausted PPO reserves in `fd4449f`. All 39 focused tests
  in `tests.test_ppo_training` and `tests.test_ppo_maps` passed. A disposable
  copy resumed at 1491, completed 1492 and reloaded identical learner
  bytes. The subsequent dashboard run reached 1500. See the
  [handoff](handoff.md#resume-safely) for the remaining popup limitation.
- [x] Compare expanded updates 501–512 against `49fb349`, from the same
  archived update 500. Each arm completed 480 campaigns with the same
  seven reserved replacements. All 12 packed learners matched byte for
  byte. Four cold and reused trajectories matched. In a separate replay
  of updates 501–503, all 120 complete worker replies matched, including
  compressed observations, actions, trace hashes and rewards.
  A separate 24-update check completed 960 campaigns, used 16 reserve
  games, reached the 64-trial worker limit and reloaded update 524 exactly.
  These disposable runs did not advance the saved update 500.

  | Seconds | Previous | Optimized |
  | --- | ---: | ---: |
  | Build and verify | 5.110 | 5.416 |
  | First full update | 9.968 | 9.015 |
  | Warm simulation and replay, median | 4.926 | 2.700 |
  | Warm learning, median | 1.382 | 1.323 |
  | Warm full update, median | 6.382 | 4.251 |
  | All 12 updates including saves | 81.637 | 58.452 |

  Total time fell 28.4% excluding setup, reload, shutdown and assessments.
  The warm median fell 33.4%. A temporary native timing probe attributed
  40% of step time in one warm batch to checking presentation callers.
  Resolving those branches at startup accounted for most of the gain.
  The intermediate version with compact replay and deferred replacement
  of failed workers took 74.576 s for the same 12 updates. Forcing a
  different compiler mode changed game outcomes. Restricting the learner
  to a single BLAS thread changed the weights. Neither change shipped.

  The separate Act 1 comparison passed trace and checkpoint checks but
  missed its 50× speed target at 43.52×. Build and verification took
  5.079 s, fresh processes 38.628 s, the first pool 4.554 s, warm
  evaluation 0.888 s median and training with saves 1.098 s median.
  The two-room reuse check matched eight fresh traces and rejected a
  mid-trial reset. The two-room timing comparison was not rerun.
- [x] Compare five identical expanded updates (501–505, 200 complete
  campaigns each arm) from disposable copies of the archived update 500.
  Before and after parallel replay and the minibatch changes, builds took
  6.043 and 5.945 s. The first full update took 13.943 and 9.632 s.
  Median warm update time including learning and saves fell from 9.687 to
  6.317 s. Five updates took 54.019 and 35.129 s excluding build and reload.
  All five packed learner hashes matched. Four cold and warm trajectories
  matched exactly. Both schedules needed three replacement games for
  unsupported native prompts or errors. The separate Act 1 benchmark
  built in 5.954 s and took 45.382 s fresh, 4.849 s for the first pool,
  0.898 s median warm (50.55×), 1.184 s median including breeding and saves.
- [x] Compare the two-point bonus on disposable branches starting at 500.
  Over three updates each, outcomes alone recorded 274 confirmed pickups
  and the bonus recorded 264. On the 50-map campaign panel, outcomes alone
  reached Act 3 four times (49 valid, 30 Act 1 wins), the bonus zero
  (46 valid, 23 Act 1 wins). Neither cleared Act 3. These counts include
  different opportunities and too few updates to establish a benefit.
  Keep the optional bonus off by default.
- [x] Resume from update 500 on disposable copies, sample 500 new seeds,
  revisit later-act training maps and credit noncombat decisions across
  fights. Checkpoint the optional two-point confirmed relic bonus per
  batch. The initial isolated update 504 campaign panel had 48 valid
  trials, two invalid trials and 32 Act 1 wins. This is a pipeline check.
  Longer-run improvement is still unmeasured.
- [x] Add [PPO training](../README.md#ppo-training) as an independent
  simulator job. Keep the v4 observation and action layout and the
  existing campaign fitness. Train one actor, its embeddings and a value
  estimator from complete games. Save the optimizer after each update.
- [x] Launch a frozen PPO update from [Live Play](../live/README.md).
  Verified the saved fingerprints for updates 500 and 425 of run
  `1855907281086845`. Both returned legal moves on synthetic opening,
  map, combat and reward prompts with the game launch mocked. The PPO
  database stayed unchanged. The [later V8 audit](#live-v8-audit)
  used the standalone launcher for real games.
- [x] Verify four identical cold and reused trajectories and the matching
  frozen campaign cases. The isolated run with ID 7 completed 25 updates
  (1,000 games) and restored the exact learner at updates 1, 10 and 25.
  The first update took 7.391 s, median subsequent update 3.365 s and
  total training 91.188 s. Including builds, verification, evaluation and
  shutdown, the job took 112.796 s. On draw 71001 the frozen actor reached
  the boss twice, won zero times and averaged floor 8.82 and 8.58 kills
  across 50 valid Act 1 maps. The assessment also reloaded exactly.
- [x] Recheck the existing 600-trial Act 1 benchmark. Build and verification
  took 5.962 s. Fresh evaluation took 45.277 s, first pooled batch 4.692 s,
  median warm evaluation 0.905 s (50.01×) and median warm training with
  breeding and saves 1.149 s. Trace and checkpoint comparisons passed.
  This ratio measures worker reuse on the fixed Act 1 workload.
- [x] Run the [matched comparison](../tests/check_ppo.py) with run ID 7.
  All three methods used 1,680 training games without retries. PPO started
  from the same weights as the first member of each 25-model population.
  Compare the final PPO policy to each population's qualification leader.
  All 50 held-out Act 1 maps were valid for all methods on each draw.

| Training method | Training budget | Mean floor on 71001 | Mean floor on 71002 | Bosses in 100 games | Act 1 wins |
| --- | --- | ---: | ---: | ---: | ---: |
| PPO | 42 updates | 10.54 | 9.36 | 12 | 0 |
| Evolution | 24 generations | 6.64 | 5.88 | 0 | 0 |
| Hybrid | 14 generations | 5.54 | 4.94 | 0 | 0 |

PPO reached higher floors on both draws. It also took longer to train.
The first comparison took 181.82 s for PPO, 56.89 s for evolution and
49.94 s for hybrid. These are training timings excluding builds and
evaluation. Other tests overlapped part of the PPO run. The two draws
reuse the same 50 maps. This measures a single short training seed,
and does not establish an advantage at equal wall time or over the
existing generation 330 campaign.

- [x] Reuse the PPO input buffer during backpropagation and index active
  input columns while constructing the minibatch. A repeat of the same
  42 updates took 146.67 s, including 6.50 s for the first update, with
  median warm update 3.33 s. It matched the original final actor bytes,
  155,893 learned decisions, 1,896 optimizer steps and update 25 evaluation.
  The first 25 updates took 83.05 s against 91.19 s in the original
  standalone pilot. These timings vary with machine load.
  Updates 2–10 averaged 3,049 decisions and took a median 2.61 s.
  Updates 33–42 averaged 4,322 decisions and took a median 3.86 s.
  The learning phase alone rose from 405 to 472 microseconds per
  decision. More decisions accounted for much of the longer updates.

- [ ] Repeat on independent initializations. Compare at equal wall time
  as well as equal game counts and track boss clears on held-out maps.
  Keep a hand-scoring architecture change separate from the optimizer test.

### PPO update 135

Run `1855907281086845` stopped at update 134. Three attempts at the
next batch hit The Lantern Key on SPIRETRAIN14 (draws 4231277706,
4231277766 and 4231277846). The remaining attempt hit Sandpit Power
on SPIRETRAIN06 (4231277780). No incomplete batch was scored.

- [x] Verify the exact Act 2 Fight option, nested Monster room, Unknown
  node and return through native rewards. Keep unknown event fights
  unsupported. Use native scene-free paths for Sandpit Power and the
  Fabricator bots. The separate earlier Zapbot failure at update 98
  lacks the exact pre-update weights for a direct replay.
- [x] Check all four draws from a copy of update 134. All returned
  verified Act 2 deaths with identical cold and reused results and
  decision trajectories. The four games took 4.765 s cold and 1.270 s
  warm. The ten isolated updates 135–144 then completed 400 games with
  zero retries in 71.885 s. Update 135 took 9.883 s, median update
  7.046 s. Learner, optimizer, history and five assessment reports
  reloaded exactly at updates 135 and 144.
- [x] The separate 600-game Act 1 benchmark passed trace and checkpoint
  checks. Build and verification took 6.503 s, fresh evaluation 45.001 s,
  cold pooled evaluation 4.776 s and median warm evaluation 0.884 s
  (50.93×). Median warm training with breeding and saves took 1.139 s.
- [ ] Investigate the separate invalid inventory on SPIREVAL40 during
  the update 25 assessment. This did not stop training.

### PPO update 203

Run `1855907281086845` stopped at update 202. The four attempts at
update 203 failed before scoring. The [frozen replay](../README.md#ppo-training)
uses the saved actor on a read-only snapshot of that checkpoint.

- [x] Resolve each card draft independently on SPIRETRAIN13. Draw
  4231288585 took Setup Strike and Conflagration from groups 2 and 3.
  Draw 4231288705 took Spite and Setup Strike from groups 2 and 1.
  Both groups closed after the corresponding picks.
- [x] Suppress the scene-dependent death sound in the headless host
  while retaining the Crusher and Rocket death callbacks. Reproduce
  and replay the failures on SPIRETRAIN15 (4231288627) and
  SPIRETRAIN25 (4231288672). All four draws ended in verified deaths
  with identical results and decisions on cold and reused workers.
  The four draws took 4.815 s cold and 1.424 s warm.
- [x] Reproduce a later retry at update 212 on SPIRETRAIN13, draw
  4231290045. In Act 2 a Tough Egg appeared and died between decisions.
  Record its live spawn at the native roster change and require a matching
  final outcome. The same game ended at step 295 twice with matching
  decisions and results.
- [x] Continue a disposable copy through updates 203–212. All 400 games
  completed without retries. Training took 84.292 s total, 11.886 s for
  update 203 and 8.256 s per update at the median. The learner, optimizer,
  history and eight assessment reports reloaded exactly at 203 and 212.
  The dashboard checkpoint remained at update 202.
- [x] Two independent 600-game Act 1 checks matched fresh, cold and
  reused traces and reloaded their training histories. Build and
  verification took 6.955 and 6.091 s, fresh evaluation 45.988 and
  45.396 s, first pooled evaluation 5.357 and 4.986 s, and median warm
  evaluation 1.027 and 0.979 s. Median warm training including breeding
  and saves took 1.227 and 1.518 s. The separate two-room benchmark
  matched all 200 cases on each of three batches (16.51–16.77×).
- [ ] The Act 1 warm evaluation speedups of 44.79× and 46.37× missed
  the unchanged 50× target. These ratios do not measure PPO training.
- [x] The unconfirmed combat result recurred on SPIRETRAIN18 at
  update 271. See below for the verified cause of the later failure.
  The earlier draw at update 162 was not replayed.

### PPO update 271

Run `1855907281086845` saved update 270. The first attempt at update
271 stopped during Test Subject's revival. On the retry the parent
validator rejected the Queen's route. Neither partial batch was scored.

- [x] Replay SPIRETRAIN18 draw 4231299488 and SPIRETRAIN25 draw
  4231299532. The first policy continued through the boss's downed
  phase, including a Stomp play. The second cleared Vantom on row 16
  and Kaiser Crab on row 15, then entered Act 3 at Tanx and reached
  Queen on row 14. Both Act 3 boss fights ended in verified deaths,
  at steps 649 and 677 respectively. The two games took 5.293 s cold
  and 1.943 s reused with identical decisions and results.
- [x] Reconstruct updates 203–222 from a backup and compare every
  actor fingerprint to the saved history. All 20 matched. Replay
  SPIRETRAIN15 draw 4231291807 at update 223. The first Battleworn
  Dummy setting led to a Whirlwind kill, a Cure All potion and the
  next map choice. Cold and reused workers agreed through death at
  step 655. Offline tests cover all three settings and timeouts.
- [x] An isolated copy saved updates 271–275 with zero retries in
  200 training games. The assessment at 275 completed and reloaded
  with 49 valid games and one excluded Act 1 Wriggler roster mismatch.

### Hybrid training experiment

- [x] Add optional [hybrid learning](../README.md#three-act-training)
  to new v4 runs. Each network gets two practice games and one bounded
  output-layer update from the difference in outcomes. The population
  then plays a common set of other maps with frozen weights. Evolution
  uses these scores and passes learned weights to the next generation.
- [x] Compare both modes in [isolated campaigns](../tests/check_hybrid.py)
  with the same starting 25 networks, run ID 7 and 1,680 games apiece.
  Both crossed curriculum calibration, reloaded at generation 10 and
  at completion, and needed no retries. Hybrid updated 348 of 350 pairs.

| Mode | Generations | Practice | Scored | Qualification | First generation | Median subsequent | Total training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 14 | 700 | 700 | 280 | 8.084 s | 2.772 s | 50.452 s |
| Evolution alone | 24 | 0 | 1,200 | 480 | 6.977 s | 1.947 s | 57.382 s |

The frozen qualification leaders played the same 50 unseen Act 1 maps
on draw 71001. All 50 pairs were valid. Hybrid averaged **floor 5.54**
and 4.90 kills. Evolution alone averaged **floor 6.64** and 6.30 kills.
Neither reached the boss. One short run per mode cannot establish a
general advantage. Hybrid remains off by default.

The separate 600-trial Act 1 check matched traces and reloaded the
checkpoint. Build and verification took 5.974 s, fresh evaluation
45.921 s, cold pooled evaluation 5.077 s and median warm evaluation
0.924 s. The 49.70× speedup missed the 50× gate. Median warm training
including breeding and saves took 1.197 s.

- [ ] Repeat with independent populations and longer matched budgets.
  Track valid holdout pairs, boss reach and clears alongside floor and kills.

## Act 1 boss

Every dashboard launch now requires the [Tailscale owner identity](../README.md#phone-access).
The PC verified the private page and API through Serve at mixed V8 update
441 and confirmed training advanced after resume. Owner and origin checks
are covered offline. Verify actual phone rendering separately.
Champion history has sortable numeric columns and chronological mean and
maximum fitness charts. The Act 1 network picker replaces the live gradient
grid. Verified both sort directions, chart rendering and seed inspection
with 100 generations at 390 px and 1366 px in Chrome. Sorting never changes
selection for breeding, the charts or the chronological generation picker.

**Current objective:** defeat the Act 1 boss as Ironclad, Standard A0, from
the opening offer in one continuous single-player run. The same policy owns
every decision, including nested choices and routing. Stop at confirmed boss
defeat before boss rewards or Act 2. A standalone boss fight is not a clear.
The first fight is now a regression check: all five untrained networks
won both tested seeds, so that sample could not distinguish them by wins.

Rank by total Act 1 clears first, then [progress fitness](../README.md#act-1-training)
for completed floors, enemy kills, elite wins, boss entry and victory,
and partial damage in the losing fight. Keep raw kills as a separate count.
Never reward a particular choice. Missing evidence, unsupported
prompts, crashes and timeouts are invalid trials, not losses. Require complete
common trials before breeding. Keep evaluation seeds separate.

1. **[Two connected fights](divine-two-fights.md).** In a separately reviewed simulator build,
   verify map entry, first fight, the complete reward menu including skips,
   another legal map choice and a second fight. Verify HP, deck changes,
   gold, relics, potions and RNG persist. Replay a branch where a card was
   added and one where it was skipped. No resets between rooms. A fixed
   route is acceptable for this diagnostic, not for the objective.
   [Four uniform cases](divine-two-fights.md#measured-runs) and
   [six frozen neural cases](divine-two-fights.md#frozen-neural-decisions)
   matched fresh replays across two seeds. Confirmed targeting, take, skip,
   inventory continuity and second-room wins and loss. A separate first-room
   death retained two points. Route and gold still fixed. No model updates.
   [Frozen population comparison](divine-two-fights.md#population-comparison):
   three networks, two game seeds, four common phased draw seeds, 24 trials
   with exact replays. Only one of eight scenarios separated candidate
   scores. Broaden scenario coverage before considering selection.
   [Website benchmark](divine-two-fights.md#dashboard-speed): 25 frozen
   networks x 8 common trials. 194 first wins, 130 double wins, 720 enemy
   points. Three 200-trial batches matched every saved cell and opening,
   taking 6.978-7.951 s vs 141.814 s locally. No training in this benchmark.
   [Genetic pilot](divine-two-fights.md#genetic-training): five generations,
   25 networks, 1,000 training trials. Both fights won on 107/200 before
   vs 169/200 after on held-out draws; reloaded weights improved on two
   additional draw sets. The [simulator dashboard](../README.md#simulator-training)
   supports new random populations, archived checkpoints and configurable
   generation counts (100 total per run). View live and saved trial grids,
   first/second fight outcomes, HP, card rewards, permanent deck and relics.
   Grid colors show progress, not fitness. Green is reserved for a confirmed
   boss clear; current two-room results stop at amber. Check the mapping with
   `node --test tests/trial_progress.test.cjs`.
   A local 20-generation replay matched all summaries, opening hashes and
   final weights; the 4,000 training and 400 holdout cells are labeled as
   replays, not original trial logs. Still missing independent game
   seeds and a boss clear.
2. **One continuous act.** Original [Act 1 pilot](../README.md#act-1-pilot) from the
   map: 96 attempts using generation-five combat weights, draws 0-95,
   network slot draw modulo 25, alternating SPIRETEST1 and SPIRETEST2.
   All 96 died, furthest row 14 of 16. Slot 19, draw 94, SPIRETEST1:
   155 steps, six fights, nine enemy points. Matched a fresh restricted
   worker replay. A further 120 targeted attempts also died before the
   boss. These are diagnostic samples, not independent map tests or
   full-act training.

   [Campaign training](../README.md#act-1-training) now supports continuous
   trials to death or Act 3 victory. [Native evidence](#ppo-update-271)
   now reaches the Act 3 boss. Final victory has synthetic coverage only.
   Fresh runs use two shared maps per generation
   from a shuffled 20-map pool. Verify progress on separate holdout maps;
   training scores alone do not establish improved play.

   Historical Act 1 training started at Neow. Two
   generations of 25 random-start networks on two development maps (100
   attempts, draws 20001 and 20002) ended in 100 deaths. Both winners
   scored 11 points across two seeds, maximum row 8. Three different
   opening choices were observed. Verified champion and trial inventories
   in a browser after restart. Not evidence of learning or boss handling.
   [Adaptive training and performance](../README.md#act-1-performance):
   verified two-seed replay after process reuse. Matched 50-trial evaluation
   took 0.776 s warm vs 38.005 s fresh, not a 50x end-to-end speedup.
   Sequential card picks fixed a generation 19 stop on SPIRETEST1 (network
   18, draw 20019): choosing 0..3 of 10 cards previously needed 176 options.
   An isolated generation 18 checkpoint copy completed all 100 trials of
   generations 19 and 20, including a boss loss, then reloaded with the
   first 18 generations unchanged. This was a regression check, not training
   on the active dashboard.
   On another checkpoint, generation 14 stopped in `NDemonFormVfx.Create`
   (SPIRETEST1, draw 20014, network 03). Skipping just that scene node
   preserved the native +3 power: Strength went 2, 5, 8 on turns 2..4.
   An isolated copy then completed generations 14 and 15 (100 trials)
   and reloaded with all 13 earlier generations intact. Matched 50-trial
   evaluation: 37.582 s fresh, 4.639 s first pooled batch, median 0.682 s
   warm (55.11x); median warm training with breeding and saves 1.245 s.
   Generation 134 (SPIRETEST1, draw 20134, network 01) hit a missing
   combat scene in Hand of Greed. The Act and campaign hosts now suppress
   its VFX position lookup, leaving native damage and fatal gold in place.
   On an isolated generation 133 backup the trial ended in death at step
   175 with 10 kills. Generations 134 and 135 completed and reloaded
   (100 trials). Fatal gold was not independently measured. Matched check:
   42.104 s fresh, 4.386 s first pool, median 0.745 s warm evaluation
   (56.50x), 1.450 s warm training with breeding and saves.
   Generation 234 (SPIRETEST1, draw 20234, network 01) crashed in
   RollingBoulderPower.AfterPlayerTurnStart. Both simulator hosts select
   the power's native direct damage path instead of waiting for a scene
   animation. On a temporary generation 233 backup, that trial finished
   with 15 kills and death at step 200. Generations 234 and 235 completed
   and reloaded (100 trials). Per-turn Boulder damage was not independently
   measured.
   Generation 245 (SPIRETEST1, draw 20245, network 04) stalled at step
   211 entering map node 0:14. Toolbox requested a card before the first
   draw. Combat setup now uses the same suspend/resume mechanism as card
   play, exposing the prompt to the policy. On a generation 244 backup
   the trial ended at step 222 with death and 14 kills. Generations 245
   and 246 completed and reloaded (100 trials). A synthetic boss-entry
   test also checks that the prompt does not count as a second fight.
   Timings vary between runs.
   Compare the new scoring and breeding mix on held-out seeds before
   claiming improvement. Verify additional opening follow-ups. Expand coverage of branching paths, new cards,
   targets, potions, statuses, events, shops, rest sites, chests and elites.
   Keep the input and action layouts versioned. No scripted
   choices on missing decisions. Keep all simulator and live evidence separate.
3. **Boss result.** Check the Act 1 map choice and the entire boss combat
   through the first confirmed result. Verify room identity, multi-phase
   endings and deaths against independent traces. Training stops here.
   [Boss segment checks](../src/training/act_one.py) run offline and in
   the simulator. An earlier 17-generation isolated continuation (850
   trials, generations 21-37) observed one Vantom boss entry, generation
   36 slot 15, SPIRETEST2, death on step 176.
   After raising the Act 1 limit to 1,000, two isolated copies of the same
   generation 100 checkpoint completed and reloaded generations 101 and 102
   with the old history intact. Generation 102 slot 17 cleared Vantom on
   SPIRETEST2 (draw 20102, 224 steps, 15 kills, two elite wins, 8/80 HP)
   and died on row 11 of SPIRETEST1. Combined fitness 585.4. This is one
   repeated result on a training seed, not independent wins or live parity.
   **Three-act training check (2026-12-16).** Isolated Ironclad A0, run
   182703461106885, shuffled pairs, 400 fresh generations, 20,000 scored
   trials and 2,532,203 steps. Generation times totaled 1,332.4 seconds
   including pool starts, retries, breeding and saves, excluding host build
   and reload. Median 3.60 s, mean 3.33 s. Checkpoint reloaded successfully.
   Act 2 entries: 86. Deepest Act 2 row 9. No native Act 3 entries.
   Mean per-trial fitness rose from 63.9 to 135.7 (first and last 50).
   15 generations required 16 full retries. Remaining failures included
   nested event combat, Crystal Sphere UI, ambiguous hands/rosters and
   death/revival evidence. Retries change the action draw, so these scores
   are conditional on simulator support. Do not count failed attempts as losses.
   SpecialCardReward is now validated as a single take or skip; before the
   fix, all four attempts failed at generation 382 on SPIRETRAIN13.

   Frozen Act 1 holdouts on the same 50 SPIREVAL maps, draw 71001:

   | Generation | Valid | Mean row | Boss reached | Cleared |
   | --- | ---: | ---: | ---: | ---: |
   | 1 | 49 | 4.47 | 0 | 0 |
   | 100 | 50 | 8.16 | 4 | 0 |
   | 200 | 50 | 8.56 | 5 | 0 |
   | 300 | 50 | 10.96 | 12 | 1 |
   | 400 | 48 | 11.33 | 12 | 3 |

   One population, correlated champions. Three invalid trials excluded.
   Fixed Act 1 check: matched all 50 traces, 3,738 steps, 36.995 s fresh
   vs 0.860 s median warm (43.03x, below the 50x threshold), 1.487 s
   median with breeding and saves. This ratio is not a campaign speedup.

   **Continuation through generation 500.** Another 328.9 s for generations
   401-500. Reload confirmed 25,000 scored campaigns, 3,269,241 steps,
   126 Act 2 entries, none into Act 3. The deepest result remained Act 2
   row 9. On the same 50 held-out Act 1 seeds, draws 71001..71005 inclusive
   (overlaps the table above), generation 400 reached 50 bosses and won 4
   of 239 valid trials (mean row 10.62). Generation 500 reached 43 bosses
   and won 2 of 244 valid trials (mean row 10.07). No evidence here that
   another 100 generations improved generalization. Compare several fresh
   populations before changing breeding or attributing differences to a
   specific training change. An exhausted action budget at generation 496
   was retried, not scored. Browser checks on this test database opened
   both routes for generation 494 at 390 and 1366 px.

   **Generation 515 regression.** Network 02 on SPIRETRAIN02 reached
   Kaiser Crab on Act 2 row 15 after Vantom on Act 1 row 16. The pilot
   verified the mapped boss but the parent assumed all bosses were on 16.
   A disposable copy of generation 514 now saved 515 and 516 and reloaded.
   Repeated population: SPIRETRAIN12 and SPIRETRAIN02, draw 20515,
   50 trials / 8,141 steps. All result hashes matched
   `92a281a0b875e64c184319c38e8dddc077e887e8e094718c5365b687cbbce636`.
   Five warm batches: median 1.877 s before (diagnostic collected the
   rejected result without scoring), 1.770 s after frame and menu reuse.
   With those optimizations, 24 batches including startup took 58.835 s
   with individual restarts, 50.342 s grouped, 51.137 s grouped on repeat.
   Evaluation only, not breeding or saving. No claim about unseen routes.
4. **[Frozen campaign](../README.md#frozen-champion-test).** On the saved
   generation 100 run, slot 09 lost on row 13 and at Vantom on the recorded
   draw. Generation 76 slot 19 lost at both bosses. On draws 0..11 across
   the same two training seeds, generation 100 entered 4/24 first bosses
   and generation 76 entered 2/24. Neither cleared. These are correlated
   trials, not a generalization estimate.
   The separate generation 102 copy above repeated its SPIRETEST2 clear,
   chose Pael's Eye in Act 2 and died on row 3 there (296 steps total).
   The repeated evaluation matched exactly. Later [PPO replays](#ppo-update-271)
   verified Act 3 entry. Keep unsupported decisions separate from losses.
5. **Evaluate.** Report starts, valid clears, enemy defeats, deaths, invalid trials with
   reasons, boss encounters and time per run. Compare untrained and evolved
   policies on held-out seeds. If all policies tie, investigate scenario
   coverage first.

   **Dense Vegetation regression.** In a separate run, generation 348
   exhausted all four draws on this event. After adding campaign support,
   restricted workers completed both draws 20348 and 23348 on SPIRETRAIN02
   and SPIRETRAIN15. Draw 20348 took 5.33 s cold. A warm training pass
   on a disposable copy matched all 50 cases and traces in 2.31 s including
   breeding and save, with zero retries. Generation 348 reloaded successfully.
   Other nested events remain unsupported.

   **Generation 358 regression.** Three failed draws had no Doll Room
   options in Act 2. The fourth had an Ovicopter and five Tough Eggs.
   All four SPIRETRAIN21 trials reached verified deaths after the fixes.
   On a disposable copy, the 50 cases from draw 20358 matched between cold
   evaluation (5.76 s) and warm training (2.67 s including breeding and save).
   Generation 358 reloaded with zero retries. Draw 23358 also completed
   as a full warm batch in 2.38 s.

   **Amalgamator regression.** Reconstructed the active population in memory
   from saved outcomes. All 357 champion weights and all 25 active networks
   matched byte for byte. Of 27 previously rejected cases replayed in fresh
   restricted workers, 25 completed and two Act 2 errors reproduced.
   Generation 283, network 13, SPIRETRAIN07, draw 20283 failed at step 262
   resuming CombineStrikes. With the screen-shake fix, the first pick left
   the deck unchanged. The second removed two base Strikes and added one
   Ultimate Strike. Two fresh replays matched through death at step 291.
   CombineDefends has not been verified separately. The other failure,
   Crystal Sphere at generation 144, network 08, SPIRETRAIN13, draw 20144,
   needs a native minigame decision interface. Never auto-resolve it.
   The separate fixed Act 1 check matched all traces and reloaded the
   disposable checkpoint. Fresh processes took 45.170 s, the first pooled
   batch 5.105 s and median warm evaluation 0.980 s (46.11x, below 50x).
   Median warm training including breeding and saves took 2.054 s.

   **[Before continuing training](../README.md#before-continuing-training).**
   From the generation 357 checkpoint, the frozen population for generation
   358 completed all 2,000 cases on each of two checks. Each covered 20
   training maps, 25 networks and draws 20358, 21358, 22358 and 23358,
   totaling 293,549 steps. The actual next pair (SPIRETRAIN02 and
   SPIRETRAIN21, draw 20358) matched all 50 results and traces before and
   after the Amalgamator fix. The final replay took 6.512 s cold and
   2.269 s warm for 9,449 steps. The broader check measures simulator
   reliability on these cases only. It neither advances the population
   nor tests unseen maps.

6. **Frozen holdout baseline at generation 399.** Ten distinct champions,
   50 maps each, draw 71001. After sharing the campaign transform preview
   guard with Act 1, 18 wins in 480 completed attempts. 20 invalid trials
   (including nested event combat, concurrent prompts and multiple player-side
   creatures). Generation 371 won 5/50; generation 329 won 2/47 valid trials.
   These share seeds and ancestry. Do not interpret the best observed rate
   as an unbiased estimate. Recheck after further training. Generations
   400..405 completed and reloaded on a temporary copy only.

This is a development target, not permission to run the game, take rewards,
enable native training or exceed the simulator budget in [AGENTS.md](../AGENTS.md).

## Experiments after the 500-generation baseline

### Matched frozen assessments

The offline [comparison](../README.md#unseen-maps) checked 130 saved panels
across seven runs and three Act 1 host versions. On the same host at generation
500, 49 of 50 maps were valid for all three runs at draw 71001.

| Run | Generation 500 slot | Boss entries | Clears |
| --- | ---: | ---: | ---: |
| 271521073690616 | 13 | 7 | 0 |
| 1177517786996430 | 12 | 11 | 0 |
| 1005279504291770 | 10 | 17 | 3 |

One fixed draw on reused holdouts cannot isolate a training change. The
current run's qualification leader (generation 472, slot 19) is a different
model. The archived results cover Act 1 only.

### Reward curriculum and shared menu scoring

- [x] Audit the recorded Lead Paperweight event. The relic arrived before
  the optional Fasten and Equilibrium offer. Generation 472, model 19
  dispatched Skip. Frozen replay assigned it 96.68%. All ten related
  retained champions favored Skip on that offer (94.8–96.7%).
- [x] V4 shares scores across menu slots and separates the operation of
  supported card pickers. Offline checks cover all six orders of three
  cards, repeats, optional and mandatory prompts, selected cards and
  command bindings. Observer 0.6.0 and the simulator encode the same
  upgrade operation in the compiled fixture. Unverified purposes stay unknown.
  On the recorded two-card menu with gain supplied explicitly, swapping
  the card identities changed probabilities by at most 5.6 × 10⁻¹⁷ across
  25 independently initialized and mutated test models.
- [x] Exercise the [new campaign setting](../README.md#three-act-training)
  with a disposable 25-model population. The 12-generation run used
  600 scored campaign trials and 240 qualification trials with no retries.
  The first ten generations gave 40–95 fights following optional rewards
  per training map. Generations 11 and 12 used the new schedule.
  The population accumulated 1,622 such fights in 52,321 steps. Reload
  matched all offspring, history and calibration. No Act 2 entries.
  Build and verification took 6.020 s, first generation 6.651 s, all
  generations 28.522 s and median generation 1.993 s.
- [x] The separate fixed Act 1 check matched traces and reloaded its
  checkpoint. Fresh evaluations took 38.627 s, cold pooled 4.693 s and
  median warm 0.890 s. The 43.42× ratio missed the 50× gate. Median warm
  training with breeding and saves took 1.109 s.
- [ ] Compare independent full runs and frozen holdouts before concluding
  that reward decisions or clear rates improved. Verify the operation
  labels during a future supervised playtest.

### Curriculum pilot

Run 7 used the original 25-network breeder and fixed identity features.
After ten shared generations, one branch shuffled pairs and the other
ordered the same 20 training maps from highest to lowest mean calibration
fitness. Both used the same offspring, number of trials and draw at each
generation. Each branch trained ten more generations. At generation 21
each population played all 20 training maps with draw 20021. Freeze the
winner under the original clears-first rule before comparing on draw 71001.

| Order | Slot | Training fitness per map | Holdout mean floor | Holdout mean kills |
| --- | ---: | ---: | ---: | ---: |
| Shuffled | 10 | 90.69 | 6.22 | 5.92 |
| Easy first | 20 | 85.695 | 6.92 | 6.50 |

All 50 holdout maps were valid in both arms. Neither champion reached a
holdout boss or cleared a training act on the final panel. Total time was
88.07 s for 2,500 campaign trials and 100 Act 1 holdouts including setup.
The calibration population changed between pairs. Ordering also changes
which maps share a draw. One short experiment does not establish a benefit
for the current species and embedding configuration. Leave defaults unchanged.

### Dynamic species and simulator regressions

- [x] Reproduce generation 498 on SPIRETRAIN06, network 0, draw 20498.
  The simulator offered Heart of Iron after all three potion slots filled.
  The trial spent 1,467 of 1,650 steps on custom rewards, then failed
  single-act budget validation. With unavailable pickups masked, the same
  trial took 120 steps including four reward decisions. All 100 campaign
  trials matched on worker reuse. A disposable generation 498 checkpoint
  reloaded all 50 children and retained ten distinct champions.

The last two 25-model fixed-pair runs with embeddings (`3244083835622030`
and `2132110296526118`) scored 25,000 trials each. They reached the
Act 1 boss 3,327 and 4,013 times and cleared it 184 and 166 times
respectively. Neither cleared Act 2. Of the 977 matching valid evaluation
attempts across the 20 assessment intervals they cleared 10 and 3.
These are repeated measurements on 50 maps and one draw.

- [x] Reconstruct the latest run's parents offline, matching all 500
  champions and the final 25 children. All 16 rejected Crystal Sphere
  trials on SPIRETRAIN13 finished under the corrected restricted host.
  Reversing the order reproduced all traces (5,512 steps each pass).
  All 16 rejected Dense Vegetation evaluations also finished on replay.
  Historical assessments and training scores remain unchanged.
- [x] Exercise 25, 50 and 100 networks through a disposable dashboard.
  With 50 models on fixed pairs, 25 generations completed 2,500 trials
  and a 50-map assessment with no invalid results. The species count
  varied from six to eight. Checkpoint reload matched all children.
- [ ] Compare species and original breeding at equal trial budgets across
  multiple initial populations. These checks establish functionality only.

### Top-ten breakthroughs within a run

Give a model that beats the run's previous best a better chance of
producing several close descendants in the very next generation. Smaller
breakthroughs that enter the top ten earn a smaller bonus.

- [x] Keep a run-local leaderboard of ten distinct generation champions. Record the
  generation, species, map count, raw score and comparable score. Persist it
  with the checkpoint so resume cannot award the same bonus twice.
- [x] New species runs rank by mean fitness then act clears. Live Play and
  breeding compare each winner on the same 20 training maps at draw 84001.
  Incumbents win exact qualification ties. Assessment maps remain separate.
  Older runs retain the original clear-rate-first ranking.
- [x] Start after ten distinct models have qualified. Only a new entry that
  strictly beats the cutoff earns a bonus. Give incumbents bonus priority on ties and
  ignore unchanged champion copies. A record must beat the previous number
  one. Keep the normal top-half parent eligibility rule within each species.
- [x] For one breeding cycle, give a new record holder 4× the usual parent
  draw weight, ranks 2–3 2×, and ranks 4–10 1.5×. Apply this to small
  mutations within the species' existing offspring allocation. For example,
  among five otherwise equally likely parents, a record holder's chance
  per draw rises from 20% to 50%. Preserve champion copies, species protection
  and the population size. A species with only one eligible parent gains
  nothing from reweighting.
- [x] New runs use the 2/3/5/10 schedule by default. Reserve archive
  descendants for three generations with decay, keep exploration slots and
  display fitness distributions and boss diagnostics. Offline coverage
  verifies allocation and replay. Native beta compatibility remains unverified.
- [ ] Compare with ordinary breeding at equal simulator trial budgets, including
  confirmation games. Track actual offspring counts, species diversity,
  held-out clears and time per generation. Check whether record holders'
  descendants keep their advantage on new maps.

### Proposed experiment — batched inference for evolution

The current campaign uses CPU workers and NumPy on a Ryzen 7 9800X3D.
The local RTX 5070 Ti has 16 GB of VRAM. The [V8 CUDA measurements](#v8-cuda-and-native-profiling)
cover PPO learning only. GPU inference for evolution is unmeasured.

- Profile a representative campaign first. Separate simulation, observation
  encoding, neural inference, breeding, species classification and saves.
  The fixed Act 1 benchmark's 1.020 s warm evaluation includes simulation.
  Its 1.234 s full generation is not a GPU performance estimate.
- If inference takes a substantial share, keep game simulation on the CPU
  and prototype batching independent workers' decisions on the GPU with
  PyTorch or CuPy. Measure transfer and queue delays. With 48 hidden units,
  waiting for a batch could cost more than the computation saves. Test
  GPU mutation and crossover separately if profiling warrants it.
- Compare CPU and hybrid runs in disposable databases with identical
  checkpoints, maps and action draws at 50 and 100 models. Check legal
  masks, decisions, replay traces and checkpoint reload. Report cold startup,
  warm trials per second and full generation times including saves. Keep
  a CPU fallback and adopt GPU work only for repeatable end-to-end gains.

### Earlier experiments

Both completed runs are backed up locally. Each used 25,000 scored trials.

| Completed run | Act 1 boss encounters | Act 1 clears | Act 2 clears |
| --- | ---: | ---: | ---: |
| 500 generations, fixed pairs, original features | 3,984 | 283 | 0 |
| 260 generations, adaptive maps, embeddings | 2,838 | 49 | 0 |

On 244 matched valid Act 1 evaluations across 50 unseen maps and five
action draws, the final champions cleared six and one respectively.
The adaptive run retried four batches due to Crystal Sphere on SPIRETRAIN13.
Each retry discarded a batch that had reached Act 2. The results are
from one population per configuration and two settings changed together.

The subsequent fixed-pair comparisons with embeddings are summarized above.

1. **Independent learning measurements.** [Frozen Act 1 assessments](../README.md#unseen-maps)
   now run every 25 generations. The completed two-world baseline supplied
   20 champions on 50 fixed evaluation-only maps at draw 71001. Of 1,000
   attempts, 975 completed with 14 clears. The Act 1 host rejected 25
   attempts including nested combat and concurrent prompts. Generation 25
   averaged row 5.69 over 48 valid attempts with no boss encounters.
   Generation 500 averaged 9.84 over 50 with nine boss encounters and one
   clear. Shared maps and ancestry limit comparisons. Evaluation never
   selects parents. Later acts still need independent evaluation.
2. **Adaptive world seed counts.** The [schedule below](#adaptive-world-seed-counts)
   is available on new runs. Compare against fixed pairs at equal simulation budgets.
3. **Learned card and relic embeddings.** V3 evolves shared identities
   across hand, deck, inventory and choices from outcomes alone. Visible
   costs and upgrades stay separate. The dashboard records optional and
   forced elites, victories, relic choices, purchases, holdings by floor
   and act outcomes by relic. No new strategy or reward was added.

## Adaptive world seed counts

The hypothesis is that more frequent breeding helps early exploration and
more worlds make later selection less sensitive to a single lucky run.

| Generations | Shared world seeds per network | Trials per generation (25 networks) |
| --- | ---: | ---: |
| 1–100 | 2 | 50 |
| 101–300 | 5 | 125 |
| 301–600 | 10 | 250 |
| 601–1,000 | 20 | 500 |

Each network plays the same distinct worlds with a shared action draw.
All 20 training worlds appear before the next shuffle. The trainer
requires complete batches and keeps invalid attempts separate. Mutation
records and cross-generation champion comparisons use per-trial clears
and fitness. The reward and breeding mix are unchanged.

The isolated simulator checked a disposable v3 generation and reloaded all
25 offspring and both champion traces. Frozen offspring completed 125,
250 and 500 trials with no retries. Repeating all 500 matched every result,
including traces and metrics. One fresh champion also completed 50 Act 1
assessment maps. The fixed-pair embedding setup also passed a disposable
50-trial check, including all 25 reloaded offspring and both frozen
champion replays. These checks establish compatibility.

The full schedule costs 305,000 scored trials before retries, versus
50,000 at two seeds. Compare frozen champions across independent runs at
equal trial budgets, recording elapsed time and retries. For example,
25,000 trials buys 260 generations on this schedule or 500 at two seeds.
Use the same held-out Act 1 maps and draws for both groups. Report clear
rate, boss reach and mean depth. Keep evaluation results out of breeding.

## First battle experiment

**Regression scope:** one network chooses the act opener, resolves any follow-up
choices, and handles the first normal battle. Use the same route per scenario
for every policy. Stop this diagnostic at verified victory or defeat, before rewards.

- [x] The [opening reader](../src/vision/opener.py) matches three headings
  top to bottom. The local event and three resizes read Lead Paperweight,
  Precise Scissors and Silver Crucible. Four other frames and their resizes
  returned no offers. One layout only. The recorded choice is not a default.
- [x] [FirstBattle](../src/training/first_battle.py) shares one network across
  prompts. Inputs include act number, prompt type, offered identities in
  order, selected identity and the combat/card vector. Use a new episode
  per scenario. The caller must supply legal flags per option or card, plus
  End Turn last in combat. Only one enemy and known card titles are supported.
  The caller owns transitions; it must apply the choice and surface subsequent
  prompts, never silently substitute the recorded path.
- [x] [Evolution](../src/training/evolution.py) counts wins over common trials,
  breaks ties randomly and preserves five elites out of 100. Uniformly sample
  parents from the top 20. Independently mutate 5% of weights and biases
  with Gaussian noise (standard deviation 0.1). No gradient or crossover.
- [x] [Offline check](../src/training/evolution_smoke.py): one random target
  combination, 20 shared trials per generation, 30 generations. Evaluation
  compares the populations on the same 60 separate draws covering all six
  offer orders. Joint matches rose from 11.9% to 32.6%; opening matches
  from 31.7% to 38.1%. One synthetic experiment, not game skill.
- [x] [Checkpoint and resume](../README.md#save-and-resume) the synthetic
  population at generation boundaries. An interrupted two-generation test
  resumed from generation one with identical parameters and random states.
  This does not restore a game or persist any live training result.
- [ ] Verify the actual branches. Capture the card-add and card-removal
  prompts and the resulting deck changes. The six-title vocabulary cannot
  identify arbitrary Colorless cards. Verify the no-prompt branch too.
  Collect complete opening-to-result traces before training on game data.
- [ ] At every subsequent act start, route special choices and nested prompts
  through the same policy. Collect examples first. Extend visible state to
  include current resources, deck and relics. No later-act behavior is verified.

**Limit of the objective:** a benefit or penalty that only appears after
the first fight cannot be valued by first-fight wins. In particular, do not
infer the long-term value of Silver Crucible from this experiment.

## Milestones

| Demonstration | Evidence needed to check it off |
| --- | --- |
| [ ] Clean capture | Compare the four edges and image dimensions with the client before and after moving and resizing the game. |
| [ ] Read a turn | On an unseen saved hand, mark every card and living enemy, read energy, HP, block and intent, and flag unreadable fields. |
| [ ] Preview a learned move | On a verified turn show the legal choices, model probabilities, sampled action and target with input disabled. |
| [ ] Play one card | From a human-armed turn, play one targeted card, confirm its effect and stop. Repeat with a card that needs no target. |
| [ ] Defeat the first enemy | Play through multiple decisions, including End Turn. Observe the enemy leave play and avoid clicking its old position. |
| [ ] Finish a fight | Win a normal fight from the first player turn to the reward screen without assistance. Save the decision trace. |
| [x] Link two simulated fights | Verified on two fixed normal-room routes, not live play or general path selection. |
| [x] Defeat the Act 1 boss in the simulator | Vantom, SPIRETEST2, generation 102. Later holdout clears recorded separately. No live play. |
| [x] Reach the Act 2 boss | Kaiser Crab, SPIRETRAIN02, generation 515, network 02. Death on row 15. |
| [x] Confirm Act 3 entry and boss fights natively | [Update 271](#ppo-update-271) reached Test Subject and Queen on row 14. |
| [ ] Verify an Act 3 victory natively | Final victory has synthetic coverage only. |
| [ ] Finish a run | From the first in-run decision, reach victory or defeat without manual decisions. Record the result separately from completion. |
| [ ] Beat the game | Record a verified victory with no manual decisions, the game build, settings, policy version and trace. Then measure repeatability. |

## Capture findings

Two separate issues were observed on Windows. The original code captured
336x239 for a 320x200 test window because a [window rectangle](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getwindowrect)
can include resize borders and decorations. In the running game both the outer
and client rectangles were (0, 0, 2562, 1440) on a 2560x1440 display at 96 DPI.
The second monitor began at (2560, 209). The old local screenshot's last two
columns were nearly black. No matching defect was confirmed on the left.

- [x] Resolve a single visible, exact `Slay the Spire 2` title and retain its
  window handle. Reject ambiguous, minimized, missing and zero-sized windows.
  Keep explicit monitor capture available. Never substitute it on lookup failure.
- [x] In a [Windows-specific helper](../src/capture/window.py), use
  [GetClientRect](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getclientrect)
  for the drawable size and
  [ClientToScreen](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-clienttoscreen)
  for its screen origin. Measure within the MSS DPI context.
- [x] Clip only when the client covers an entire display with at most four
  pixels of overflow per edge. Reject ambiguous split windows. Verified live
  capture at 2560x1440 and exact test-pattern pixels after a move and resize.
- [ ] Check the actual game in windowed mode after moving and resizing,
  at 125% scaling and on a secondary display. Only the test window was moved.
  Check for desktop overlays, including a thin yellow outline visible during
  development. Avoid trimming the image in response to transient overlays.
- [ ] If desktop pixels remain, check scaling and overlapping windows. If bars
  remain *inside* the client, compare aspect ratios and locate the rendered
  viewport using stable UI landmarks. Only apply an inner crop after confirming
  it across multiple scenes. Keep its offset for later clicks.

**Pass condition.** The saved image excludes desktop and window decorations,
keeps every visible game control, and has the expected on-display dimensions. A
debug crosshair on a known control maps back to the same screen pixel after a
move. A failed capture produces an explicit error and no new observation.

## How the pieces fit

Use small modules with one job. Keep stateful resources such as a capture
session or input device in classes. Use plain functions for image transforms,
parsers and encoding, and dataclasses for the values passed between modules.
Add each module when its first capability needs it.

| Responsibility | Input and output |
| --- | --- |
| `capture` | A live window or saved example yields a `Frame` with pixels and geometry. |
| `vision` | A frame yields an `Observation` with screen type, visible facts, confidence and labeled hit areas. |
| `knowledge` | A recognized title yields immutable printed rules for a reference build, or unknown. |
| `game` | Validate the state and supply the complete legal action set, or pause. |
| `training` | Encode visible facts, learn a neural policy from outcomes and sample from its distribution over legal actions. |
| `control` | A decision and fresh hit areas produce a preview or a guarded input sequence. |
| `runner` | Coordinates capture, observation, decision, execution, verification, logging and stopping. |
| `main.py` | Selects mode, loads settings and starts the runner. Keep the existing screenshot command working. |

### Shared data and invariants

- **Frame** carries a unique ID, monotonic timestamp, window handle, client
  origin, dimensions and BGR pixels. Derive previews from the same grab.
  Calling today's `get_image()` and `get_frame()` separately samples two moments.
- **Observation** stores values alongside evidence such as a box, source frame
  and confidence. Distinguish zero, absent and unreadable. Keep pixel locations
  here so the policy can operate on facts alone.
- **GameState** separates run facts (HP, gold, deck, relics, potions, route)
  from fight facts (turn, energy, block, piles, hand, enemies, effects) and
  pending choices. Reset fight data on exit. Clear run history on a new run.
  Track only revealed information and record uncertainty after missed transitions.
- **Action** describes intent, such as `PlayCard(card_id, target_id)`,
  `EndTurn`, `TakeReward(option_id)`, `SkipReward` or `ChooseNode(node_id)`.
  Give duplicate cards separate identities. Invalidate references when the hand,
  targets or choices change. Recompute legal actions after each observation.
- **Decision** links a sampled action to its source observation, legal mask,
  policy version and probabilities. Waiting for animation, pausing for help and ending
  the turn are distinct outcomes. Missing information must never imply End Turn.

Use client-relative pixels for detections. When resizing a crop for recognition,
undo its scale and add its offset before returning a box. Add the current client
origin only at the input boundary. For example, a client at `(-1600, 80)` and a
target at `(400, 300)` yield a desktop point of `(-1200, 380)`. Test this mapping
without moving the mouse.

## Capability checklists

### Observation and replay

- [x] Collect a menu, an event, a map and two frames of the same opening hand.
  Run the checks in [the handoff](../AGENTS.md) against the local PNGs.
- [x] Compare color and position evidence for the player and enemy health
  bars and draw labeled boxes on separate previews. This is a diagnostic only.
- [ ] Record examples from manual play. Start with one enemy, multiple enemies,
  a duplicate hand, no energy, an enemy turn, a reward, a map and an overlay.
  Include moving, hovered, partially covered and unreadable examples.
- [ ] Pair each image with expected screen type, values, boxes, allowed actions
  and reasons to abstain. Record game build, character, resolution and UI scale.
  Separate development and evaluation examples by run to avoid near duplicates.
- [ ] Add a replay source and a debug view that draws boxes, values, confidence
  and proposed targets on a copy of the frame. Replay must work with the game
  closed and no input device initialized.
- [ ] Classify the screen before running specialized readers. Give prompts and
  overlays priority over the screen behind them. Include enemy turn, animation,
  loading, unknown, victory and defeat as distinct non-actionable states.
- [ ] Locate stable UI anchors, then read small regions relative to them. Start
  with template matching for icons and digit matching or OCR for numbers.
  Evaluate against labeled examples before adding a learned detector.
- [ ] Require agreement on decision-critical fields across two successive
  observations. Compare relevant UI regions so animated backgrounds do not
  block progress. Pause when uncertainty persists.

### Combat perception

- [x] Detect a pair of track edges flanking the HP text, with bright fill as
  a fallback. Read current/max HP and energy with local digit templates.
  Synthetic examples cover depleted and empty tracks, zero energy, excess
  energy and multiple enemies. Do not infer a kill from a missing bar.
- [x] Find visible red cost badges in hand order and read single light digits
  at several angles. Preserve duplicates, zero and unreadable values. A missed
  badge is possible, so do not infer the hand or playability from costs.
- [x] On the two saved views of **one turn**, the replay check locates both
  bars, reads player 80/80, enemy 39/39, energy 3/3, attack 8 plus a debuff
  marker and costs 2, 1, 1, 1, 1. No slot labels appear on these frames.
  It abstains on menu, event and map. All five checks also pass on 720p,
  900p and 1080p resizes. These are development samples, not held-out results.
- [x] Associate attack and debuff markers with an enemy bar and annotate
  their locations. Keep unreadable damage distinct from zero. Only this
  combination and amount have been checked on a real turn. Two enemies,
  conflicting markers and covered damage have synthetic tests only.
- [x] Read slots 1 to 5 independently of the cost values in a user-supplied
  hand crop, padded to 2560x1440, and three resizes. Reject duplicate or
  out-of-order slots. A slot identifies a position in this frame only.
- [x] Reject two synthetic ambiguous attack numbers: a dim separator in
  `3x2` and a dim suffix in `8x2` now yield unknown damage instead of 32
  or 8. The opening attack still reads 8 on replay. This is not a multiplier reader.
- [ ] Collect a full frame with card numbers and keyboard focus. Verify
  longer hands, different fan angles, slot 10 and changes after a draw.
  Add real intent examples for other attacks, multi-hit notation, block,
  buffs, debuffs without damage and mixed actions. Require independent
  evidence for a multiplier or specific status. Never sum partial readings.
- [ ] Repeat on a different run and native resolution. Include actual damaged
  and blocked enemies, modified costs, hover, multiple enemies and overlays.
  Score missing/extra markers separately from wrong and unreadable values.
- [ ] Count living enemies and locate each target using health bars and other
  stable markers. Associate HP, block, intent, attack count and status stacks
  with the correct enemy. Validate the actual target point through hover feedback.
- [ ] Read player current/max HP, block, energy, buffs, debuffs, relics, potions
  and visible draw, discard and exhaust counts. Flag unsupported effects that
  could change legality or expected damage.
- [ ] Find cards in hand order, including overlapping and duplicate cards. Read
  identity, upgrade, displayed cost, playability and targeting mode. Capture
  before hovering, then reconcile any shifted positions after hover.
- [x] Start a [catalog of Ironclad starter cards](#starter-card-catalog)
  with targeting and ordered effects. Match the opening hand in replay.
- [ ] Add real examples of upgraded cards, changed costs, zero-cost cards,
  draw, area attacks, variable costs and selection prompts.
- [ ] Recognize whose turn it is, whether End Turn is enabled, pending targets,
  mandatory selections and combat completion. Re-read after a death or new draw.

### Starter card catalog

The [catalog](../src/knowledge/cards.py) targets v0.111.1. The standard
[starting deck](https://thereplaylab.com/slay-the-spire-2/tools/deck-builder)
has five Strikes, four Defends and one Bash. This is a reference multiset,
not an observed draw order. Printed rules were checked against these entries:

| Card | Energy | Target | Base effects in order | Upgraded effects in order |
| --- | --- | --- | --- | --- |
| [Strike](https://thereplaylab.com/slay-the-spire-2/cards/strike-ironclad) | 1 | One enemy | 6 damage | 9 damage |
| [Defend](https://thereplaylab.com/slay-the-spire-2/cards/defend-ironclad) | 1 | Self | 5 block | 8 block |
| [Bash](https://thereplaylab.com/slay-the-spire-2/cards/bash) | 2 | One enemy | 8 damage, then 2 Vulnerable | 10 damage, then 3 Vulnerable |

The [title reader](../src/vision/titles.py) compares text near each cost badge
with rotated font templates. It requires matching title color and suffix for
[upgrades](https://slaythespire.wiki.gg/wiki/Slay_the_Spire_2%3AUpgrade).
It has read the five base titles in order on the two opening frames and
the numbered crop, each at native scale and three resizes. All are from
one hand. Upgraded titles, price changes, occlusions and lookalike rejections
have synthetic coverage only. The template scores are not calibrated probabilities.

Keep the observed price separate from printed rules. The catalog is reference
data, not a strategy table. A missing definition, missing badge or unknown
turn must block a live proposal. Neither replay nor the catalog simulates
an outcome.

### Decision making

**Learn strategy from scratch.** No hand-written tactics, card scores,
preferred sequences, strategic tie-breakers, human move labels or fallback
player. Do not hide advice in features, masks or rewards.

- [x] The [encoder](../src/training/observations.py) reads one decoded JSON
  record. Its 136 values cover HP, energy, up to five enemy rows with visible
  markers and damage, and ten card rows with displayed cost and title identity.
  Unknowns, observed zeroes and padding differ. These are storage limits;
  reject overflow. A successful encoding does not certify a playable turn.
- [x] Train a randomly initialized [neural policy](../src/training/policy.py)
  with one hidden layer. A boolean mask excludes illegal choices. A REINFORCE
  update uses only the sampled choice and its return in the one-step test.
  No game action IDs, trained game weights or live decisions yet.
- [x] In the [synthetic check](../src/training/smoke.py), two inputs differ
  only by a title ID. The environment randomly assigns opposite outcomes
  to two abstract actions. With raw HUD numbers the policy nearly ignored
  the title. After scaling HP by 1/100 and other numeric readings by 1/10,
  probabilities of +1 were 97.8% and 99.5% after 1,000 episodes. Reversing
  the assignment and restarting from identical weights gave 99.3% and 98.3%.
  These are probabilities on the two training inputs, not held-out results.
- [ ] Define action IDs for distinct card/target pairs and End Turn. Derive
  legality only from verified rules and state. Keep End Turn available
  whenever legal, even with energy remaining. If a legal option cannot be
  represented or the full set cannot be verified, pause outside the network.
- [x] [Test Act 1 selection offline](../tests/test_act_fitness.py), including
  partial progress before any clears, repeated events and combat ID reuse.
- [ ] Verify a complete enemy death feed, including summons, revivals,
  escapes and phase changes. Do not infer defeats from missing creatures.
- [ ] Evolve on complete, verified episodes. Unsupported transitions, timeouts and
  interrupted traces are incomplete, not losses. Report them and block
  selection until every policy has completed the same set of trials.
- [ ] Evaluate on unseen seeds without updating weights. Compare win rates
  to uniform sampling over the same legal actions. Track intervention and
  coverage separately. Never reward individual actions, blocking or speed.

### Input and recovery

- [x] Check the [local Keyboard-Only bindings](../README.md#keyboard-only-mode)
  in settings. The number keys address slots. Navigation, Select, Confirm,
  Cancel and End Turn have distinct roles. No keys have been sent.
- [ ] Prefer the keyboard for a first controlled trial, once authorized.
  Observe which focus indicator changes on selection, whether a targeted
  card enters aiming, and how to cancel. Compare hand, energy and target
  before and after. Test an untargeted card separately, since selection
  may commit a play. Do not assume target order from the sorted HP bars.
  Invalidate the mapping after every change. Never try alternate keys on
  timeout or use End Turn as an implicit confirmation.
- [ ] Keep screenshot mode as the default. Add offline replay, live preview,
  armed single-step and continuous play as separate modes. Only explicitly
  armed live modes can send input. Provide a stop hotkey and release held inputs
  on stop, focus loss or failure.
- [ ] Immediately before input, confirm the same foreground window, geometry,
  prompt, hand and target. Reject stale frames, points outside the client,
  obstructed targets and unexpected overlays. Re-observe after any mismatch.
- [ ] Verify the game's gestures manually. Support playing a card with or
  without a target, cancelling a selection, confirming a choice and ending a
  turn. For multi-step gestures, verify the intermediate selection before aiming.
- [ ] Allow one action in flight. Wait for action-specific evidence such as a
  changed hand and HP, a block gain, a selection prompt or a turn transition.
  Energy alone cannot confirm a free card. A new screen can confirm the last hit.
- [ ] On timeout, capture fresh evidence and pause without repeating the click.
  Require explicit re-arming after intervention. Bound time per decision and
  actions per turn. Log the reason whenever a limit is hit.

### Rewards, map and run strategy

- [x] [Validate Divine v2 menus](../src/training/room_choices.py) on synthetic
  offers and two native routes. Full starting-map legality is not verified.
- [x] [Link two simulated fights](divine-two-fights.md#measured-runs) on a
  diagnostic route, checking HP, deck, gold, relics, potion slots and RNG.
- [x] [Use one frozen policy](../src/training/linked_policy.py) for both
  combats and first card reward on those routes. No breeding or boss credit.
- [ ] Read reward types, available choices and skip controls. Resolve one at a
  time, confirming inventory or screen changes. Handle full potion slots,
  replacements, optional skips and mandatory picks separately.
- [ ] Present all legal reward options, including skipping when allowed, to
  the network. Verify the resulting deck or inventory against visible data.
- [ ] Read the map as nodes and connecting edges. Identify current position,
  reachable next nodes, room types, visible boss and scroll offset. Merge
  overlapping views and refresh hit areas after scrolling.
- [ ] Let the network choose among all reachable nodes. Verify the destination
  after each selection and update the visible map before the next choice.
- [ ] Give shops, rest sites, treasure, events and upgrade/removal selections
  separate handlers. Check prices and resources, distinguish cancel from
  confirm, and pause on unrecognized event text or irreversible choices with
  unclear consequences.
- [ ] Handle elite and boss encounters, act transitions and terminal screens.
  Save the result and stop. Track unsupported rooms and manual interventions
  so assisted runs remain distinguishable.

## Verification and improvement

Start with Python's `unittest`, a fake window provider, recorded frames and an
input recorder. Add a failing example for each bug before fixing it. Keep live
desktop checks explicit and separate from automated tests.

| Check | Cases and expected result |
| --- | --- |
| Capture | Outer vs client bounds, negative origin, resize, invalid monitor, duplicate titles, minimized window and failed lookup. Exact pixels or explicit failure, with no monitor fallback. |
| Pixel conversion | Known color patches produce matching RGB and BGR values from one grab. Check dimensions, channels and crop offsets. |
| Vision | Compare labels per field and per complete decision. Measure false positives and abstentions separately. Check that boxes land inside labeled safe targets. |
| Policy | Illegal choices have zero probability. Test duplicate cards, free cards, multiple targets and End Turn for inclusion when legal, never for preference. |
| Controller | Simulate focus loss, moved window, changed hand, delayed effect, timeout and emergency stop. Assert exact input counts, released buttons and no duplicate sends. |
| Replay | Check legal sets, state resets and zero real input. Replay twice with fixed weights and sampling seed for reproducibility. |
| Live | Inspect previews first. Arm one action at a time. Require successful targeted, untargeted and End Turn checks before enabling a continuous fight. |

### Evidence to keep

The [first sample manifest](../tests/ironclad-01.json) records the generated
seed `EFKWXMDFHAL9` on build `v0.111.1`. Single-player Standard, Ironclad,
Silver Crucible, then the left normal fight in Underdocks yielded a 39 HP
enemy and an opening hand of Bash, Defend, Defend, Strike, Strike.

For future live comparisons, [Custom Mode](https://slaythespire.wiki.gg/wiki/Slay_the_Spire_2%3ACustom_Mode)
supports entering a seed. Keep those trials separate from Standard. Match build,
unlocks, difficulty, choices and route, and verify the map and initial draw
before comparing policies. Seeded reproduction has not been tested here.
Use PNG replay for exact pixels and additional seeds for evaluation.

- [ ] Write one local record per decision with run ID, build, mode, policy
  version, frame references, observed facts, legal candidates, probabilities, choice,
  input result, elapsed time and verified outcome. Link the next observation.
- [ ] Keep raw captures local by default. Ignore the run-output directory
  before collecting traces. Review and crop any fixtures intended for Git.
  A desktop region may contain unrelated windows. Retain failures and a small
  sample of successes, with a configurable storage cap.
- [ ] Report recognition accuracy, unsafe proposals, abstentions, verified
  actions, timeouts and manual interventions. Separately track HP lost per
  fight, fights won, floors reached, act clears and unassisted wins. Include
  sample counts, difficulty, character and build with each comparison.
- [ ] Require zero inputs on blocked replay cases and zero illegal proposals
  on the supported evaluation set before expanding live autonomy. Review
  failures by layer so a bad read does not get counted as a strategy error.
- [ ] After a game update, check fresh screenshots against the readers and
  catalog in preview mode. Revalidate affected actions before re-arming.

### Animation-free training

The first goal is to test decisions quickly, independent of the live UI.
A screenshot tests perception. A trace shows the outcome of a recorded
choice. Neither supplies outcomes for untried choices. A displayed seed is a
reproduction key to verify, not a saved fight state.

- [ ] Record a **decision trace** during authorized manual play. Start with
  a settled before frame, the chosen action and target, then a settled after
  frame. Record build, mode, difficulty, character, unlocks, modifiers, seed,
  route and every prior choice. Mark missing context as unknown. The current
  manifest has an opening observation and no combat transitions.
- [x] [Replay a recorded path](../README.md#offline-decision-traces) without
  sleeps or desktop access. Synthetic checks cover opening, follow-up,
  combat, divergence, interrupted writes and unfinished outcomes. No full
  real combat trace has been collected.
- [ ] Verify a real trace against independent observations. Keep
  seed, future frames, unobserved draws and outcome labels out of policy input.
  Use recorded choices to verify transitions, never as examples of what
  to choose. Stop trace playback on divergent actions.
- [ ] Verify seeded resets in separate authorized trials. Compare the map,
  opening choices, encounter, hand, intent and each subsequent observed
  transition for the same actions. Log the first mismatch. A matching opening
  alone is insufficient. Never reset the user's active run for this check.
- [x] Compare the installed build against [divine-sts2's pinned fingerprints](https://github.com/favet/divine-sts2/blob/7cb715916fc9abfb0281c0adf4939c74468e05a4/python/sts2_native_sim/cli.py).
  Both DLL and PCK mismatched. Installed product revision starts `cc1f9462`;
  upstream [documents](https://github.com/favet/divine-sts2/blob/7cb715916fc9abfb0281c0adf4939c74468e05a4/docs/version-compatibility.md)
  `59260271` (v0.107.1).
- [x] Test standalone host startup on `cc1f9462` with Divine `7cb7159`.
  The .NET 9 Release build and shallow `doctor` passed. In a temporary
  working directory, the host exited before replying to `hello`:
  [InitializeOnce](https://github.com/favet/divine-sts2/blob/7cb715916fc9abfb0281c0adf4939c74468e05a4/src/Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs#L347)
  calls `ModelDb.Init()`, but the installed DLL metadata shows only
  `Init(injectedModelTypes)`. This is the first observed incompatibility,
  not necessarily the only one. No reset or gameplay action was requested.
- [x] [Patch startup and read the native catalog](../README.md#headless-catalog-check).
  [Local patch](../patches/divine-startup.patch): handle the optional
  `ModelDb.Init` argument, public `RunManager.FadeIn` and optional
  `CardSelectCmd.UseSelector` flag. The patched console host crashed in
  `Godot.OS.GetCmdlineArgs` during logger startup. With headless Godot
  .NET 4.5.1, `hello`, `catalog` and `close` succeeded on `cc1f9462`.
  Verified 596 distinct card IDs, 5 characters including Ironclad, 85
  encounters and starter target types. No battle, reset or policy tested.
- [x] [Audit combat signatures offline](divine-first-battle.md). The installed
  build is incompatible with Divine's combat setup and turn transition.
  The catalog host remains incompatible.
- [x] Repeat [one isolated starter battle](divine-first-battle.md) in
  separate patched headless workers. Identical 21 actions, all 22 observed
  states and hashes, turn 8 victory at 42 HP. No opener or reward choice.
- [x] Connect untrained networks to combat-only decisions on two headless
  seeds. Five initializations won both; an End Turn-only control lost both.
  Replays matched. [Timing and limitations](divine-first-battle.md#untrained-network-checks).
- [ ] Check for differences in win-only results on a broader, authorized
  sample of first encounters before scaling. Validate transitions independently.
- [x] [Read one offline native decision](../README.md#divine-compatibility).
  Upstream's standalone Python projection preserved the synthetic record
  and legal mask. Rejected missing/unsupported actions and wrong builds.
  The isolated battle uses a different build and a diagnostic-only strong
  debuff mapping. Do not relax the reader pins based on that diagnostic.
- [ ] Before native evaluation, confirm permitted use, a supported build
  and isolation from real saves. Verify all three opening branches, never
  substitute a map reset for the opener, and check first-fight endings
  against independent traces. Keep all vendor rewards and hints out of fitness.
- [ ] For branching experiments, put a validated, permitted headless backend
  behind a small interface. `reset(scenario, seed)` yields the initial visible
  state and legal choices. `step(action)` advances to the next decision with
  observation, reward and terminal status. Reject unsupported transitions
  explicitly. Separate the policy's random seed from the environment's.
- [ ] Before using outcomes for learning, compare transitions against traces
  from different seeds, including draws and turn boundaries. Report matched
  steps, divergences, unsupported cases and decisions per second. Hold out
  entire seeds for evaluation. Keep simulated scores separate from live wins.
