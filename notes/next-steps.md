# Training follow-up experiments

Start with the [handoff](handoff.md) and check the running dashboard.
This backlog records ideas for later. It does not start training or authorize
live play. Keep the game rules, random draws, legal choices and outcomes
unchanged throughout speed work.

## Before the next training run

The [Boss replay comparison](balanced-replay.md) supports warm-starting
Balanced replay from Boss replay 2,400. The [overnight preset](../README.md#v10-balanced-replay)
requires confirmation. Keep the original source and its assessments.
For the new run compare the final and earlier retained policies against
the copied actor on matched development campaigns. Track verified later
card and boss comparisons per attempt, Test Subject coverage and deaths
by form, rotating wins, Act 1 survival, and time per warm update.
The final reserved maps remain sealed. Verify the Observer fixes separately.

### Speed follow-up

Use the [matched campaign schedule](worker-speed.md#replay-and-combat-encoding)
and compare several worker lifetimes before projecting overnight savings.
Track replay prediction time, the final wait for replay, save time, and
wall time separately. Only compare native stage totals from logs with
the same pair coverage. Count choice calls taking at least 10 ms and measure their
share of the slowest worker's time. Check which prompts and native
continuations account for these waits before changing the host. Removing
the idle pause did not improve throughput. Retain the existing game rules,
prompt order, completion checks and both independent trials in each pair.

### Earlier Forecast experiments

[Forecast update 2,500](forecast-2500.md) completed the full schedule.
Keep the verified learner and the [Focused reference](mixed-regression.md#focused-replay-at-2000-updates).
The [Boss replay preset](../README.md#v10-boss-replay) is available on
the completed Forecast learner. It changes replay sampling only. A full
overnight run is experimental. Compare its retained checkpoints against
Forecast without assuming improved win rates from a short speed check.

1. **Verify decisions on the actual game and isolate failures.** With a
   separately authorized set of live trials, use the saved 2,500 actor.
   Start with 10 random seeds and 10 matched simulator seeds. Record the
   first divergence in menus, legal actions, intent, HP or outcome per
   matched seed. Count interventions separately from deaths. If the
   campaign stalls, fix the first reproducible bridge problem before
   changing learning. Independently reproduce the three replaced maps
   and two alternate-play failures in the [reliability log](forecast-2500.md#reliability-and-cost)
   with their original evidence where available. Preserve unsupported
   cases as invalid unless the native terminal ledger or prompt verifies.
   Check the separate Underdocks `SPIREQ3112` result with the retained
   2,400 policy and draw 73001.
2. **Investigate the [late gold drop](forecast-2500.md#frozen-behavior-check)
   and missed wins.** Capture complete reward prompts on new isolated
   training draws. Split gold-only, linked rewards and early exits.
   Compare updates 2,400 through 2,500 on identical observations.
   Verify whether the amount, alternatives, potion capacity and menu
   state are visible and consistent in both adapters. Use the
   [branch audit](mixed-regression.md#checking-missed-finishes) on
   400 frozen draws, including one-energy hands, quiet turns, full-HP
   rest and gold menus. Re-run legal alternatives from the same state.
   Report immediate fight wins, HP loss, campaign survival and whether
   skipping gold resolved another linked reward. Keep one-HP-short
   controls. Split final boss results by starting area, entry HP,
   deck size and encounter. Check predicted win probabilities against
   observed outcomes on training draws. Keep development cases out of
   all training labels. Never treat missing damage as zero.
3. **Test one change at a time.** Compare the existing Forecast
   sampler against more late boss coverage at the same budget of
   12 attempts per update. Prioritize underserved Act 3 encounters
   for sampling across training games only. Keep one shared policy,
   current rules, legal masks, campaign rewards and outcome-only credit.
   Avoid card rankings or encounter-specific move rules. If few attempts
   reach a usable branch, measure the yield before increasing the budget.
   Compare both arms from the same 2,500 actor with identical warm-start
   settings, draws and simulator builds. Use 100 updates per arm for a
   cost and stability screen. This cannot establish a win-rate gain.
4. **Decide whether to scale.** Target at most 10% extra warm update
   time over an unchanged control measured separately on the
   same hardware. Require exact reload, report all replacements and
   retain the 50× matched speed gate. Check overall wins, Queen and Test
   Subject conversion, Act 1 clears and Act 3 entries on both matched
   development panels. Show paired differences by seed, including
   uncertainty. If promising, repeat on a disjoint training schedule
   and extend both to 500 updates. If running a full night first, retain
   the baseline and compare the same early checkpoints before recommending
   Boss replay for future runs. Keep the final maps sealed.

The [baseline](handoff.md#resume-safely) is preserved. Mixed V8 reached
2,500. The [two additional replications](mixed-regression.md#independent-rate-replications)
support a lower rate for future V8 training. Keep 0.00003 distinct from
the V9 objective and its 0.00006 rate. [V10](../README.md#v10-targeted-replay)
and its lower-rate V8 control now have pinned, resumable specifications.
Use the [isolated runner](mixed-regression.md#matched-training-experiment)
to check every draw including reserves. Consecutive IDs overlap.
Keep rejected Hemokinesis deaths, unresolved Flex Potion follow-ups
and action budget limits separate. Capture replayable evidence on
recurrence and leave uncertain outcomes unscored. Check the
[private phone route](../README.md#phone-access) on every dashboard launch.

1. Review the mixed campaign checks every 100 updates. Compare the two
   starting areas separately. Track replacements, Act 1 clears, Act 3 reach
   and wins. A high introductory Act 1 score alone gives little evidence
   about the [returning-player gap](plan.md#returning-player-evaluation).
2. At predetermined checkpoints, [evaluate both areas](../README.md#frozen-ppo-evaluation)
   on groups 1–5 with 50 maps each. Compare common valid pairs within each
   area against mixed update 500. Report boss reach, wins and invalid attempts. Keep
   panel data out of gradients and curriculum. Reserve `--fresh`.
3. Investigate unsupported event combat and mismatched enemy identities.
   Track confirmed Trial abandonments separately. Preserve rejection of ambiguous
   results. Test additional unlock states separately from area selection.
4. Use the [live audit](plan.md#live-v8-audit) to track behavior alongside
   outcomes. Measure nonattacking blocks and missed lethal opportunities.
5. Use the [rest and late-combat experiment](mixed-regression.md#rest-and-late-combat-experiment)
   as the baseline for V10. Compare the verified full and injured rest
   counts and check whether the balance within each batch survives across
   batches with only one band present. Keep HP out of the legal mask and
   rewards. Compare on the same menus at low, nearly full and full HP.
6. For late-game survival, measure room visits as well as deaths. Separate
   elite encounters, ordinary fights, Kaiser Crab and Test Subject. Compare
   short-term fight survival and later outcomes for each changed action.
   Do not impose any route or move preference from these associations.

For a direct simulator comparison, match build, unlocks, area and seed
when supported. Replay recorded legal choices and locate the first
different observation, offer or applied effect. Keep random live results
separate while seed entry is locked.

## Baseline before deeper simulator work

- [CUDA and native timings](plan.md#v8-cuda-and-native-profiling) cover
  40 games per update. The same replay took 3.93 s to learn on NumPy and
  2.41 s on CUDA at the warm median. The short CUDA job averaged 8.27 s
  per warm update, including 5.30 s collecting campaigns. The initial
  native changes alone showed no clear speedup.
- [V8](../README.md#v8-action-outcomes) already has attention and
  action-conditioned outcome prediction. The [five-update pilot](plan.md#v8-action-outcomes)
  did not establish better play. Its results came from disposable copies.

## Speed experiments in priority order

Start with the [matched worker and V10 comparison](worker-speed.md).
The 100× Act 1 target is still open. Keep the original native compilation
settings because alternative settings changed trial traces after reuse.
For Balanced replay, start by separating native choice execution from
waiting for continuation callbacks on identical recorded menus. Measure
both members of each replay pair separately from the ordinary games.
CUDA now groups 1,024 frozen predictions per call. Changes to the
256-sample optimizer batches would be separate learning experiments.

1. **Native execution.** [Dispatch measurements](plan.md#headless-campaign-dispatch)
   cover shorter idle waits and shared property readers. Separate game
   logic from host overhead within card plays, turn transitions, nested
   choices, map creation and act changes. Measure allocations, garbage collection, reflection and
   waiting. Consider caching immutable map metadata only if every reset
   still reproduces the map, random counters and subsequent state.
2. **Worker scheduling.** See the [CPU sweep](plan.md#v8-cpu-scheduling-and-attention)
   for the matched worker comparisons. Keep automatic CPU placement.
   The scheduler already sends pending games to free workers. For the
   [V10 repeat](mixed-regression.md#v10-timings), the warm median was
   5.84 s but the mean reached 6.17 s. Follow multiple 64-trial worker
   lifetimes. Measure the extra time for coordinated restarts,
   failed lanes and uneven capacity
   separately. Keep draw assignments, result order, isolation and the cap.
3. **GPU learning.** Profile backpropagation and kernel launches. Test
   larger minibatches (512 and 1,024 versus 256), mixed precision and
   more efficient packing of variable-length menus independently.
   PPO already checks KL divergence after each complete pass, up to
   three passes. Evaluate adaptive epoch counts and any cutoff change
   as learning experiments.
   Compare quality at equal games and equal wall time, including reload.
4. **Lower-priority alternatives.** The replay pool already shares
   frozen weights. Check native serialization, pipe waits and decoding
   separately before adding binary messages or shared observation buffers.
   Timing the trusted replay result alone cannot identify bottlenecks
   in the native pipe. Preserve the restricted worker boundary. Test
   batched GPU inference only after including queue and transfer delays.
   Defer a language rewrite until a measured bottleneck justifies the
   cost of proving equivalent gameplay.

For simulator comparisons, freeze the same actor, maps and draws. Compare
full traces, state hashes, legal actions, invalid cases and outcomes across
cold and reused workers. Use disposable checkpoints and verify reload.
Report setup, warm collection, steps per second, retries, saves and total
update time separately. Include long late-act runs. The proposed targets
are under six seconds per warm update and eventually four. Keep the
[Act 1 speed gate](../README.md#act-1-performance) separate.

## Learning, generalization and live controls

- **Model size.** Test wider attention or additional layers only against a
  matched V8 baseline. Compare prediction accuracy on held-out turns, policy
  quality and seconds per update. Preserve the previous checkpoint if a
  changed layout requires a new version.
- **Combat and rewards.** Review the 25-update combat probes and 100-update
  campaign checks. Compare exact lethal damage with one HP short, single
  and two-card finishes, remaining energy, and confirmed kills after
  blocking. Track Defend on nonattacking intents, healing at full HP when
  Smith is available, skipped gold and unfinished rewards. Keep these
  diagnostics out of rewards, legal masks and move rankings. The Cheese
  event was a curiosity only.
- **Overfitting.** Compare uniformly sampled familiar maps with held-out
  maps separately from late-act revisits. Evaluate frozen policies on the
  same five disjoint groups at 50, 200 or 1,000 maps each. Larger stages
  include prior samples. Report valid counts, intervals, Act 2 and Act 3
  boss reach and wins per group and overall. Five-fold retraining remains
  deferred. Keep evaluation out of training and selection, and reserve the
  separate 500-map fresh panel for a final check.
- **Invalid games and item data.** Trace Trial → Double Down abandonment
  separately from death. Leave unsupported attempts unscored and retain
  every evaluation failure. Record offers, skips, selections and confirmed
  gains to distinguish pick rates from inventory changes.
- **Supervised playtest.** Check Skill Potion, Attack Potion, Headbutt,
  partial selections, upgrades and exhaust prompts through return to
  combat. Compare the observed choices, model request and applied result.
  Record where intervention was needed. Pause on ambiguous state. See
  [live controls](../live/README.md) and [playtest notes](plan.md#campaign-playtest-follow-up).
