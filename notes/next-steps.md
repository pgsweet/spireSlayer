# V8 follow-up experiments

Start with the [handoff](handoff.md) and check the running dashboard.
This backlog records ideas for later. It does not start training or authorize
live play. Keep the game rules, random draws, legal choices and outcomes
unchanged throughout speed work.

## Before the next training run

**Defer a long run at V8 update 1,976.** The
[paired evaluation](plan.md#returning-player-evaluation) found a large
drop even on familiar maps when introductory rewards stopped repeating.
Changing the network or adding seeds alone leaves that mismatch in place.
The steps below are proposed work. The current dashboard has no
returning-player training switch.

1. [Preserve the learner](handoff.md#resume-safely) with its optimizer.
   Give the new training environment a separate identity in checkpoints
   and reports. Keep old runs reproducible and reject incompatible resumes.
2. Start with one prior run and cover Overgrowth and Underdocks using
   native reward generation. Record each area's share and unlock state.
   Vary other unlocks in a separate experiment. Verify diverse early
   rewards, correct area and boss, cold versus reused traces and reload.
3. Run a short comparison on separate stores. Give fresh V8 and a copy
   initialized from 1,976 the same training seeds, area schedule, action
   draws and game budget. Record whether optimizer state carries over.
   Compare setup, warm seconds per update, steps per second, retries
   and total time including assessments. Keep the original speed gates.
4. At fixed checkpoints, [evaluate both areas](../README.md#frozen-ppo-evaluation)
   separately on groups 1–5 with 50 maps each. Report Act 1 clears,
   later boss reach, wins and invalid attempts against the frozen baseline.
   Compare common valid pairs within each area. Keep evaluation data out
   of gradients, curriculum and checkpoint selection. Reserve `--fresh`.
5. Before an overnight run, verify the intended history and area on
   actual training trials, successful restart and timing. Investigate
   any new invalid cases or unexplained slowdown. Use the
   [live audit](plan.md#live-v8-audit) to track behavior alongside outcomes.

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

1. **Native execution.** [Dispatch measurements](plan.md#headless-campaign-dispatch)
   cover shorter idle waits and shared property readers. Separate game
   logic from host overhead within card plays, turn transitions, nested
   choices, map creation and act changes. Measure allocations, garbage collection, reflection and
   waiting. Consider caching immutable map metadata only if every reset
   still reproduces the map, random counters and subsequent state.
2. **Worker scheduling.** See the [CPU sweep](plan.md#v8-cpu-scheduling-and-attention)
   for the matched worker comparisons. Keep automatic CPU placement.
   The scheduler already sends pending games to free workers. For the
   next test, follow multiple 64-trial worker lifetimes. Measure the
   extra time for coordinated restarts, failed lanes and uneven capacity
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
