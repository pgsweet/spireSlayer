# Divine: two linked fights

This historical diagnostic tests continuity across two fights. Its fixed
route and early rewards cannot establish generalization across player
histories or starting areas. See the [V8 evaluation](plan.md#returning-player-evaluation)
and [live results](plan.md#live-v8-audit) for the current campaign evidence.

Native headless diagnostics (vendor `7cb7159`, game `cc1f9462`), not live parity. Ironclad A0, two
reachable normal fights, one continuous state. A fixed route is diagnostic only.
`python/run_room_cycle_acceptance.py` uses a custom deck, takes gold and a card,
then enters an event. It does not establish starter parity, skip or fight two.

## Measured runs

Each row matched a fresh worker replay, including the initial observation,
every action, state hash, inventory diagnostics, RNG counters and final enemy
reports. The first four samples use uniform legal combat draws with a separate Python RNG,
not networks. The replay contributes no extra points. All four cases took
gold. HP, gold and deck columns show first result to second result.

| Seed | Draw seed | Card | Steps | HP | Gold | Deck | Defeats |
|---|---:|---|---:|---|---|---|---:|
| SPIRETEST1 | 42 | skip | 61 | 36 to 7 | 99 to 118 | 10 to 10 | 4 |
| SPIRETEST1 | 42 | SETUP_STRIKE (0) | 63 | 36 to 17 | 99 to 118 | 10 to 11 | 4 |
| SPIRETEST1 | 0 | TREMBLE (1) | 53 | 14 to 0 | 99 to 118 | 10 to 11 | 3 |
| SPIRETEST2 | 42 | skip | 54 | 53 to 34 | 99 to 110 | 10 to 10 | 4 |

Three distinct enemies died in room one. Combat ID 1 was reused in room two;
the loss left that enemy alive. No credit for room clear, HP, loot or survival.
This validates the observed fixed rosters, not summons, revivals or boss phases.
The skip path preserved the deck; callback count has not been independently
instrumented. These four cases do not estimate policy quality.

### Frozen neural decisions

Linked policy v1, draw seed 42, fresh untrained weights per network seed.
The same instance chooses combat plays, targets, end turn and the first
card or explicit skip. Route, gold collection and room exit remain fixed.
Every row matched a second worker, including all action IDs and evidence.

| Game seed | Network | Card | Steps | Targeted plays | Fight 2 | Points |
|---|---:|---|---:|---:|---|---:|
| SPIRETEST1 | 0 | SETUP_STRIKE | 43 | 16 | win | 4 |
| SPIRETEST2 | 0 | skip | 45 | 17 | win | 4 |
| SPIRETEST1 | 1 | SETUP_STRIKE | 42 | 17 | win | 4 |
| SPIRETEST2 | 1 | TREMBLE | 48 | 18 | win | 4 |
| SPIRETEST1 | 2 | BLOOD_WALL | 46 | 19 | win | 4 |
| SPIRETEST2 | 2 | SETUP_STRIKE | 51 | 16 | loss | 3 |

Separate stress case selected for early death: SPIRETEST1, network 0,
draw seed 220461. Both workers stopped after 33 steps, 10 targeted plays,
two confirmed defeats, one living enemy and zero player HP. No menu was
requested. A null second result is not a loss or a card skip. These are
regression cases, not a win-rate estimate or evidence of learning.

After configuring OS isolation and the build dependencies below, reproduce
one pair with the command below. Omit `--repeat` for one worker. Add
`--card 0`, `--card 1 --draw-seed 0`, or `--seed SPIRETEST2` for other rows.
For the neural cases use `--network 0` (or 1 or 2) instead of `--card`.
Add `--draw-seed 220461` to network 0 for the early loss.

```powershell
python -B -W error -m tests.check_linked --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --repeat
```

The flag acknowledges isolation, not enforcement. Run without elevation in
a sandbox denying writes to game files and real saves. The launcher verifies
the DLL, PCK and Godot hashes before launch, builds from a pinned export,
uses a temporary profile and a 30-second worker deadline, and stops on error.

## Population comparison

Use the same isolated environment as above and the [batch command](../README.md#frozen-population-comparison).
The runner builds once, checks pins before each fresh worker, and schedules both
game seeds for every distinct network and draw seed. At least two networks,
at most 64 cases before replays. Each game seed must reproduce the same
reset map and first decision across all candidates and draws. The SHA-256
fingerprint covers the route, state hashes, observations including legal
menus and RNG, and diagnostic inventory. Do not compare later states across
networks: actions can legitimately change them.

Population sampling uses three child streams of NumPy SeedSequence(draw_seed),
in order: first fight, first card offer, second fight. A longer fight cannot
shift the next phase's draws. Reproduce individual cells using
`tests.check_linked --network N --phased --seed GAME --draw-seed D --repeat`
with the isolation flag. Without `--phased` the single-run command retains
the earlier one-stream results above. Do not pool the two sampling modes.

| Draw seeds | Trials | Both won | First losses | Second losses | Points by network 0 / 1 / 2 |
|---|---:|---:|---:|---:|---|
| 42, 73 | 12 | 9 | 0 | 3 | 15 / 15 / 15 |
| 0, 1 | 12 | 7 | 0 | 5 | 14 / 14 / 15 |

Both phased batches matched fresh replays for every trial. All 24 took
a card. Only SPIRETEST1 with draw 0 separated candidates: networks 0 and 1
lost the second fight, network 2 won. The other seven scenarios tied on
points. These draws reuse two development routes and do not measure
generalization. No model was selected or updated.

The optional report contains only the last successful saved batch, not
history. Any failed worker, invalid evidence or replay divergence aborts
the comparison. Do not score a partial matrix or treat errors as deaths.
The CLI reports the failing game, draw and network. A confirmed early death
is valid, contributes enemy points and counts as neither a skip nor a
second loss. `tied_candidates` counts members of non-singleton score groups.

The [dashboard preset](../README.md#simulator-benchmark) alone enables
the larger 25 x 2 x 4 schedule, without replay. CLI batches still cap at
64 cases. With `--workers 1` (default) through `--workers 4`, each CLI case uses
its own process and temporary profile. Parallel completions are serialized
for progress; the CLI report preserves schedule order. The website stores
cells by completion with explicit network, game and draw identifiers.

### Genetic training

The first [dashboard training](../README.md#simulator-training) session used
25 policies initialized from seeds 0-24. Generation N scores the parents
on both maps with four unique phased draws, beginning at 1000 + 4(N-1).
All 200 trials must be complete; never reuse frozen history for selection.
Rank only by total confirmed enemy defeats, shuffle exact ties, keep three
elites and sample 22 parents with replacement from the top six. Each weight
or bias independently has a 5% chance of Gaussian noise with sigma 0.1.
No selection pressure for HP, speed, loot, room clears or holdout scores.

| Generation | Enemy points / 800 | Both fights won / 200 |
| --- | ---: | ---: |
| 1 | 726 | 144 |
| 2 | 739 | 139 |
| 3 | 772 | 172 |
| 4 | 761 | 161 |
| 5 | 781 | 181 |

Use matched draws to compare populations. These are population totals,
not independent samples of unseen maps. Draws affect policy sampling, not
the game seed. Neither holdout nor audit enters fitness.

| Phased draws | Initial points | Generation 5 points | Initial double wins | Generation 5 double wins |
| --- | ---: | ---: | ---: | ---: |
| 9000-9003 | 700 | 769 | 107 | 169 |
| 10000-10003 | 721 | 770 | 126 | 170 |
| 10004-10007 | 737 | 796 | 138 | 196 |

The last two rows reloaded the checkpoint after training. To audit the
latest validated population read-only on those draws, use the same Windows
environment and isolation requirements as the dashboard:

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_linked_training --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"
```

### Dashboard speed

The original local dashboard batch (8edb2f0) took 141.814 s. Using
[the speed check](../README.md#simulator-benchmark) with that saved snapshot:

| 200 trials | Wall time | Speedup |
| --- | ---: | ---: |
| Batch 1 | 7.820 s | 18.13x |
| Batch 2 | 7.951 s | 17.84x |
| Batch 3 | 6.978 s | 20.32x |
| Batch 1 including server preparation | 12.834 s | 11.05x |

Times use the dashboard job clock, including runtime verification, all four
worker launches, trial execution, progress snapshots and worker shutdown.
One-time setup (5.011 s) builds the temporary host and verifies the runtime.
The 10x assertion applies to each job, not startup. Timings depend on machine
load. Compare all saved fields per network, game seed and draw seed plus
opening fingerprints, ignoring completion order. No cached policy results.

Each new worker serves 50 trials. It retains the generated maps for the
two fixed seeds, checks RNG and initial state consistency, and resets run
state only at trial boundaries. Run `python -B -W error -m tests.check_worker_reuse
--isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"` **only
under external OS isolation** as for the linked CLI. Eight reused trials
matched fresh traces in forward and reverse order; a mid-trial reset failed
as required. Repeat this test when changing the host or adding seeds.

Native dashboard smoke on a temporary four-network configuration (IDs
0 through 3, both seeds, draw 0): eight valid trials, 25 enemy points,
one double victory, seven second-room losses. About 12 seconds including
build with four workers. This is not a 25-network result or time guarantee.

## Run protocol

See `Sts2.NativeSim.Protocol/Messages.cs` and `Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs`
(lines 182, 681, 774, 835, 931, 1329, 1901). RPC v1, observation schema v2.
- Stock `run_reset` uses `ResetRequest`: constructs combat before generating the map.
  Check initial HP, loadout and RNG for side effects. No opener, no Act 1 clear credit.
- `run_step({action_id})`: use a unique current ID from `result.legal_actions`;
  require agreement with `observation.decision.legal_actions`. Match `transition.action_id`,
  `kind` and consecutive `history_length`; keep `game_build`, seed and ascension fixed.
- `decision.kind=map_choice`: check `run.act_index=0`, `act_floor`, `map.current`,
  `visited`, `points[].{coord,point_type,children}`. Match `choose_map` parameters
  `col,row,point_type` to legal starts or current children. Verify actual room entry.
- Run combat: living player, no living enemy and sole `generate_room_rewards`
  indicate a room boundary, not a kill count. `terminated`, `observation.terminal`
  and `victory` remain false. Confirm death separately: dead player, terminal, no actions.
- After fight one only: `room_reward_choice`, `room_rewards.rewards[]` with
  `reward_index,kind,options[].model_id,resolved`. Check every `choose_room_reward`:
  `reward_index,option_index,reward_kind,model_id`. Card indices start at 0;
  non-card take is 0, skip is -1 (raw type name, null ID). Refresh after each choice.
  `leave_room_rewards` is offered even with unresolved items; not a per-item skip.
  Verify map return and visited path, then the next legal combat. Stop at its result.

## Scoring and later tests

- Rank complete common trials by Act 1 clears first (continuous opener through boss),
  then +1 per confirmed enemy defeat. No HP, floor, vendor score or replay credit.
- Track `combat.creatures[]` by fight and `combat_id`; check `side,model_id,hp,alive`.
  Require confirmed final death per enemy. Test simultaneous deaths, repeated frames,
  ID reuse, escapes, summons and revivals. Disappearance or a phase change is not proof.
- [Offline checks](../tests/test_room_choices.py) reject missing or extra choices,
  stale actions on resolved rewards and unreachable map nodes in synthetic menus.
  The linked validator also checks history gaps, resolution and inventory deltas.
  Unknown outcomes, nested prompts without support, crashes or timeouts invalidate trials.
- Later, replay card-take and skip separately. Compare observations, legal sets and
  `state_hash` per step. Verify HP, `run.gold/deck/relics/potions` and `rng_counters`
  across rooms. Map omits inventory; rewards omit HP. Require independent continuity evidence.

## Offline integration

Run `python -B -W error -m unittest tests.test_two_fights tests.test_act_fitness`
and `python -B -W error -m tests.check_defeat_probe` (.NET 9). The latter runs
[fake combat objects](../tools/defeat-probe/Program.cs), serializes final outcomes
and checks Python scores two defeats across two fights despite player death.

The linked patch attaches [DeathProbe](../tools/defeat-probe/DeathProbe.cs)
to each entered CombatState before the first action. It calls Finish once on the
confirmed result before teardown, disposes on exit and adds the result as
`enemy_outcomes` on that step only, outside the observation. No stock Divine
frame has this field. Require every original enemy's combat_id, model_id and
outcome (alive, escaped or defeated); invalidate on any probe error. The fixed
roster probe rejects summons and identity changes. Verify event timing,
creature removal and ID lifetime independently before trusting the feed.

Static inspection of `cc1f9462`: Damage can collect several dead creatures
before Kill processes them individually. KillWithoutCheckingWinCondition
invokes Died before removal. CombatState.RemoveCreature detaches the state,
not the ID. The fake double-defeat regression interleaves a roster change
between Died events. Reconcile the whole roster at Finish, not mid-action.
Prevented deaths with a revival but no Died event remain unsupported.

[check_two_fights](../src/training/two_fights.py) checks a narrow two-Monster
route. It trusts the initial offered starts and caller's build verification.
Only gold and card takes, skips and ordinary room exit are supported; require
an explicit card decision. No potion use, item takes or other inventory effects.
Schema 3 diagnostic fields cross-check HP, gold, deck multiplicity, upgrades,
enchantment IDs, relics and potion counts. Compare potion slots on both sides
of the map, not within it. RNG counters must not rewind. For each branch use
`verify_replay` to compare actions, state hashes, observations, diagnostics
and outcomes, ignoring timing. Replay is not a second trial. Never feed
diagnostic fields into policy or fitness.

## Linked build

Run `python -B -W error -m tests.check_linked_build` with the optional vendor
checkout, .NET 9 and local Godot packages configured as in the catalog guide.
This exports the pinned revision to a fresh temporary folder under runs/,
applies startup, battle and [linked](../patches/divine-linked.patch) in order,
copies DeathProbe.cs, checks four source hashes and compiles. It does not
launch a worker. Do not patch the existing battle or catalog hosts.

Static findings for `cc1f9462` and the corresponding experimental changes:

- CombatRoom.StartCombat calls SetUpCombat, then AfterCombatRoomLoaded.
  Divine patches the latter to SkipVoid. Normally it schedules RunTurnLoopAfter
  and StartCombatInternal(turnState), which loops until combat ends. Do not
  await that loop or call SetUpCombat twice. LinkedResetAsync creates a run
  without a throwaway encounter. After map entry require a fresh turn state,
  run creature and start hooks, then one StartTurn. Verify turn 1 Play,
  opening piles, HP and first intents independently. Act floor is row + 1.
- CheckWinCondition settles a pending result after direct actions. Confirm
  victory hooks and healing in the first trace. BeginRewardsSet returns a
  task for the entire reward set. SelectLocalReward has no retry or fallback.
  ExitCurrentRoom invokes BeforeLeavingRoom, which calls OnSkipped for
  unselected rewards. Confirm one skip per item and verify completion.
- The old Counters field silently produced an empty dictionary. The patch
  reads SerializableRunRngSet.Rngs and each SerializableRng.counter. Missing
  counters are still fatal. A card take removes the chosen option from the
  resolved offer; verify that the remaining options are unchanged.
- [collect](../tests/linked_diagnostic.py) takes an injected RPC callable.
  Offline tests: `python -B -W error -m unittest tests.test_linked_diagnostic`.
  Two normal nodes at most, gold if offered, one card index or explicit
  skip, no second rewards. Uniform and frozen neural modes never train.
  Host limit: 64 trials, 170 steps per trial. Both seeds have a compatible route.
- Linked-only fields: `playable_targets` follows the hand, with null for
  unplayable, [] for untargeted and enemy combat IDs otherwise. Compare
  every pair and End Turn with the RPC list. This checks enumeration, not
  the correctness of the shared native CanPlay/IsValidTarget methods.
  Require CanSkip, verify reward HP and compare selected upgrade level
  against the permanent deck. Unknown neural vocabulary stops the run.

## Permission gates

Both upstream fingerprints mismatch `cc1f9462`. [Combat fixes](divine-first-battle.md)
alone cover neither run entry nor restore. The user approved as many isolated
simulator sessions as needed for these diagnostics, including first rewards
and replays. Require OS isolation protecting saves and installation.
No bootstrap, deep doctor, full app, live input, training, restore,
mid-run reset, automatic retry, second rewards or act advance.
