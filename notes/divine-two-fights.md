# Divine: two linked fights

Source review only (vendor `7cb7159`), not a verified run. Ironclad A0, two
reachable normal fights, one continuous state. A fixed route is diagnostic only.
`python/run_room_cycle_acceptance.py` uses a custom deck, takes gold and a card,
then enters an event. It does not establish starter parity, skip or fight two.

## Run protocol

See `Sts2.NativeSim.Protocol/Messages.cs` and `Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs`
(lines 182, 681, 774, 835, 931, 1329, 1901). RPC v1, observation schema v2.
- `run_reset` uses `ResetRequest`: constructs combat before generating the map.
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
  Still verify history gaps, double takes across steps and actual inventory deltas.
  Unknown outcomes, nested prompts without support, crashes or timeouts invalidate trials.
- Later, replay card-take and skip separately. Compare observations, legal sets and
  `state_hash` per step. Verify HP, `run.gold/deck/relics/potions` and `rng_counters`
  across rooms. Map omits inventory; rewards omit HP. Require independent continuity evidence.

## Permission gates

Both upstream fingerprints mismatch `cc1f9462`. [Combat fixes](divine-first-battle.md)
cover neither run entry nor restore. Audit `EnterMapPointInternal`, `StartCombatInternal`,
reward synchronization/fallbacks and room exit against a separately pinned Godot build.
Require explicit worker, reward and replay budgets plus OS isolation protecting saves
and installation. No bootstrap, deep doctor, full app, live input, training, restore,
mid-run reset, automatic retry, second rewards or act advance.
