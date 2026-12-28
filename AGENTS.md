# Spire Slayer handoff

Read [the current handoff](notes/handoff.md) first for the active campaign,
checkpoint safety, regression tests and open work. Check the running dashboard
before relying on any recorded generation number. If it is offline,
verify saved progress with a read-only checkpoint load. See
[resume safety](notes/handoff.md#resume-safely) before changing the active run.

Always start the dashboard with [private phone access](README.md#phone-access).
Keep the server bound to loopback, use the owner's Tailscale Serve route
and verify both the private page and API before reporting it ready.
Never fall back to a local-only launch.

Start with the [code bible](CODE_BIBLE.md) for the implementation map,
data contracts and focused tests. Read [the capability inventory](notes/plan.md)
and [the CLI guide](README.md) for scope and commands. Update the code bible
when a change moves a responsibility or alters a cross-module contract.
Update the plan when a capability becomes demonstrable. Keep proposed features
separate from measured results.

## GitHub workflow

- Commit and push to GitHub frequently. Push each small, working milestone
  to the current working branch instead of waiting until the end of a session.
- Before each push, run the relevant checks, review the staged diff and
  confirm the remote and branch. Include only changes for the current task.
  Keep screenshots, local runs, credentials and unrelated edits out of commits.
- Use descriptive commit messages. When multiple agents work together,
  the coordinating agent reviews, commits and pushes the combined changes.
- Never force-push. If a push is blocked, report the blocker and which
  commits remain local.

## Current boundary

- Python 3.13 on Windows. Use the same interpreter for pip and tests. The
  project venv has `pywin32`. The system launcher may have only the previous
  `pygetwindow` install.
- Live capture and replay share BGR pixels in `Frame`. Call `capture()` once
  per observation and derive RGB with `to_image()`. Each convenience getter
  takes a new sample. Replay IDs and timestamps refer to loading, not game time.
- Use image-local boxes with exclusive right and bottom. `Frame.screen_point`
  uses the actual capture origin, which may differ from the Windows client
  origin after clipping. Replays have no desktop mapping.
- Screenshot capture and replay are read-only. The separate
  [Observer pilot](live/README.md) can control the live game.
  Do not launch it, play cards, end a turn, reset or abandon a run
  without user direction. Offline tests need no gameplay input.
- `detect_combat(frame.bgr, titles=TITLES)` returns diagnostic hints only.
  Pass `TITLES` from `knowledge.cards` to enable the optional title matcher.
  Without it, only the title field is disabled. HP and energy are
  `(current, maximum)` or `None`. Enemy HP follows the left-to-right bar
  order. `enemy_intents` follows that same order. A missing icon is unknown,
  not evidence of no attack. `damage` is the displayed number, not net HP loss.
  `costs` contains badge centers, optional costs, `title` and visible `slot` digits.
  A zero is not missing. No detected badges does not mean an empty hand.
  An overlay can leave a convincing HUD visible.
- Printed effects are in [the versioned catalog](src/knowledge/cards.py).
  Never use the starter deck to fill missing observations. `--json` exports
  partial combat hints with printed definitions, not a validated game state.
  Match only on title pixels. Neither cost nor slot is card identity.
- The user enabled card numbers and Keyboard-Only mode. See the [local
  bindings](README.md#keyboard-only-mode). The tested Observer hotkeys
  do not validate keyboard card selection or targeting sequences.
  Never infer keys from cost, list index or
  enemy order. A slot is valid only for that observed hand.

## Learning boundary

- [Mixed V8 and V9 training](README.md#ppo-training) uses one prior run and equal
  Overgrowth and Underdocks slots. Preserve the original zero-run environment
  and saved learning objective on resume. V9 uses the V8 actor format.
  Warm starts copy only the selected policy into a new learner.
  Keep the introductory Act 1 panel, mixed campaign panel,
  [independent frozen evaluations](README.md#frozen-ppo-evaluation)
  and [live trials](notes/plan.md#live-v8-audit)
  separate. Matching action encodings alone cannot establish game parity.

- Objective: [Ironclad campaign through the Act 3 boss](README.md#three-act-training).
  Same policy for opening decisions, follow-ups, routing and rooms. This
  goal is not authorization for additional simulator runs or live input.
  The first-fight diagnostic still stops before rewards. Offline boss
  segment checks alone cannot certify a full act or supply fitness.
- The user wants the network to learn strategy from outcomes alone. No
  scripted policy, move labels, action rankings or strategic features.
  The mask excludes illegal actions only. Never infer it from partial HUD
  readings. Pause outside the policy if the complete set is uncertain.
- [encode_observation](src/training/observations.py) accepts a decoded CLI
  record, not a frame or the inner combat dict. Keep the title vocabulary
  and order stable; expanding `TITLES` changes the input layout. Bump the
  checkpoint version for schema changes. Keep seeds, later frames, printed effects,
  labels and key mappings out of the input.
- [FirstBattle](src/training/first_battle.py) wraps the combat vector with
  prompt context. It accepts external verified state, not inferred legality.
  Do not send its indices as keys. Record every branch and feed the resulting
  state back to the same network. Reject unrepresentable actions and prompts.
- [Campaign training](src/act_training.py) ranks complete common campaign trials
  by clears, then [outcome fitness](src/training/act_reward.py) in tenths.
  Retain original kill counts and legacy rankings. Use the
  [trial ledger](src/training/rewards.py), never changes in visible enemy
  count. No action preferences. Synthetic trials still use boolean wins.
  Never coerce missing results to false. No gradient updates
  during evolution. The older one-step REINFORCE demo is independent.
  The two-room pilot is separate from synthetic checks and Act 1 selection.
  Do not deploy test weights.
- See [resume instructions](README.md#save-and-resume) and the
  [offline trace example](README.md#offline-decision-traces). Keep both
  under `runs/`. A checkpoint is not a game save; a trace is not a simulator.
- The default [dashboard](README.md#training-dashboard) starts synthetic tasks only.
  The opt-in [simulator dashboard](README.md#simulator-benchmark) on 8766
  uses four Windows low-integrity workers for a fixed 25-network benchmark.
  Each serves 50 trials per batch. Reset only after a verified terminal state.
  Keep HTTP on loopback. No browser-supplied commands, paths or worker settings.
  Run `tests.test_dashboard`, `tests.test_linked_population` and `tests.test_telemetry`.
  Include `tests.test_benchmark_speed`. For native changes repeat the
  [speed and reuse checks](notes/divine-two-fights.md#dashboard-speed) in
  isolation. Never add test batches to the user's history or run files to Git.

## Reproduce the baseline

Run from the repo root. The first three commands are deterministic and have no desktop
or local screenshot dependency.

```powershell
.\.venv\Scripts\python.exe -W error -m unittest discover -v
.\.venv\Scripts\python.exe -W error -m src.training.smoke
.\.venv\Scripts\python.exe -W error -m src.training.evolution_smoke
.\.venv\Scripts\python.exe -m tests.check_replay
.\.venv\Scripts\python.exe src/main.py --replay runs/ironclad-01 --debug-dir runs/debug
```

The last two commands require the five local PNGs in `runs/ironclad-01/`.
Their [manual labels](tests/ironclad-01.json) include the displayed seed,
game version, path, offers, opening hand and values. The check tests size,
offer order on the event and abstention elsewhere, combat abstention on
three noncombat samples, bar positions, HP, energy, attack 8 plus debuff,
title/cost pairs and absence of slot labels on two captures of the same hand.
It also checks three resizes of each PNG. Pile counts are still labels only.
Never use labels,
filenames or the seed as detector inputs. Keep screenshots and debug images out of Git.
Report missing samples explicitly on a fresh checkout.

With the user's additional local crop, run
`.\.venv\Scripts\python.exe -W error -m tests.check_replay --numbered-hand runs/numbered-hand.png`.
This checks slot/title/cost triples on a blank padded canvas and resizes. The crop is
not a complete combat frame. Do not put it in the full-frame replay folder.

For [divine-sts2](README.md#divine-compatibility), first use our read-only
`--check-build`. Both local fingerprints failed at upstream `7cb7159`.
Do not run upstream bootstrap or deep doctor: it can start a worker even
after reporting a mismatch. Do not use the full-app bridge on this profile.
With that optional checkout under `runs/vendor/divine-sts2`, run
`.\.venv\Scripts\python.exe -W error -m tests.check_divine` to check the
reviewed standalone Python projection on synthetic data only. Do not commit
the checkout or raw observations. See [remaining gates](notes/plan.md#animation-free-training).

The [headless catalog check](README.md#headless-catalog-check) is separate
from the offline reader. The ignored checkout already has the tracked
startup patch applied. Use only the headless Godot host for that check,
not the plain .NET server (native crash). No reset, step or live input.
Keep the startup-only fingerprints separate from training acceptance.
The [isolated battle diagnostic](notes/divine-first-battle.md) is a
different host under `runs/divine-combat`. The follow-up authorization was
30 isolated diagnostic battles only. Used 29: one baseline, 24 neural
executions including repeats and four loss-control executions. That earlier
budget is historical. Stop this host before rewards. No gameplay, training
or new scenarios authorized by that check. Keep build pins and tests
separate. Default to offline `tests.test_divine_battle`.

For capture changes, run `.\.venv\Scripts\python.exe -m tests.live_window`
on an unlocked Windows desktop. Focus the test window if asked. This opt-in
test compares every pixel and the origin twice using a temporary Tk window.
It cannot validate a particular game's rendering, scaling or overlays.

## Next task

See the [training follow-ups](notes/next-steps.md#before-the-next-training-run)
for the current priorities. The following procedures apply to earlier
diagnostics and their regression checks.

The [Act 1 pilot](README.md#act-1-pilot) is a separate opt-in Windows
diagnostic. Use the restricted worker, not an unprotected game process.
It begins at Neow and stops at death or the first boss result. No boss
rewards, act advance or live input. See [policy and checks](CODE_BIBLE.md#act-1-pilot).
The [dashboard](CODE_BIBLE.md#campaign-training) uses campaign mode with real
weights in bounded, restricted process pools, continuing through Acts 2
and 3 when the policy survives. For host or training changes
run the [matched benchmark](README.md#act-1-performance) and report cold,
warm and full training timings separately. Never lower the speed gate to
mask a miss. Verify cold vs reused trace equality and checkpoint reload.
Do not apply adaptive breeding or fitness to two-room or synthetic
population weights. Test in a separate runs directory. Preserve the active
`act-training.sqlite3` and two-room checkpoints. Verify native boss entry and
outcomes, additional opening choices, nested event combat, menu legality and
summon evidence. Add independent evaluation seeds. Do not score partial
traces.

The separate [frozen campaign](CODE_BIBLE.md#frozen-campaign) can continue
through boss rewards and the next Ancient in Acts 1 and 2 for simulator
evaluation only. Stop at death or the Act 3 boss result. Do not change
the training horizon, checkpoint or selection using these results. Keep
the campaign host pins separate and verify recorded campaign equality
(Act 1 trace equality for older single-act champions).
No live input. The restrictions below describe the older two-room host.

Review the [two-fight results](notes/divine-two-fights.md#measured-runs). Run
`python -B -W error -m tests.check_defeat_probe` for fake .NET 9 events
through the Python scorer. `python -B -W error -m tests.check_linked_build`
compiles a temporary linked host only. Use `tests.test_linked_diagnostic`
for fake requests. The user approved as many isolated simulator sessions
as necessary for the two-fight diagnostic, first rewards and replays.
Use `tests.check_linked` without elevation only in verified OS isolation.
No live input, second rewards or act advance. See the [frozen
network cases](notes/divine-two-fights.md#frozen-neural-decisions) and run
`tests.test_linked_policy` and `tests.test_linked_population` offline.
The [population comparison](notes/divine-two-fights.md#population-comparison)
uses the same isolation boundary. Reproduce individual cells with `--phased`.
The user requested [genetic training](notes/divine-two-fights.md#genetic-training).
The isolated two-room dashboard has a separate population.
Do not overwrite or advance that checkpoint
for tests. Run `tests.test_linked_training`, `tests.test_worker_weights`
and `tests.test_dashboard`; use the read-only checkpoint audit for native
validation. Never select on validation scores or score partial generations.
Next: investigate additional two-room scenarios and their unsupported
cards, powers, intents or menus before widening the seed allowlist.
Keep early deaths
distinct from invalid trials. Do not change the reward to break ties,
treat two-room results as act clears or assume generalization. Keep the existing
combat host restricted. The following
capture backlog remains useful for independent evidence.

1. Expand [the intent reader](src/vision/intent.py) with labeled full frames
   of other attacks, multi-hit, defense, buff, two enemies and obscured icons.
   Start with a failing example. Use supplied screenshots or authorized manual
   play. Include enemy turns, modals and keyboard focus. Hold out separate runs.
2. Test [title recognition](src/vision/titles.py) on another hand, real green
   upgrades, changed costs, unsupported titles and occlusions. The saved
   frames cover only three base names. Keep lookalike rejection tests when
   expanding the catalog. Recheck Cambria and Georgia Bold availability
   if a different Windows machine misses the replay titles.
3. On new samples, verify real low HP and block separately from synthetic
   coverage. Check missed bars and badges, extra detections, incorrect values
   and abstentions separately. Add explicit modal and turn detection before
   considering decisions. Still missing most intent types, targeting and legality.
4. Collect independent opening screens and follow-up card prompts with
   permission. Check all offered identities, legality, deck changes and
   transition into the first battle. The current reader cannot identify
   arbitrary Colorless cards or other opening layouts. Do not assume a
   follow-up is absent just because no reader recognizes it.
5. For actual game data follow the [animation-free plan](notes/plan.md#animation-free-training).
   With authorization, record a complete [Trace](src/training/trace.py)
   from opening through first result. Check exact replay and reject a changed
   decision. Keep scenario metadata separate from policy observations.
   Two simulator seeds repeat, but neither game parity nor completeness of
   the mask is verified. Human actions are transition evidence, not targets.
