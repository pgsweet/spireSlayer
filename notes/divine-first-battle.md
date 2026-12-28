# Divine: first Ironclad battle

This historical check ends before card rewards. It cannot test the effect
of player history on subsequent offers. For current V8 evidence see the
[paired campaigns](plan.md#returning-player-evaluation) and [live audit](plan.md#live-v8-audit).

**Repeatable simulated combat, not game parity.** On installed build
`cc1f9462`, two separate Godot 4.5.1 .NET workers agreed on all 22
observations, state hashes and legal sets, including the terminal state.
Ironclad A0, native starter loadout, `SHRINKER_BEETLE_WEAK`, seed
`SPIRETEST1`, uniform legal sampling with Python 3.13 seed 42: 21 actions,
turn 8 victory, 42 HP left. No reward requests. Trace SHA-256:
`ac1a9510ebc63d83edbed534373192cfffc9d6532e7b5642302cb2cd98c25c20`.
This is a diagnostic path, not a training sample or live win.

## Untrained network checks

Same starter encounter and difficulty, fixed action sampling seed 42.
Each cell below is final HP after a simulated victory, with an identical
replay in a new process. Rows are initial weights, not generations.

| Network initialization | SPIRETEST1 | SPIRETEST2 |
| --- | ---: | ---: |
| 0 | 29 | 28 |
| 1 | 53 | 60 |
| 2 | 32 | 35 |
| 3 | 45 | 22 |
| 4 | 13 | 33 |

These 10 cases plus their 10 repeats took 44.553 seconds from worker
launch through shutdown, excluding the initial fingerprint checks. That
is about 0.45 battles/s serially, **not** steady-state engine throughput.
Changing only the action sampling seed to 0 for network 0 gave two more
wins at 20 HP, also replayed. The separate End Turn-only loss control
reached 0 HP on turn 9 on both seeds and both repeats. The control never
supplies examples, policy behavior or fitness. No weights changed.

All networks tied under win-only scoring in this small sample. Replays are
not additional independent trials. Before any training, test more diverse
first battles under common conditions. Do not use HP to break ties.

## Separate combat build

Keep the [catalog checkout](../README.md#headless-catalog-check) unchanged.
Export only the required source projects from the pinned Git revision. Use
a fresh directory and stop on errors. The portable Godot and NuGet source
in the catalog instructions also apply here. From the project root:

```powershell
git -C runs/vendor/divine-sts2 archive --format=zip --output=../../divine-core.zip 7cb715916fc9abfb0281c0adf4939c74468e05a4 LICENSE NOTICE.md .gitattributes global.json Directory.Build.props src/Sts2.NativeSim.Core src/Sts2.NativeSim.GodotHost src/Sts2.NativeSim.Protocol
Expand-Archive runs/divine-core.zip -DestinationPath runs/divine-combat
git -C runs/divine-combat init -q
git -C runs/divine-combat apply ../../patches/divine-startup.patch
git -C runs/divine-combat apply ../../patches/divine-battle.patch
dotnet build runs/divine-combat/src/Sts2.NativeSim.GodotHost/Sts2.NativeSim.GodotHost.csproj -c Debug -m:1
```

Only with permission for the simulator test and repeat, use a trusted
fresh build in OS isolation preventing changes to real saves and the game
installation. The flag acknowledges this prerequisite; it does not enforce
isolation. Temporary profile paths alone are not a sandbox. Hash checks
cover the DLL, PCK, engine and two patched sources, not every dependency
or compiled binary. Never elevate the worker or use the full-app bridge.

```powershell
python -B -W error -m tests.check_divine_battle --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"
```

Each invocation starts **two** workers (one trial, one repeat). Default:
uniform legal sampling, `SPIRETEST1`. Options: `--seed SPIRETEST2` for the
second game seed, `--network 0` through `--network 9` for fresh untrained
weights, `--draw-seed 0` to vary action draws independently of weights.
Use `--loss-check` instead of `--network` for the negative control only.
Count workers against the current permission limit. Do not rerun without
authorization or automatically retry failures.

The [battle patch](../patches/divine-battle.patch) initializes serialization
metadata, uses native combat setup and turn hooks, and suppresses the
shuffle visual only. The test host accepts hello, one scenario reset,
combat steps and close. Never use its snapshot restore or run mode.
The [probe](../tests/check_divine_battle.py) stops on unexpected prompts,
invalid targets, disagreement, timeout or first terminal result. It compares
the replay before each action. No raw traces or game files belong in Git.

## Offline audit (PowerShell 7, from the repo root)

```powershell
pwsh -NoProfile -File tests/check_divine_combat.ps1 -Dll "D:\Steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64\sts2.dll"
```

1. Startup-only build: **KNOWN INCOMPATIBLE** (exit 1). This audit checks
   the original expectations, not the combat patch. Other builds, unexpected
   signatures or unreadable inputs return **UNKNOWN** (exit 2). Neither permits play.
   In patched `Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs:466`,
   `Construct` writes `CombatManager._state` (absent) and `IsInProgress`
   (getter only). Expect `ReflectionTools.Set` to fail if reached. The same
   writes recur at 618-619 (End Turn) and 3089-3090 (snapshot restore).
   At 622, `SwitchFromPlayerToEnemySide` takes `CombatTurnState`, not the
   supplied `Func<Task>`. Block stepping and restore pending separate checks.
2. DLL inspection shows
   `SetUpCombat(CombatState)` creates `_turnState`, resets and populates
   players, starts the card DB and registers creatures. Compare Divine
   lines 467-468, 502-503 and 576-577 to avoid double setup or shuffling.
   `StartCombatInternal` sets the turn state's active flag. Verify exactly
   one initialization and opening draw; a field rename is insufficient.

## Remaining evidence

3. With separate permission, broaden the encounter sample. Check native
   turn order and legal completeness against independent evidence. This
   patch manually coordinates turns, not the game's full async event loop.
   `first` means first catalog entry; `run_reset` bypasses the opener.
4. Obtain independent encounter, loadout and legal-action evidence first.
   `Validate` (2052) forbids a supplied hand with character starting loadout.
   `Construct` (478) moves explicit hand IDs; forcing a hand tests only
   reconstruction, not seeded parity. Never fill unknowns from the deck.
5. This scenario is not the saved fight. Its first intent is `DebuffStrong`,
   unsupported by the training reader. For a separate matching scenario
   compare v2 `Play` against `tests/ironclad-01.json`: turn 1, HP 80/80,
   energy 3/3, one enemy 39/39, attack 8 plus debuff, ordered hand/costs
   and pile counts. Check every legal card by net ID, instance and target,
   plus End Turn. Stop on any discrepancy or unknown. A match is not a win;
   battle verification still needs an authorized trace through the first
   confirmed result, stopping before rewards.
