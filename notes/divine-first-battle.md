# Divine: first Ironclad battle

**Stop before reset.** Divine `7cb7159` with the startup patch passed only
`hello/catalog/close`. Static inspection of the installed `cc1f9462` DLL
(SHA-256 matches `tests/check_divine_catalog.py`) found a combat blocker.
No host or game was run for this review.

## Offline audit (PowerShell 7, from the repo root)

```powershell
pwsh -NoProfile -File tests/check_divine_combat.ps1 -Dll "D:\Steam\steamapps\common\Slay the Spire 2\data_sts2_windows_x86_64\sts2.dll"
```

1. Local result: **KNOWN INCOMPATIBLE** (exit 1). Other builds, unexpected
   signatures or unreadable inputs return **UNKNOWN** (exit 2). Neither permits play.
   In patched `Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs:466`,
   `Construct` writes `CombatManager._state` (absent) and `IsInProgress`
   (getter only). Expect `ReflectionTools.Set` to fail if reached. The same
   writes recur at 618-619 (End Turn) and 3089-3090 (snapshot restore).
   At 622, `SwitchFromPlayerToEnemySide` takes `CombatTurnState`, not the
   supplied `Func<Task>`. Block stepping and restore pending separate checks.
2. Next: trace native setup before proposing a patch. DLL IL shows
   `SetUpCombat(CombatState)` creates `_turnState`, resets and populates
   players, starts the card DB and registers creatures. Compare Divine
   lines 467-468, 502-503 and 576-577 to avoid double setup or shuffling.
   `StartCombatInternal` sets the turn state's active flag. Verify exactly
   one initialization and opening draw; a field rename is insufficient.

## Later: one decision only, with explicit authorization

3. Require a reviewed compatible build and OS isolation denying real save
   access. Keep the catalog probe and training pins unchanged. Use a separate
   headless Godot probe: `hello`, one combat `reset`, inspect, `close`. No step.
   Use Ironclad A0 and a verified encounter ID: `first` means first catalog
   entry (457); `run_reset` starts at the map (184), bypassing the opener.
4. Obtain independent encounter, loadout and legal-action evidence first.
   `Validate` (2052) forbids a supplied hand with character starting loadout.
   `Construct` (478) moves explicit hand IDs; forcing a hand tests only
   reconstruction, not seeded parity. Never fill unknowns from the deck.
5. Compare v2 `Play` against `tests/ironclad-01.json`: turn 1, HP 80/80,
   energy 3/3, one enemy 39/39, attack 8 plus debuff, ordered hand/costs
   and pile counts. Check every legal card by net ID, instance and target,
   plus End Turn. Stop on any discrepancy or unknown. A match is not a win;
   battle verification still needs an authorized trace through the first
   confirmed result, stopping before rewards.
