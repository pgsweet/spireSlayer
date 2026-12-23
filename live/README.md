# Spire Observer combat pilot

With Steam open and the game closed, use [Live Play](http://127.0.0.1:8766/#live)
on the game PC. Pick a champion from the current run and click **Launch game**.
Keep the dashboard server running for the whole session. The phone view is
for browsing only. Alternatively run [Play.cmd](Play.cmd) and keep the
companion running. Use a separate test profile and choose solo Ironclad
on Standard, Ascension 0. Enter a fight yourself. Each fight starts paused.

| Key | Effect |
| --- | --- |
| F8 | Start or pause combat autoplay |
| F7 | Shorten the current preview by 0.25 seconds |
| F9 | Lengthen the current preview by 0.25 seconds |

The delay starts at 1.50 seconds, ranges from 0.25 to 5 seconds and lasts
for this game session. Animation and model time are additional. The panel
shows the upcoming move and four recent completed actions, newest first.
Pausing cancels a pending preview. An already submitted action can finish.
Switching away from the game or pressing Escape pauses autoplay.

The model may play cards, use or discard potions, and end turns. Pause
before taking over. Handle menus, card selection prompts, rewards and routes
yourself. A blocked combat can resume after a prompt closes if AUTO is on.
For unsupported decisions or a missing model, continue manually.

Species campaigns default to the best generation champion by act clears
per map, then fitness per map. The standalone launcher keeps the latest
default for earlier formats. To select a retained champion, use the project
interpreter with `-m live.play --generation 417` from the repository root. The companion
samples the policy's legal move probabilities. Training and checkpoint
writes are disabled in this process.

## Install and check

Build from the repository root with .NET 9 and STS2_GAME_ROOT pointing to
the installed game directory. The build only reads the local assemblies.

```powershell
dotnet build live/SpireObserver.csproj -c Release
.\.venv\Scripts\python.exe -B -W error -m unittest live.test_observer live.test_advisor -v
```

With the game closed, install SpireObserver.dll and SpireObserver.json
from live/bin/Release/net9.0 into mods/SpireObserver under the game root.
The launcher checks the v0.111.1 assembly and uses the local Steam path in
play.py. The manifest marks the mod as affecting gameplay. A normal Steam
launch leaves the pilot dormant but the game still sees the mod. To remove
it, move this mod folder outside mods while the game is closed.

## Diagnostic data

If loaded, the mod only subscribes when the game process inherits
SPIRE_OBSERVER=1. On a single-player player-turn start it replaces
%LOCALAPPDATA%\SpireSlayer\observer\turn-<pid>.json. Read the last
event with `python live/read_turn.py <pid>`. Files persist after exit.
Check session, sequence and capture time for stale data or reused PIDs.

The turn-start record is diagnostic only. The launcher also sets SPIRE_PILOT
to a unique local session directory name. The mod writes request.json there
with a fresh ID and a complete supported decision. The companion atomically
replaces reply.json with the selected action ID or an error. A changed
snapshot or a pause invalidates the request. The game can only execute a
delegate rebuilt from the current legal action set. Session files normally
disappear on game exit. Interrupted sessions may leave local observations.
