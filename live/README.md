# Spire Observer prototype

Build from the repository root with .NET 9 and STS2_GAME_ROOT pointing to
the installed game directory. The build only reads the local assemblies.

```powershell
dotnet build live/SpireObserver.csproj -c Release
.\.venv\Scripts\python.exe -B -W error live/test_observer.py -v
```

The candidate pair is SpireObserver.dll and SpireObserver.json in
live/bin/Release/net9.0. No installation or launch occurs. Loading the
mod in a separate test profile and verifying event timing remain untested.
No trainer or dashboard code references this project.

If loaded, the mod only subscribes when the game process inherits
SPIRE_OBSERVER=1. On a single-player player-turn start it replaces
%LOCALAPPDATA%\SpireSlayer\observer\turn-<pid>.json. Read the last
event with `python live/read_turn.py <pid>`. Files persist after exit.
Check session, sequence and capture time for stale data or reused PIDs.

The record describes the instant the event fired. Hand order and enemy
order are internal enumeration order. They provide no key or target
mapping. There is no legal action set, model inference or input channel.
Before expanding coverage, verify the loader, manager lifecycle, hand
after drawing and visible values against a separately authorized test run.
