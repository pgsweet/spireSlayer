# Spire Observer campaign pilot

With Steam open and the game closed, use [Live Play](http://127.0.0.1:8766/#live)
on the game PC. Choose **PPO V8** or **PPO V10**, depending on the
active learner. Select its latest save or an earlier evaluated update.
V9 uses the V8 policy format. V10 uses the same observer and legal commands.
Choose **Campaign** for the current run's top champions. Click **Launch game**.
Keep the dashboard server running for the whole session. The phone view is
for browsing only. Use a separate test profile and choose solo Ironclad
on Standard, Ascension 0. Start the run yourself. Press F8 at the opening
map or Neow dialogue. The pilot starts paused for each run and stays on
between rooms until paused.

| Key | Effect |
| --- | --- |
| F8 | Start or pause campaign autoplay |
| F7 | Shorten the current preview by 0.25 seconds |
| F9 | Lengthen the current preview by 0.25 seconds |

The delay starts at 1.50 seconds, ranges from 0.25 to 5 seconds and lasts
for this game session. Animation and model time are additional. The panel
shows the upcoming move and four recent actions, newest first.
Pausing cancels a pending preview. An already submitted action can finish.
Switching away from the game or pressing Escape pauses autoplay.
Observer 0.8.1 catches short key taps that begin and end between frames.
Key repeats are ignored. Focus loss and Escape cancel any queued start.

The same frozen policy selects event options (including Neow), map routes,
supported reward and card offers, treasure, rest actions, shop purchases,
combat cards and potions. Forced navigation such as advancing dialogue and
confirming an already chosen card uses the same preview delay. A skipped
room reward can remain visible until the model proceeds.

Observer 0.9.0 opens ordinary card rewards before skipping or leaving them.
The policy already sees every offered card and upgrade in the reward menu.
The picker shows the cards for at least one second before using the native
Skip button. This does not sample a second decision. The pilot pauses if
backing out could consume a linked reward or if the offer changes.

For shop removals and transformations that require one card, the pilot
can scroll a large deck to the exact copy chosen from the full offer.
At Crystal Sphere it chooses a divination size and a covered cell for
each reveal. It cannot see items under the fog. While Test Subject is
down, the game must confirm a revival before the pilot can continue with
legal actions including End Turn. No action is forced by the boss name.
These changes have offline coverage and still need live verification.

Observer 0.9.1 lets the pilot continue after Armaments moves an upgraded
card to the end of the displayed hand. If it still waits, the HUD shows
whether the card count differs, a card is busy or the copies differ.
Droplet of Precognition can use the draw picker when all eligible cards
are visible. The pilot retries a locked model request for up to one second
while the offer stays the same. A persistent lock pauses play.

Observer 0.9.2 can also scroll a large combat draw, discard or exhaust
picker. It verifies the entire set of eligible cards, uses the order in
the picker and checks the exact copy again before selecting it. A changed
selection, uncertain grid or unsupported selection limit still blocks play.
If the pilot waits at least 2.5 seconds for hand, potion or combat controls,
the game log records one `prolonged wait` line with energy and control counts.
This diagnostic works without a decision audit.

Pause with F8 before taking over. The pilot waits on unrecognized screens
and can resume as soon as a supported screen returns. Version 0.4.0 handles
simple hand selections such as exhaust, plus upgrade prompts. It verifies
the native prompt, eligible cards and exact selected copies before confirming.
Treasure choices require the visible holders to match the game's active
relic vote. Special event boards, modified map paths, incomplete grids and
partially completed manual selections may need manual input. Unconfirmed
actions time out and pause the pilot.

Observer 0.8.0 also handles generated card choices such as Skill Potion,
simple combat grids and discard or exhaust pile selections. The same
policy picks from the current offer, including an optional skip or finish
when available. It checks the top screen, pending task, exact card copies
and visible controls before dispatch. A changed offer, a covered or
incomplete grid, or an unexpected manual selection stops the preview.
The pilot waits for the original card or potion to finish before resuming
turn actions. Route previews now include a single boss at row 17 in
Acts 2 and 3.

The [live V8 audit](../notes/plan.md#live-v8-audit) covered an introductory
game and 13 ordinary random games through defeat. Observer 0.8.1 handled
the prompt after Neow's Fury and consecutive Precarious Shears removals.
Skill Potion, Attack Potion, Headbutt and partially completed selections
still need individual live checks. The test profile had no Standard seed
field and Custom was locked. No same-seed comparison with the simulator
or live Act 3 win was established.

For standalone PPO play with Observer 0.6.0, 0.7.0, 0.8.0, 0.8.1, 0.9.0, 0.9.1 or 0.9.2, run
` .\.venv\Scripts\python.exe -B -m live.play --ppo ` from the repository root.
Use `--ppo UPDATE` to pin a retained update in the active run. Add `--plan-route` or
`--audit` for the optional features below. Keep the companion running.

[Play.cmd](Play.cmd) still launches a Campaign champion.
Selective campaigns default to the best 20-map qualifier by mean fitness,
then act clears. Earlier species runs use their saved rankings. The standalone launcher keeps the latest
default for earlier formats. To select a retained champion, use the project
interpreter with `-m live.play --generation 417` from the repository root. The companion
samples the policy's legal move probabilities. Training and checkpoint
writes are disabled in this process.

## Plan a route before combat

[PlayWithAudit.cmd](PlayWithAudit.cmd) turns on route planning and local
logging. To plan without logging, launch with
` .\.venv\Scripts\python.exe -B -m live.play --plan-route `.
Dashboard launches plan and draw the route for both PPO and Campaign
without enabling decision logging. Play.cmd still samples one room at a time.

With **Observer 0.5.0** the plan appears directly on the map. Gold marks
the next room and its connecting line. Turquoise follows the remaining
route to the boss. Press **F8 during the preview** to pause and scroll
through the route without taking the move. Press F8 again to resume.
The overlay follows the room icons and hides when using the game's
drawing tools. It leaves your own marks alone. A different path, map
or act invalidates the old guide. Opening the map in combat can show
the last plan until the next map decision updates it.

The first map after each Ancient triggers a route through the boss before
the first room is entered. The map preview shows the next move and a
second line of planned columns, numbered 1–7 from left to right. The first
number is the next room. This text preview also works with 0.4.0.
The companion console lists room names.
Starting midway through an act plans from the current location.

The frozen network makes every choice. It projects the visible paths with
current HP, deck, gold, relics and potions held constant. Unknown rooms
stay unknown. Every new map stop scores the remaining path again using
the actual visited rooms and current inventory. A repeated preview keeps
the same plan. The same random draw per row lets a health change affect
a fork without rerolling unrelated choices. A changed map or different
path starts a new plan. When a forecast changes on the same map,
**Replanned** shows current HP and the number of Elite spaces visited
this act. The network sees their map positions and visited flags.
Specific elite encounter names are unavailable. The pilot checks the
actual controls before every move. No future clicks are queued.

This gives a preview and a consistent route. It cannot predict fight
results or compare the survival chances of alternative paths. Planning
uses its own random stream and does not change training or checkpoints.

## Inspect a frozen model offline

From the repository root, run
` .\.venv\Scripts\python.exe -B -m live.reward_probe --generation 472 `
against a checkpoint retaining that generation. The report includes the
run, model, weights digest, example inventory and probabilities for each
legal action. It also rotates the same three cards through all six orders,
with gold available and with gold marked resolved. Inventory stays fixed.
Slot means include the probability mass assigned to non-card actions in
the denominator. This reads the checkpoint without sampling moves,
starting the game or running a simulator. See the
[measured example](../notes/plan.md#campaign-playtest-follow-up).

## Visible decision context

Observer 0.7.0 supplies the displayed gold amount, upgrade counts on
offered cards, and the next connected map symbols at rewards and rest
sites. Question marks stay unknown. PPO V6 through V10 use these fields when
available. Observer 0.6.0 still works with PPO. The extra fields are
unknown on that build and in older recordings. Earlier models ignore them.

Observer 0.6.0 adds the card picker's operation to supported prompts. A
v4 champion can distinguish gaining, removing, upgrading, transforming
and enchanting cards where the game identifies the operation. Ambiguous
prompts and older recordings use unknown. The launcher still accepts
0.5.0 and earlier supported builds. Older champions ignore this field.

## Install and check

Build from the repository root with .NET 9 and STS2_GAME_ROOT pointing to
the installed game directory. The build only reads the local assemblies.

```powershell
dotnet build live/SpireObserver.csproj -c Release
.\.venv\Scripts\python.exe -B -W error -m unittest live.test_observer live.test_advisor live.test_campaign_frames live.test_launch live.test_audit live.test_reward_probe live.test_routes -v
```

With the Godot 4.5.1 .NET Windows distribution unpacked under
`runs/Godot_v4.5.1-stable_mono_win64`, run
`.\.venv\Scripts\python.exe -B -W error -m tests.check_route_ink`
to verify hotkeys and ring placement at four scales in a standalone scene. It uses
synthetic controls and loads no game code.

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

### Optional decision log

For a supervised V8 test with Observer 0.9.2, run this from the repository
root. It **starts the game** with the latest PPO update. Use the separate
test profile and the controls above.

```powershell
.\.venv\Scripts\python.exe -B -m live.play --ppo --audit --plan-route
```

For the audited baseline, use `--ppo 1976` while run `3322684396578780`
is active and that update is still available. Check the run ID first.
[PlayWithAudit.cmd](PlayWithAudit.cmd) omits `--ppo` and launches a
Campaign champion. Omit `--plan-route` to audit per-room sampling.
Dashboard launches leave logging off.

The launcher prints a local JSONL path under
`%LOCALAPPDATA%\SpireSlayer\observer`. It contains model identifiers,
full supported decision frames, offers, accepted previews, dispatches,
navigation and pauses. The file stays on this PC after exit. Keep it
private and delete it when finished. To review a saved session offline,
substitute the printed path below.

```powershell
.\.venv\Scripts\python.exe -B -m live.audit "C:\path\to\session.jsonl"
```

Compare `offers`, `preview`, `dispatched` and `next_change`. For maps,
`map_preview` preserves the displayed label including any planned columns.
Version 0.5.0 also records the remaining `route` as map coordinates.
In the file, columns start at zero and rows start at one. A preview
can be cancelled. A dispatch means the local handler returned, which
can include recording a skip or opening a card picker. Confirmations
appear under `navigation`. Observer 0.8.0 logs a `waiting_prompt` once
when a screen lacks usable controls for at least a second. The offline
reader groups these screen names under `waiting_prompts` on the preceding
decision. A wait may be an animation or a screen needing intervention.
Inventory changes are measured at the next
model request, can include other effects and never span a logged pause.
Inspect the game separately to verify what actually happened.
