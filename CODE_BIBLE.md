# Spire Slayer Code Bible

Spire Slayer is building a neural player for single-player Slay the Spire 2.
The current objective is **Ironclad, Standard, opening choice through the
Act 3 boss**. See [current status](notes/handoff.md). The original
first-fight diagnostic still stops before rewards; it cannot run an act.

**Campaign training uses the isolated simulator. Live capture is read-only.**

For the V8 training decision see the [handoff](notes/handoff.md#start-here).
The [live audit](notes/plan.md#live-v8-audit) checked encoding, legal masks,
action mappings and selected effects. Full same-seed parity remains open.

The separate opt-in [Spire Observer campaign pilot](live/README.md) keeps
turn-start diagnostics independent of native execution. CombatSession handles
game-thread polling and action completion. [PilotKeys](live/PilotKeys.cs)
collects F7/F8/F9, Escape and focus loss between frames. CombatSession
consumes them once per frame and discards starts when the run changes.
Run `tests.check_route_ink` for standalone Godot key checks. CombatGate checks
screen and queue readiness. CombatProjection pairs legal action IDs with
current native callbacks. Pilot checks stable frames, reply identity and
the preview timer before dispatch. The local live.play companion uses
live.advisor to read a frozen champion and encode decisions with the
campaign policy. The advisor and campaign encoder share `act_one._pilot_view`
to identify Ironclad alongside friendly creatures. Ambiguous ownership,
conflicting inventory and unsupported ally targets still stop the decision.
RoomPilot dispatches active screens. MapProjection and
EventMenu supply explicit legal actions. CampaignProjection.Menu binds
ordered native controls to the training builders via build_menu and
command_ids. Never send callbacks or accept an arbitrary command from Python.
Feedback for menu actions comes from a changed decision, while combat uses
the executor. HandPilot can serve a pending action's own simple selection
or upgrade task while the executor waits. It verifies native card references
and uses CardMenu for ordered picks. TreasureMenu binds the active vote to
the visible holders and gates Proceed on completed voting and animation.
Test with live.test_observer, live.test_campaign_frames, live.test_launch
and live.test_advisor.

Observer 0.9.0 adds four live checks. RewardPilot uses RewardReview to
revalidate each ordinary offer before Skip and the entire menu before a
deferred Proceed. Pilot enforces a one-second minimum on that Skip preview.
CardPilot binds mandatory one-card deck selections to the full native list,
scrolls when needed and rechecks task, ordered copies and current holder.
CrystalSpherePilot and CrystalSphereMenu bind the visible fog grid to
the canonical event commands and wait for the selected cell to clear.
CombatProjection sets `reviving` only for a confirmed Test Subject
revival in the Act 3 boss room. Keep this exception aligned with the
campaign host and `act_one._combat`. Zero HP alone never qualifies.

In Observer 0.9.1, CombatGate uses HandGate to match every ready holder
to a unique native hand card by reference. Armaments can change holder
order. CombatProjection keeps pile order and plays the captured instance.
Pilot retries a failed request write or
rename for up to one second while the frame remains stable. A pause or
changed offer cancels publication. The reply timeout starts after success.

In 0.9.2, CardMenu.PileOffer checks the full filtered draw, discard or
exhaust pile against the scrollable grid in picker order. CardPilot.GridWindow
and CardMenu.GridPrompt bind task, copy, upgrade and selection limits across
scrolling. HandGate.WaitTimer triggers a controls diagnostic once after
2.5 seconds without altering the decision or the legal mask.

Standalone `live.play --audit` creates a local session header. Pilot
appends request frames, previews, returned dispatches, navigation and
pauses. [live.audit](live/audit.py) reuses live.advisor.decode for the
legal mask and command labels. It compares snapshots up to the next
request or pause. The log never supplies input. Test with live.test_audit
and the compiled duplicate-card fixture in live.test_campaign_frames.

Dashboard Live Play enables [RoutePlanner](live/routes.py) for both
PPO and Campaign, as does standalone `live.play --plan-route`. Each
planner belongs to one frozen session. It validates the real map through
live.advisor.decode, then encodes projected map choices one row at a
time through the same act_policy encoder and sampler. Only map history,
floor and legal destinations advance. A private draw per row keeps
replanning stable after inventory changes. Each new visited prefix
triggers a full projection. Only an unchanged preview can reuse it.
The revised route label counts visited Elite map nodes for display.
Bind the next coordinate
against each newly validated menu. All later coordinates are display
data only. No changes to simulator sampling or stored weights.
Test with live.test_routes, live.test_launch and tests.test_act_map.

Planned replies have an optional `route` array of zero-based columns
and one-based rows. Observer 0.5.0 binds it to a checked preview in
[RouteGuide](live/RouteGuide.cs). The first destination must match the
current command. Successive edges must lead to the mapped boss. While
the map is open, MapPilot rechecks act, layout and visited prefix and
resolves node centers in the native points container. [RouteInk](live/RouteInk.cs)
draws on a non-interactive Node2D behind the icons. It transforms the
normal button's local pivot (the native circle anchor) or the Ancient
and boss button's center into that shared parent. The optional Godot
check is `tests.check_route_ink`. F8 cancels dispatch while retaining the display.
The audit reader checks the preview against the recorded graph. See
live.test_campaign_frames, live.test_routes and live/checks/MapTests.cs.

[live.reward_probe](live/reward_probe.py) calls the frozen advisor on
synthetic reward, choice and combat frames. It checks the command set
and probability mass, then groups all six orders of the same three-card
offer by position and identity. See live.test_reward_probe.

The offline [assessment comparison](src/assessment_baseline.py) verifies
each policy hash against the champion or its eviction receipt, rechecks the
winning slot from archived cases, and validates rows with measurements.
Group by Act host and intersect valid maps within the last common generation.
Keep these reports outside selection. Test with tests.test_assessment_baseline.

The [paired curriculum pilot](tests/check_curriculum.py) uses
[paired_block](src/training/curriculum.py) on ten verified training
matrices. Both arms start from the same offspring in memory. Campaign
hosts select one parent per arm on all training maps. Only after selection
does a separate Act 1 host evaluate the frozen pair. No dashboard writes.
See tests.test_curriculum and tests.test_curriculum_experiment.

```text
Visible window or saved PNG -> Frame -> vision -> text / JSON / annotated PNG

Dashboard -> ActTraining -> restricted Divine workers -> verified campaign results
                 ^                                            |
                 +-- SQLite checkpoint <- breed on full batch-+

Synthetic trials -> FirstBattle -> NeuralPolicy -> sampled choices
       ^                                               |
       +---- next generation <- complete outcomes <-----+
```

The simulator supplies legal actions, transitions and outcome evidence.
The live screenshot reader does not provide those guarantees. A screenshot
cannot tell us what would have happened after a different choice. Do not
connect policy output to keyboard or mouse input. Leave the active run alone.

## Start here

| Question | Source of truth |
| --- | --- |
| What am I allowed to do? | [AGENTS.md](AGENTS.md): permissions, Git workflow and handoff |
| How do I run it? | [README.md](README.md): Windows setup, CLI and examples |
| What has been demonstrated? | [notes/plan.md](notes/plan.md): evidence, gaps and backlog |
| Where should I edit? | [Change map](#change-map) below, then the named source and tests |

From the repository root, check `git status --short --branch` and
`rg --files src tests`. This guide describes the working tree with
`src/vision`, `src/training` and `tests`. If those are missing, verify the
checkout with the user before rebuilding anything. By contrast, missing
`runs/` images are expected on a fresh checkout: they are private local data.

## Change map

Paths in the middle column are relative to `src/`. Test names are modules
under `tests/`. Start at the first point where the observed value is wrong.

| Task or symptom | Read or change | Focused tests |
| --- | --- | --- |
| Wrong crop, monitor or desktop origin | `capture/window.py`, `capture/screen_capture.py`, `capture/frame.py` | `test_capture`; opt-in `live_window` |
| Replay order, JSON, output files or errors | `main.py`: `main`, `replay`, `inspect_frame`, `combat_record`, `save_png` | `test_cli` |
| Missed HUD, HP bars, digits or energy | `vision/combat.py`, `vision/numbers.py` | `test_combat` |
| Wrong enemy marker, owner or damage | `vision/intent.py`, `vision/numbers.py` | `test_intent`, `test_combat` |
| Missing card, cost, slot or title | `vision/hand.py`, `vision/titles.py` | `test_combat`, `test_titles` |
| Printed card rules or identity | `knowledge/cards.py`: `TITLES`, `lookup`, `CATALOG_BUILD` | `test_cards`, `test_cli`, `test_observations` |
| Opening offers or their order | `knowledge/offers.py`, `vision/opener.py` | `test_opener`, `test_cli` |
| Combat input or missing-value encoding | `training/observations.py` | `test_observations`, `test_cli` |
| Prompt sequence, legal masks or End Turn | `training/first_battle.py` | `test_first_battle` |
| Network probabilities, cloning or gradients | `training/policy.py`, `training/smoke.py` | `test_policy`, `test_training` |
| Fitness, mutation or trial design | `training/rewards.py`, `training/evolution.py`, `training/evolution_smoke.py` | `test_act_fitness`, `test_evolution`, `test_first_battle` |
| Live synthetic metrics, HTTP and saved run history | `dashboard.py`, `web/`, `training/evolution_smoke.py` | `test_dashboard`, `test_telemetry` |
| Model storage or deterministic resume | `training/checkpoint.py`, `training/storage.py`, `training/evolution_smoke.py` | `test_checkpoint`, `test_resume` |
| Decision evidence, continuity and replay | `training/trace.py`, `training/storage.py` | `test_trace` |
| Divine build pins and native observation mapping | `training/divine.py` | `test_divine`; opt-in `check_divine` |
| Isolated combat repeatability | [battle notes](notes/divine-first-battle.md), `tests/check_divine_battle.py` | `test_divine_battle` |
| Offline Act 1 boss result | `training/act_one.py` | `test_act_one` |
| Post-fight reward and map menus | `training/room_choices.py` | `test_room_choices` |
| Linked fights and enemy evidence | `training/two_fights.py`, `tools/defeat-probe/` | `test_two_fights`, opt-in `check_defeat_probe` |
| Frozen linked neural decisions | `training/linked_policy.py` | `test_linked_policy`, opt-in `check_linked --network 0` |
| Frozen population comparison | `tests/check_linked_population.py` | `test_linked_population`, opt-in `check_linked_population` |
| Two-room genetic training | `linked_training.py`, `linked_cases.py`, `benchmark_worker.py` | `test_linked_training`, `test_worker_weights`, opt-in `check_linked_training` |
| Linked host and diagnostic requests | `patches/divine-linked.patch`, `tests/linked_diagnostic.py` | `test_linked_diagnostic`, build-only `check_linked_build`, native `check_linked` |

## Dashboard contract

[Local dashboard](README.md#training-dashboard) serves a fixed asset list
and JSON. `GET /api/runs` returns newest-first summaries and model config.
`GET /api/runs/{id}` adds generation history and fixed evaluation rates.
Only a same-origin JSON `POST /api/runs` with integer `seed` and `generations`
starts synthetic work. Keep it loopback-only. No arbitrary paths or game RPC.
Every CLI launch enables the [phone route](README.md#phone-access) through
Tailscale Serve on the same port. Require the MagicDNS hostname and device
owner's login at startup. Check both against forwarded requests and enforce
exact POST origins. Configure Serve separately and keep the backend on
loopback because the proxy supplies trusted identity headers.

The optional [simulator server](README.md#simulator-benchmark) adds a separate
`/api/benchmarks` collection (GET latest, GET /{id}, POST {} to start,
POST /{id}/cancel with {}). User input never sets worker parameters. The
dashboard and benchmark share a lock and job slot, not histories or fitness.
`src/benchmark.py` atomically saves validated per-cell results to
`runs/simulator-dashboard/benchmark-{id}.json`. Only a complete matrix with
opening fingerprints may finish. Stale running records become interrupted.
The UI in `src/web/benchmark.js` polls these records and exports a snapshot.

`src/benchmark_worker.py` builds the pinned host once per server. Each batch
checks the source, build digest and runtime pins, then splits 200 cells
across four new workers. Each owns a temporary profile labeled for
low-integrity writes. Each Python child lowers and checks its own token
and verifies directory access before
starting any game code. It must be denied file creation in the game root,
real AppData SlayTheSpire2 folder and runs root. Missing folders or failed
checks abort. This uses [Windows mandatory integrity control](https://learn.microsoft.com/en-us/windows/win32/secauthz/mandatory-integrity-control)
for write restrictions, not network isolation or a guarantee against malicious
code. Keep source and runtime pins. Only bounded JSON results cross stdout;
closing stdin signals cancellation. CLI diagnostics still require independent
OS isolation. Never start an unrestricted fallback.

`run_experiment(report=...)` emits one record after each successful breeding
step and optional checkpoint. Generation N describes the trials used to
produce population N, not a fresh evaluation of its offspring. Each binary
string in `outcomes` is one policy in original row order. The chart uses
joint hits only; `opening` is diagnostic. The callback receives no weights or
random generators. Default seed 42 keeps the old checkpoint identity.
Snapshots are atomic, capped, validated against `model_config()` on load,
and separate from checkpoints. Plan a history migration before changing
the schema, network layout or experiment settings.

## Trace one observation

1. **Acquire one sample.** The CLI uses the exact foreground window title.
   `ScreenCapture.capture()` measures inside the MSS DPI context and rejects
   a changed window after grabbing. `get_image()` and `get_frame()` each
   take a new sample. Use `frame.to_image()` for RGB from the same BGR pixels.
   Offline, `replay()` loads PNGs in filename order via `Frame.from_png()`.
2. **Read evidence.** `inspect_frame()` calls `detect_combat(frame.bgr,
   titles=TITLES)`. Omitting the vocabulary disables title matching. If
   combat detection abstains, the CLI tries `read_offers`. A frame can
   produce combat, offers, or neither. It cannot establish whose turn it is.
3. **Export.** `--json` emits one object per frame with `catalog_build`,
   `combat` and `offers`. The build identifies the printed reference, not a
   detected game version. `--debug-dir` draws on a separate RGB image.
   Annotations use combat hints only: a recognized event can still have
   an "Unknown" preview. Check its JSON before debugging the offer reader.
4. **Encode offline.** Pass the whole decoded JSON object to
   `encode_observation`, not the inner combat object. JSON decoding matters:
   HP and energy pairs must be lists, while raw detector hints use tuples.
   Noncombat records are rejected here. An opening record goes to
   `FirstBattle.offer` only when the caller also has a verified legal mask.

**Example: two copies of Bash.** Suppose both titles match, one cost badge
reads zero and the other is unreadable. Both entries get the same printed
definition. Their `displayed_cost` values are `0` and `null`. The first three
values of their encoded rows are `[1, 1, 0]` and `[1, 0, 0]` respectively
(present, cost known, scaled cost). Neither uses the printed cost. A missed
badge may produce no entry at all. Never fill the gap from the starter deck.

### Invariants across modules

- **Geometry:** index NumPy pixels as `bgr[y, x]`; `Frame.size` is
  `(width, height)`. Image boxes exclude right and bottom. Only
  `Frame.screen_point` maps to desktop coordinates using the actual capture
  origin after clipping. Replays have no mapping or original game clock.
- **Enemy identity:** `enemy_bars[i]`, `enemy_hp[i]` and `enemy_intents[i]`
  refer to the same visible enemy in one frame. Never sort them independently.
  A missing attack marker is not proof of safety. Displayed damage is not
  predicted HP loss. A missing bar is not proof of a kill.
- **Card identity:** preserve left-to-right order and duplicate cards. A
  printed rule, observed digit, keyboard slot and zero-based policy action
  are different things. None identifies a persistent card across frames.
- **Learning:** use visible facts, never seed, filename, future draws, labels,
  printed effect breakdowns or tactical advice. The environment enforces
  legality. The network learns preferences. Do not remove legal moves because
  they look poor, reward individual tactics or imitate recorded human choices.

## Trace one episode

Create one `FirstBattle` per scenario. It wraps one `NeuralPolicy` and a
sampling RNG. The **caller** must confirm the current prompt, supply every
legal flag, apply the sampled choice, and obtain fresh state. If that cannot
be done, stop outside the policy. A valid vector does not prove a valid turn.

| Call, in order | Caller supplies | Returns |
| --- | --- | --- |
| `offer(record, legal)` once | Three distinct known titles in displayed order, one boolean per offer | Zero-based offer index; remembers its identity |
| `follow_up(titles, legal)` as prompted | Known card titles including duplicates, one boolean per entry | Zero-based prompt index |
| `play(record, legal)` per combat decision | One enemy, identified cards, one boolean per card plus End Turn last | Zero-based card index, or hand length for End Turn |
| `finish(won=...)` once after combat decisions | Confirmed Python boolean, not a timeout or unknown | Terminal result; the episode is closed |

With five cards the caller supplies **six** flags. Internally the network
uses output 10 for End Turn, but `play()` returns **5** for that decision.
Never interpret it as the fifth card or a keyboard shortcut. A new hand
invalidates the old mask. The interface supports follow-ups; the vision
code does not yet read arbitrary card-selection screens or later acts.

### Network layout

Use constants from the modules, not the current sizes as literals.

| Constant | Current layout |
| --- | --- |
| `observations.OBSERVATION_SIZE` | 136 floats: 6 player values, 5 enemy rows of 8, 10 card rows of 9 |
| `first_battle.INPUTS` | 152 floats: act, 3 phase flags, 9 offer bits, 3 selected-offer bits, 136 observation values |
| `first_battle.ACTIONS` | 11 outputs: 10 prompt positions and one reserved End Turn output |

The encoder scales HP by 1/100 and energy, cost and damage by 1/10. It
rejects overflow instead of truncating. Five enemy rows are storage capacity;
the episode still supports **one enemy**. Changing the order of `TITLES` or
`OFFER_TITLES` changes the meaning of weights even if dimensions stay fixed.
The [checkpoint schema](src/training/checkpoint.py) checks both vocabularies,
dimensions and finite float64 parameters. Bump its version for encoding,
scale, action or parameter layout changes. Bump the experiment identity for
changes to trial generation, objectives, evaluation or breeding settings.

### Two kinds of saved state

- A [population checkpoint](README.md#save-and-resume) stores weights and
  metadata after breeding. Resume restores environment and mutation RNGs.
  The synthetic objective and separate evaluation draws are recreated from
  the fixed seed. Checkpoint files are local NPZ archives, not game saves.
- A [decision trace](README.md#offline-decision-traces) stores a single
  observed path, not a population. Record the decoded CLI evidence, manually
  verified legal mask, zero-based choice and next evidence for each step.
  A null result means unfinished. Only a matching complete path can return
  the recorded result. Continuity checks do not establish game legality.
- Both use `storage.atomic_output`. Keep artifacts under `runs/`. Replacement
  protects against partial writes, not concurrent writers.

### Divine observations

`divine.read_turn(observation)` accepts the inner v2 combat object. The
returned `CombatTurn` separates `record` and `legal` for `FirstBattle.play`
from `action_ids` for the caller. Match hand `net_id` to action `card_id`,
check `instance_id` and the sole enemy target, and leave End Turn last.
Do not use native list order as hand order. IDs are specific to one state.
Only the hand, HP, energy and supported intent readings enter the record.
This is not CLI evidence: never stamp an older native observation with our
catalog build or assume a screenshot provides a matching native decision.

The opt-in [catalog probe](tests/check_divine_catalog.py) only exchanges
`hello`, `catalog`, `close` with the patched Godot host. Its separate
build pins authorize no observations for training. There is no gameplay
client in the training code. The opt-in battle test uses a separate
patched build and compares full simulator observations, hashes and actions
before taking another step. Never feed its private state into a policy.
The reviewed upstream source
starts run mode at a map; it does not demonstrate our opening choices.
The Gym wrapper includes damage-based rewards. Never use them for fitness.
In run mode a surviving player can reach a `generate_room_rewards` action
without a terminal flag. The reader rejects this state; do not take the
action or infer a loss. Outcome handling needs independent verification.
The diagnostic uses `FirstBattle.combat_only` without an invented opener:
the prompt type is combat and all offer bits are zero. The default
constructor still requires an opening choice. Only the probe uses
`_project_turn` with the diagnostic fingerprints and maps the observed
`DebuffStrong` / `DebuffIntent` pair to the existing debuff marker.
The public reader keeps its old build and intent checks. The policy sees
no native IDs, seeds, scores or future draws. Each selected hand slot maps
to a fresh opaque action ID; the worker confirms the action before the
next decision. No training, live-game parity or opener has been verified
by these simulator tests. See [measurements](notes/divine-first-battle.md).

### Act 1 outcome

`room_action_ids(frame)` checks one decoded Divine v2 result against the
[reviewed menu format](notes/divine-two-fights.md). It returns action IDs
in simulator order, without choosing one. Recheck after every decision.
Reward choices cover gold, cards, potions and relics, including individual
skips and leaving early. A map return must offer every unvisited child of
the current node. The initial map, nested prompts and unknown reward types
are unsupported. This checks neither the preceding action nor its effects.

`check_two_fights(frames)` checks a [restricted route](notes/divine-two-fights.md)
from a fresh map through two normal combats. `verify_replay(reference, replay)`
compares both paths and returns one diagnostic result. The C# probe's
`enemy_outcomes` must accompany each combat ending. A first-fight loss
retains its points with `second_won=None` and no reward. These are not stock
Divine records. Neither function returns a completed trial for selection.

`encode_linked(frame)` uses a separate v1 layout, incompatible with FirstBattle.
It encodes visible player stats, powers, enemy rows with intents, hand or
offer rows, and deck counts at the reward. It excludes hidden card order,
RNG, identifiers used for routing, death evidence and scoring diagnostics.
Outputs 0-59 are ten hand rows of six slots (untargeted, then five living
enemy rows in observation order), 60 ends the turn, 61-70 take offers,
71 explicitly skips. Only the current validated menu maps slots to RPC IDs.
Version changes to vocabularies, order or scaling before comparing weights.
The original diagnostic creates one network and one draw stream per run.
The [population comparison](notes/divine-two-fights.md#population-comparison)
uses three spawned streams per run. Replays reconstruct the network and streams.
No fallback on unsupported inputs or legal actions.

CLI `linked_workers` shares a pinned build, never a process or save profile.
The [faster dashboard](notes/divine-two-fights.md#dashboard-speed) reuses
hosts within a batch only. Both validate each transition incrementally
and independently audit the completed trace in `run_case`.
`run_case` verifies one result and optional replay. `evaluate` runs the full
matrix, compares reset and first-decision fingerprints per game seed, and
summarizes enemy points without ranking. First deaths count as neither
skips nor second losses. Abort on any invalid cell; only complete reports
reach `atomic_output`. This is separate from dashboard and evolution data.

`boss_result(frames)` examines decoded Divine v2 run-mode result objects,
not RPC envelopes or policy inputs. Begin at a map decision with a single
Act 1 boss node. Supply each linked step through combat death or clear.
Under the reviewed upstream code a living player with no living enemies
is offered only `generate_room_rewards` while both victory flags are false.
Do not request that action. The same signal occurs in normal rooms; require
the boss map choice. `act_transition` is later, after rewards.

True and False describe only this segment. Incomplete, unlinked or
unsupported evidence raises ValueError. It is the future caller's job to
verify the build, complete act history, room identity and pre-boss deaths.
This checker is not connected to fitness. The [linked build](notes/divine-two-fights.md#linked-build)
repeated two normal rooms on two seeds, not the boss or opener;
the isolated patched host deliberately cannot serve run-mode requests.

### Act 1 pilot

`tests/check_act_pilot.py` uses `build(act=True)` and a separate pinned
`patches/divine-act.patch` on top of the linked build. Only standalone
Act 1 adds [presentation guards](patches/divine-act-speed.patch) for
Hand of Greed, Rolling Boulder and card transforms. One attempt per
restricted worker for CLI checks. The host appends the actual BossMapPoint (absent from
GetAllMapPoints), exposes the public boss encounter and visible inventory,
and rejects act advance. The upstream reset starts at the map; this host
explicitly starts the native Neow event before returning that map. The
policy must choose the opener and handle subsequent prompts. No live parity claim.
The optional summon tracker attaches only to live newly reported enemies;
ID reuse or disappearing without evidence invalidates the attempt.

`act_policy.py` v2 uses one 48-hidden-unit network. A warm start copies
the 32-unit two-room combat subnetwork, not its old reward action mapping.
Visible names use 32-bit hash features; sums for powers, relics and deck
are lossy, not a unique vocabulary. Never feed RNG counters, draw seeds,
hidden pile order, diagnostic scoring fields or native action IDs to it.
Map slots use absolute columns. `act_map.py` checks the entire graph,
visited path and menu. `act_menus.py` and `act_prompts.py` verify menus
including skips and every legal next pick. For multi-card prompts reserve
slot 0 for Done (legal at the minimum) and slots 1..127 for the original
options. Mask picked cards and verify each intermediate selection against
the prior observation. At Done or the maximum, resolve once in original
option order. Policy dimensions are unchanged but draw sequences can differ
from v1; keep speed digests versioned. The network chooses every
branch, including leaving rewards. Only the exclusive non-boss transition
to generate rewards is automatic. Stop on unsupported menus, more than
128 options, nested event battles, timeouts or 1600 steps. A failed or
partial trace is never a loss. Both player loss and victory against Vantom
have been observed in the simulator on SPIRETEST2. See the separate
[holdout results](notes/plan.md#act-1-boss) for unseen-map performance.

Offline: `tests.test_act_map`, `tests.test_act_menus`, `tests.test_act_policy`,
`tests.test_act_one`, `tests.check_defeat_probe`. [Native command](README.md#act-1-pilot)
compares a digest of step IDs, state hashes and enemy reports with a
fresh process on `--repeat`. It is not an independent check of engine parity.

### Frozen campaign

[src/frozen_champion.py](src/frozen_champion.py) opens the active campaign
history read-only and verifies the selected winner and weight digest.
[src/campaign.py](src/campaign.py) sends those weights to a fresh restricted
worker per seed. The dashboard shares the simulator job lock with training.
Only the in-memory evaluation changes. The CLI can repeat the entire result;
recorded draws must reproduce the full saved campaign result, or the Act 1
trace digest for a legacy single-act champion.

The campaign host applies [campaign support](patches/divine-campaign.patch),
[presentation guards](patches/divine-campaign-speed.patch) and
[encounter handling](patches/divine-campaign-encounters.patch) after the
base Act 1 patch, with its own build pins and handshake. At startup Harmony
selects the same scene-free branches at 14 direct TestMode reads in 12
named methods. A changed getter signature or count fails startup.
This replaces repeated stack inspection for those callers. The separate
game-over check and save restrictions stay active. In campaign
mode, Dense Vegetation and Act 2's The Lantern Key can start combat on
the existing Unknown node. The Lantern Key requires the exact Fight
option on the Keep the Key page. The host checks the two-room stack,
tracks defeats and closes the matching parent event after native rewards.
Act 3's Battleworn Dummy uses the same node but resumes the parent
event after combat. Match the selected setting to its native encounter,
check the final defeat or timed escape, and let the event issue any
custom rewards. Only the timed dummy's Nothing move can have empty
intents. The pilot verifies the event and option before accepting
entry. Other nested fights still fail. Scoped headless presentation guards cover
Sandpit Power's scene positioning, Fabricator bot entry animations and
the sound played by Crusher and Rocket before death. Keep native power
application, removal and death behavior enabled. Soul Nexus skips only
the missing creature-node lookup. A player revival without a prior death
requires a witnessed transition from zero to positive HP. An automatic
opening victory requires an independent initial roster and a verified
defeat for every enemy. Lord's Parasol purchases keep native inventory
identities and resume through nested prompts. Custom rewards suspend their
parent while a child choice is active. Full potion belts exclude rejected
pickups in both room and custom rewards, preserving all skips and slots.
Trial's Double Down opens an Abandon Run confirmation. The original campaign
host stops at that boundary. [Returning hosts](#mixed-v8-training) expose the
two buttons to the policy. The campaign host
tracks each card draft by its reward index. Taking or skipping one
closes only that draft. Check the resolved index and native selection
state before taking any reward.

The [probe](tools/defeat-probe/DeathProbe.cs) records newly attached live
enemy IDs and model names. Campaign steps drain them once into
`transition.enemy_summons`, outside the policy observation. Merge these
with visible enemies by combat ID before checking `enemy_outcomes`.
This covers summons that die between decisions. A spawn alone earns
nothing. The same final defeat, escape and survival checks apply to
every member of the roster. See [campaign tests](tests/test_campaign.py)
and the [offline event check](tests/check_defeat_probe.py).

For Test Subject, the native host checks the Act 3 boss, combat manager
and Adaptable Power's revival flag before continuing at zero enemy HP.
The optional `combat.reviving` flag survives PPO replay to validate the
action menu. The dead body has no target slot. Keep the same fight and
probe until the final outcome. No intermediate kill is scored.
The map validator checks the actual graph. The stored summary accepts
boss rows 16 in Act 1, 15–16 in Act 2 and 14–16 in Act 3. Each boss
must still be the final consecutive step of its route.

Checkpoints with compatible earlier campaign pins load unchanged and acquire the
new pin on the next successful generation save. In campaign
mode only, [play](tests/check_act_pilot.py) continues a verified first or
second boss win through rewards, a unique advance and the next Ancient
prompt. Keep the network, draw stream and native run intact. The training
encoder still defaults to Act 1. Do not relax the ordinary pilot to support
new campaign menus. Stop at death or the Act 3 boss result, never take final
rewards. Check with tests.test_campaign and tests.test_frozen_champion;
see [measured coverage](notes/plan.md#act-1-boss) before claiming parity.

### Campaign training

The campaign host and validator share a 4,800-step total budget across all
acts. Standalone Act 1 and assessment trials retain their 1,600-step limit.
For custom rewards, `act_policy` verifies the host's entire menu, then
masks potion pickups if the visible inventory has no empty slot. Preserve
all other action positions. If nothing remains selectable, reject the
trial. Old traces that sampled impossible pickups can diverge on replay.
Regression coverage lives in `tests.test_act_policy` and `tests.test_act_speed`.

Policy v3 uses [act_embeddings.py](src/training/act_embeddings.py) to
evolve two tables of 2,048 four-value rows, one each for cards and relics.
Each identity selects one row from each of eight blocks using the first
eight SHA-256 bytes. This keeps the input width at 32. Unseen names need
no registration. Unrelated items can share individual rows.
Mutable models cache only indices. Frozen workers also cache immutable
lookups. Pass the same model to `encode_act` and `Decision.sample`.
Use one identity across hand, deck, rewards, shops and prompts. Keep
upgrades, energy costs and legal actions separate. Evolution inherits and
mutates these weights and crosses over whole rows. Never train on choices.

`act_policy.pack` preserves untagged v2 bytes. V3 starts with an eight-byte
tag that is invalid as a finite legacy weight, followed by the same network
layout and both tables in C order, little-endian float64. The worker reads
the exact byte count for the requested version, validates the digest and
returns the post-trial digest. See `tests.test_act_embeddings` and
`tests.test_adaptive_campaign`.

Policy v4 adds a shared scorer for non-spatial menus to
[act_policy.py](src/training/act_policy.py). Its tagged payload adds ten
input columns to v3 for routing, purpose and selection counts. Keep the
original slots for legality and dispatch. Every candidate uses the same
projection, the visible menu mean, the same inventory context and a
single output row. Selected cards remain visible. Combat, map destinations
and Crystal Sphere cells retain spatial outputs. Skip and Done are
ordinary legal choices. Identical offers receive equal probabilities.

For individual practice, `Decision.sample` and `MenuPolicy._readout` share
the exact hidden activations, legal probabilities and draw with inference.
[reinforce.Gradient](src/training/reinforce.py) sums derivatives of the
sampled log probabilities for nonforced decisions. The shared menu row
has no bias term. Other actions use their spatial output rows. For a
pair of complete games, `adapt` applies one step to a copy of the v4
output weights and biases. The direction is the difference of the two
gradients divided by max(1, its L2 norm), scaled by
`0.05 * tanh((fitness_a - fitness_b) / 1000)` with fitness in tenths.
Ties make no change. Embeddings and hidden layers evolve only.

[act_worker.run_practice](src/act_worker.py) uses a sixth `practice-v1`
header field only on pooled v4 campaign requests for training maps.
The worker keeps weights frozen and appends a nonforced decision count,
fixed-size little-endian float64 gradient encoded in base64 and digest
binding the case, original weights digest, count and gradient. Normal
requests keep their five-field headers and two-field replies. See
`tests.test_reinforce` and `tests.test_practice_worker`.

[card_purpose.py](src/training/card_purpose.py) normalizes the simulator's
native selector or Observer 0.6.0's typed `outstanding_choice.purpose`.
It only encodes gain, removal, upgrade, transformation, enchantment or
unknown. A missing operation stays unknown. Never encode the source
stack, event-specific rules or action IDs. See `tests.test_menu_policy`,
`tests.test_card_purpose` and `live.test_campaign_frames`.

The historical act API trains through Act 3. `generation_seeds` preserves
`seed_pair` for fixed runs and the first 100 adaptive generations. The
[schedule](README.md#three-act-training) then widens to 3, 5 and 10 for new runs, or 5, 10 and 20 for older runs.
Shuffle each block of 20 by a digest of run, stage width, block and map.
Use the recorded maps and draw for frozen replays. Across generations,
`act_genetics.comparable_score` compares clears and fitness per map with
an exact common denominator. Within each generation rank raw totals.
History polls include compact champion cases; fetch the generation detail
for decks, routes and relics. Keep full cases in the store.

Only restricted pooled campaign trial failures get bounded retries (three).
Discard the whole matrix, recycle the failed lane and change the draw for
all networks together. Retried samples can bias results; inspect retries
before treating a long run as evidence of generalization. Never rank errors
as deaths. Test with tests.test_campaign, tests.test_act_training,
tests.test_act_speed and tests.test_inference_speed.

Run `tests.check_act_speed --campaign-generations 10` with the isolated
simulator path for a disposable timing check; 400 repeats the long run
in notes/plan.md. The default benchmark is a different, fixed Act 1
comparison. Keep exact RNG and weight parity tests when changing sparse
mutation. Inventory caching must key on every card, upgrade and relic;
HP, gold, potions, floor and boss remain live.

To time an unchanged next generation without scoring or saving, use
`tests.check_act_speed --isolated-simulator <game-root> --replay-next runs/simulator-dashboard`.
Repeat with `--expect-digest <printed-hash>` on the same checkpoint. The
24 batches include startup and lane recycling. Campaign lanes park at 64
trials and reset together between batches. Never skip boss_result: the
parent accepts terminal row 15 or 16 for later acts, but only the pilot
has the actual map graph. Keep frame zero, the preceding transition,
current fight and boss entry alive until their checks finish.

The [campaign preflight](README.md#before-continuing-training) shares
the read-only population snapshot with replay. `tests/check_act_speed.py`
rotates the current shuffled block to start on the upcoming batch.
Each draw checks the entire block with the same weights. An incomplete
batch fails the check even if every subsequent batch succeeds. The
pilot identifies a failed play from the preceding verified hand using
both card IDs. These diagnostics stay in local worker output.

`src/act_training.py` owns the genetic job, separately from two-room training.
GET `/api/benchmarks` returns `act.history` for the active run and one
`act.detail` matrix (live or latest, or pin `?act_generation=1`). POST
`/api/act-training` with the current integer `run_id` and `generation`,
boolean `fresh` and integer `generations`. Only fresh requests accept optional
booleans `adaptive` and `embeddings` and integer `population_size` (25, 50 or
100). The size opts into dynamic species even for 25. Omitting it preserves
the original fixed 25-slot API. The dashboard sends 50 by default with
500 generations, `adaptive=true`, `embeddings=true`, `reward_curriculum=true`
and `hybrid=false`. The curriculum requires a population size and embeddings.
Hybrid learning requires the curriculum. Both flags default to false on
omission. Resume uses the stored settings and omits all five fields.
Send only the current IDs to
`/api/act-training/cancel`. All jobs share one worker slot.
Act 1 uses `src.act_training.LIMIT` (1,000 total generations) for requests,
history lookup and checkpoint reload. Two-room training has its own limit.

Schema 12 pairs v4 with [reward scheduling](src/training/curriculum.py).
`Metrics.offer` checks the verified action slots for an optional out-of-combat
menu. `enter_fight` counts at most one opportunity after the next roster
is verified. Repeated offers, forced choices and terminal rewards without
a later fight cannot add counts. `metrics.reward_fights` is descriptive.
No action, fitness rank, qualification or evaluation influences calibration.

`exposure` is absent in older runs and empty until generation 10 commits.
Then it freezes the 20 totals in training-pool order. The active specification
and generation records bind the counts. Full reload recomputes them from
the first ten complete matrices. Fast snapshots and frozen reads verify
the generation-10 record or the latest one before calibration. Each
15-generation cycle through generation 100
visits the ten high-exposure training maps once and all 20 once, with a
seeded shuffle for ties. Identical totals preserve the ordinary schedule.
The map count and common draws stay unchanged. See `tests.test_curriculum`,
`tests.test_campaign_metrics`, `tests.test_species_campaign` and
`tests.test_act_speed`.

Schema 13 adds `learning="paired-readout-v1"` to schema 12. Before scoring,
[hybrid.learn](src/training/hybrid.py) runs two complete campaigns per
parent on a common map drawn from the training pool outside this generation's
scored maps. The two draws use a separate range (100000–107999). Match
results by network slot. Retry a worker failure at most three times,
discarding both attempts for every network and using two new draws.
Adapt copies only after both matrices validate. Scoring retries reuse
the same learned weights. Qualification, breeding, frozen assessments
and live inference never apply gradient updates. Only the scored cases
feed fitness ranking and curriculum calibration.

`act.practice` reports current progress separately from scoring. Each
committed generation stores a `practice` record with its map, draws,
retry count, completed trial count and number of changed networks. The
checkpoint stores the learned champion under the usual retention rules
and the offspring bred from the learned population. Gradients are transient.
Replay recomputes practice on copies and compares learned weights, practice
records and scored results. See `tests.test_hybrid` and the disposable
[matched trial comparison](tests/check_hybrid.py).

The opt-in [PPO recorder](src/training/rollout.py) is a separate
`ppo-rollout-v1` extension to restricted campaign trials. A single
frozen V4–V8 actor plays slot zero with a distinct draw per game.
Only decisions with alternatives in the final action mask are recorded.
The recorder freezes each projected observation as JSON bytes immediately
and joins them with actions and rewards. V5–V8 append a fourth field
per decision, a boolean from the validated fight ledger or null outside
combat. The actor header determines the expected row format. An unresolved
fight prevents packing. No outcome field enters the observation.
Credit increases in campaign fitness, including the terminal remainder,
to the most recent such decision. Each compressed packet binds the case, actor
digest and observations. The parent checks size bounds, action masks,
act order and exact reward totals before returning trials in schedule
order. Ordinary, hybrid and frozen evaluations omit this packet.
V6–V8 wrap the rows with a list of verified fight boundaries. Each holds
the decision count, act index, map depth, HP and max HP. Forced fights
can share a decision count. [FutureTargets](src/training/future_targets.py)
checks the route, terminal evidence and decision order. It predicts HP
fraction at the next combat end (including the current fight), reaching a
subsequent boss, completing the next five map nodes and later completed
nodes divided by 48. The Ancient and fatal node do not count as completed
nodes. A missing future fight, an already reached final boss or an early
victory within a five-node window censors only the corresponding label.
See [rollout regressions](tests/test_ppo_rollout.py) and
[boundary tests](tests/test_long_credit.py).

For training, each campaign pool owns up to four local encoder processes.
They share a single snapshot of the batch weights and verify its hash before
use. Restricted simulator workers still return only bounded JSON evidence.
The encoder validates each complete trajectory and builds the sparse PPO
samples in one pass while the next campaigns run. Samples carry narrow
column indices, the complete mask and the frozen probabilities in legal
slot order, including zeros. Minibatches reconstruct the dense rows.
The learner checks actor and critic identity, joins in schedule order
and rejects incomplete evidence.
Frozen replay tools can still request decoded frames. A failed native trial
parks its lane so another ready worker can handle that slot's reserved map.
Expanded batches defer cold replacements while at least three quarters
of the workers are warm and have enough combined trials left for the
primary schedule. The 64-trial limit and per-slot reserves still apply.

[PPO](src/training/ppo.py) defaults to the V4 actor and a training-only
scalar critic. [Minibatches](src/training/ppo_net.py) trace embedding
lookups in the production encoder, then rebuild each lookup from current
weights on every pass. The backward pass reuses the input buffer. Gather
features before overwriting it and keep zero-valued embedding columns
in the gradient. The critic uses the mean hidden state over legal
candidates for shared menus. Old probabilities and values are calculated
with the frozen collector. Worker models with identical embedding bytes can
share the immutable table. Combat encoding caches only identity, ordered
power stacks and intent names. Refill current stats, intent damage, repeats,
card upgrades, costs and legal slots from every observation.

For V10 training, [rollout validation](src/training/rollout.py) checks
the packet and cumulative reward before `ppo_net.encode_v10` reconstructs
up to 64 decisions at a time. It checks each legal action and scores the
rows independently with the same attention layer and frozen critic.
Sampling and verification of alternative actions stay per decision.
Compare probabilities and values within floating-point precision, and
require exact masks, action indices, sparse vectors and references.
`ppo.init_encoder` limits BLAS to one thread for the lifetime of each
replay child via `threadpoolctl`. Leave the parent learner untouched.
Run `tests.test_ppo_math`, `tests.test_action_targets` and
`tests.test_cpu_benchmark` after changing replay grouping.

Compute advantages separately for each complete
campaign with zero terminal value, gamma 1, lambda 0.97 and 100 displayed
fitness points per value unit. Standardize policy advantages across the
batch. The value targets retain their original scale.

Optimize all actor layers, card and relic embeddings and critic together
on private copies. Use up to three shuffled passes, at most 256 decisions
per minibatch, Adam at 0.0001, ratio clipping at 0.2, gradient norm limit
0.5, entropy coefficient 0.01 and value coefficient 0.5. Mean KL divergence
above 0.02 over a pass ends the update after that pass. The dashboard KL
averages the training minibatches. The fixed-size `ppo-v1` state stores
the actor, critic, optimizer step and both Adam moments. See
[math checks](tests/test_ppo_math.py) and [learner checks](tests/test_ppo.py).

[V5](src/training/attention.py) uses 192 hidden units and four 16-wide
attention heads over legal choices. State-to-action dot products contribute
directly to the logits and weight the pooled action context. Each card and
its target share one token. The state includes the visible hand, enemies,
inventory, menu, already selected cards and up to ten potion slots. Card, enemy
and ordinary offer positions have no learned weights. Map columns and
Crystal Sphere cells retain their spatial identities. The same forward
pass serves single decisions and ragged minibatches. Ordinary menu rows
are packed contiguously from zero, even when masked. The attention pool
uses this invariant to skip unused padding. The critic sees
state and pooled choices. Three additional training outputs estimate
fight survival, current act clear and campaign victory. Binary cross
entropy has weight 0.1 with noncombat fight targets omitted. Only the
actor is needed for inference. `ppo-v2` stores the expanded critic and
optimizer. See [gradient and permutation tests](tests/test_attention.py)
and [paired decision probes](live/ppo_probe.py).

V6 keeps the same attention width. [Visible context](src/training/decision_context.py)
adds the act, a histogram of immediately connected room symbols with a
presence bit, two 64-bin counts of visible card and upgrade pairs, and
per-offer gold and upgrade values with presence bits. Bundle levels sum.
The [host patch](patches/divine-visible-context.patch) adds optional
projection fields while preserving schema-3 engine hashes. Unknown map
symbols stay unresolved. Two additional projections combine this input
with learned deck × relic, candidate × relic and candidate × upgrade
products. Their gradients flow to the shared tables. The seven auxiliary
predictions use mean cross entropy over observed labels, including fractional
HP and progress targets, at the existing total weight of 0.1. Each update
reuses a cleared dense minibatch buffer. See [V6 tests](tests/test_context_policy.py).

V7 adds 12,976 actor parameters to V6 using the same input layout.
[Combat attention](src/training/attention.py) projects each hand card and
each enemy separately through shared nonlinear encoders before pooling.
The action key combines the current card and target with pooled cards,
enemies and player resources. Both new output projections start at zero
on upgrade so the seeded internal encoders can learn without an initial
change to the actor. The five new arrays follow the V6 parameters.
[Tests](tests/test_combat_attention.py) cover multi-hit intent pairings,
unplayable cards, target identity and gradients through the embedding table.

[Turn evidence](src/training/combat_targets.py) supplies V7's fifth rollout
field. Scan a finished fight backwards over all actions, including forced
ones. For each nonforced combat choice, record a final ledger-confirmed
enemy defeat later in this turn cycle, HP at the next turn or fight end,
and the number of remaining observed turn boundaries. Train on the defeat
indicator, nonnegative net HP loss divided by current max HP and n/(n+4)
for duration. Mask all three outside combat. The total auxiliary weight
remains 0.1 across ten predictions. Observations contain no outcome fields.

[Decision diagnostics](src/training/decision_stats.py) use the verified
decoded path in the local replay process. V7 and later store the combined
counters in `record.decisions` and display them in `history[].behavior`.
Gold counts resolved reward groups including leaving the room. Cheese
counts Search and Gorge at the initial choice. Full-health healing requires
Smith to be available. Defend counts require a legal Defend. Estimated
finishes use printed Strike damage, energy, HP and block for one enemy
with no active powers. Counts never change the optimizer, mask, sampling,
fitness or map selection.

New V8 and later rollouts pass aligned, raw outcome rows into the
diagnostic before target conversion. A fight win with zero remaining
turns marks a win this cycle. `strict` and `surplus` partition possible
finishes. The strict subset has one energy, only one-cost playable cards
and no usable potion. `quiet` separately tracks nonattacking intent.
Each group counts decisions, Defends and observed turn wins following
Defend or other choices. [Validation](tests/test_turn_evidence.py) accepts
complete legacy or detailed groups. Never mix formats within a batch.
The dashboard reports how many updates have evidence in a mixed window.

New V8+ rows add a complete optional group of quiet decision counts.
`quiet_only` means every legal card play was a basic Defend. Ignore
potions and End Turn for this split. Deduplicate alternative types per
decision using hand identity and the legal menu. Attack, non-Defend Skill,
Power and other or unknown types can overlap. The existing Strike
estimate supplies `quiet_finish`. Positive Barricade or Juggernaut on a
living player supplies `quiet_synergy`. The corresponding `_defend`
fields count selections. Neither condition proves an action was good.

Group observed card plays by verified act, floor and combat turn across
nested prompts. `quiet_alone`, `quiet_first`, `quiet_middle` and
`quiet_last` partition quiet Defends. `quiet_only_after` counts only-Defend
selections following a card play. [Counter tests](tests/test_quiet_choices.py)
and [checkpoint tests](tests/test_v10_checkpoint.py) cover consistency,
rejection before save and mixed-age histories. The [dashboard](src/web/benchmark.js)
pools complete rows in the selected window. Old records remain unchanged.

[The frozen audit](tests/check_turns.py) pairs training-only maps by
area, seed and draw and checks for unchanged learner bytes.
[The branch audit](tests/check_turn_forks.py) takes those logs and the
same checkpoints. Only the offline mixed worker accepts `--audit-turns`.
Each restricted process handles one V10 training draw. It replays every
other legal choice at each strict Defend after checking the trace prefix,
menu and original sample. It validates each completed campaign and its
rollout before reporting the action result, turn boundary and final fight HP.
The parent checks control traces and counts. Exclude these deliberately
selected examples from learning and evaluation. See
[branch tests](tests/test_turn_forks.py). Both audits accept full stores
and completed disposable arms with a verified last learner digest.

[The reset comparison](tests/check_focused_reset.py) keeps the same
Focused objective across full-state, Adam-only reset and policy-only
transfer. [Its reader](tests/analyze_focused_reset.py) verifies initial
cases, matched branches, learner fingerprints and frozen development maps.
[The continuation](tests/check_focused_continuation.py) restores a separate
full learner for 100 updates. Only frozen evaluation uses the four-actor
mean. `--confirm` verifies all three actor digests and replays positions
901–950 per group. The default [comparison](tests/check_v10.py) uses
951–1000. Neither panel overlaps the reserved final maps.

[The duration experiment](tests/check_v10_ablation.py) changes only the
extra numeric projection step on sampled combat pairs. Both fights must
be won and the campaign victory flags must agree. When the faster branch
also has at least as high a fraction of HP at fight end, it receives
+1 in the paired contrast and its peer receives −1. Otherwise retain the
normal campaign contrast. Only the test driver enables this experiment.
[Tests](tests/test_duration_replay.py) check symmetry, tradeoffs and
unchanged inputs.

V8 adds 4,992 actor parameters to V7 for a total of 596,656. Three
projections use cumulative bins of visible counts with unit resolution
through 16 and wider steps through 128, alongside the original inputs.
The resource projection uses player HP, block and energy. The enemy
projection uses each enemy's HP, block, intent damage and repeats.
The move projection combines target counts with card upgrades and cost.
No printed damage or derived move rankings enter the observations.

The sixth field of V8 rollout rows is null or a tuple of selected legal
index, following turn, player HP and enemy HP losses in prior living
roster order. Resolve combat IDs against the immediately following
frame and ledger. Mask end turn, changed turns, nested prompts, summons,
revivals and ambiguous outcomes. Train on summed enemy losses divided by
prior living enemy HP, player loss divided by max HP and a confirmed
defeat on this edge. These are net HP losses. All three labels are
masked together when unknown. Only the last three columns of the
257-by-14 critic use the selected move's contextual vector in place of
the pooled action vector. Starting with the `ppo-v6` learner, a separate
64-by-3 projection adds the chosen contextual vector's contribution to
the state predictions in columns 8–10 (turn defeat, HP loss, duration).
The chosen branch receives gradients for observed outcomes only. Policy
logits and the value baseline never see the selected index. See
[gradient and migration tests](tests/test_action_attention.py) and
[transition tests](tests/test_action_targets.py).

[Dashboard PPO controls](src/web/benchmark.js) send only `action: true`
as the architecture option for new runs and direct V7 upgrades. V8 resumes
omit all model flags. The API retains older clients and checkpoint readers.
`ppoSnapshot` separates saved history and evaluations at the last model
transition. The first V8 save supplies the first V8 row even if the job
reports V8 earlier. Training rates pool the eligible counts in each selected
window. Held-out charts use valid games in each assessment, with gaps for
invalid-only panels. All chart calculations use existing dashboard data.

[PPO reporting](src/training/ppo_inventory.py) reduces verified campaigns
into private per-batch counts on save and reload. [Boss totals](src/training/ppo_bosses.py)
use the last route point of each act. Public history adds `boss2` and `boss3`
for reach trends. The existing checkpoint records and optimizer inputs stay
unchanged. [PPOTraining.stats](src/ppo_training.py) snapshots immutable
history under the job lock and combines counts outside it. Simulator
`GET /api/ppo-stats/{25|100|all|evaluation}` returns the chosen window of
the latest saved architecture or its latest full held-out assessment,
excluding invalid games. Polls omit private aggregates. The browser checks
run ID, update and request order before displaying the report.
See [boss](tests/test_ppo_bosses.py), [inventory](tests/test_ppo_inventory.py)
and [window and reload](tests/test_ppo_training.py) coverage.

[PPOTraining](src/ppo_training.py) shares the dashboard job lock.
The optional [V8 PyTorch learner](src/training/ppo_torch.py) runs after
[PPO](src/training/ppo.py) checks the replay and computes normalized
advantages and targets. The local dashboard flag `--ppo-cuda` selects it
only for V8 with the turn projection. `v8_backend` is process configuration,
outside the checkpoint and web request. Torch runs in the learner process
only. Sparse embedding references and fixed observations transfer once
per update. Replay stores one copy of each distinct embedding reference
(column, kind, name and coefficient) and keeps all indices in contribution
order. Every batch reads current weights, even for repeated references.
Replay indexes a shared column layout by mode and slot.
Menu pooling includes masked options through the last visible row.
`_ReadObservation` accumulates repeated action references into one
observation gradient shared with the hand, inventory and menu reads.
Device float64 weights and Adam moments return in the existing
order after complete passes. Keep the legal mask, chosen action, float32
observation rounding, auxiliary masks, epoch KL cutoff and value baseline
aligned with NumPy. Verify with [optional parity checks](tests/check_ppo_torch.py)
and the [matched offline learner benchmark](tests/benchmark_ppo_torch.py).

[Profile](src/ppo_profile.py) owns one request's optional `ppo.performance`
summary and appends setup, update, evaluation and end events to
`ppo-performance.jsonl` in the dashboard directory. Durations use a
monotonic clock in seconds. Counters include only committed updates in
throughput, phase means and nearest-rank p95. Failed and cancelled stages
remain in the log with `complete=false`. The ETA includes measured panel
types and marks missing ones with `eta_partial`. Setup and shutdown are
outside the ETA. [Resources](src/ppo_resources.py) samples optional system
performance counters once a second. Missing values remain null.

For pooled PPO rollout requests only, [the Python bridge](src/benchmark_worker.py)
opts into a fourth reply field with `SPIRE_PPO_TIMING=1`. The game result,
case, weight digest and rollout packet are unchanged. The parent accepts
legacy triples and filters the optional object to bounded durations
before passing it to the local encoder. Mixed lanes separately opt into
`SPIRE_PPO_PAIR_TIMING=1` for a fifth field on replay pairs. It contains
one entry for the completed original and another only for a completed
alternative. A missed target and an interrupted alternative still have
distinct fourth fields (`[]` and `null`). The parent filters the timings
together and includes them once in combined totals. The slow-action counters
count positive choice and end-turn stage times of at least 100,000 ticks
(10 ms) as subsets of the respective totals. Older timing formats still work.
Pooled PPO lanes can send a
`reuse` marker for an identical immutable policy on the same open pipe.
The worker requires the previous version, digest and mode and still
validates the full bytes and creates an independent model for every game.
The [transport patch](patches/divine-transport.patch) uses a reusable UTF-8
buffer and one write per response. Its optional timing envelope measures
host execution and serialization separately from Python JSON decoding.
Transport is the residual, including request encoding and scheduling.
The [campaign profiling patch](patches/divine-campaign-profile.patch)
appends exclusive TimeSpan ticks in `NATIVE_STAGES` order. The bridge
accepts the original two counters or the full vector. Reject malformed
timings independently of the game result. Each stage is contained in
`native`, and `native_other` is the remainder. The CPU and GPU share
wall-clock learning totals. On CUDA, forward, loss, backward and Adam
use stream events and exclude initial device setup and replay transfer.

The [campaign dispatch patch](patches/divine-campaign-dispatch.patch)
shortens Godot's idle sleep in the dedicated headless server and shares
compiled getters by resolved .NET member. Always resolve the concrete
type first and read the current instance on every call. Act 1 and campaign
share the dispatch patch and reader pin. The build checks separate host
entry points and preserves each gameplay core and checkpoint identifier.
Check [synthetic .NET accessors](tests/check_campaign_dispatch.py) and
the [frozen V8 simulator comparison](tests/benchmark_simulator.py)
before accepting dispatch changes. Compare the trace digest, retry count,
warm throughput, cold startup and full training jobs independently.

The [CPU sweep](tests/benchmark_cpu.py) shares the frozen schedule builder
and ordered case digest with that benchmark. It rotates replay pool sizes
only between completed batches. The [optional CPU partition](tests/cpu_affinity.py)
uses whole physical cores within the calling process's allowed mask.
It applies during process creation in the isolated CLI and restores the
original mask on exit. Neither pool sizes nor affinity are HTTP options.
Run `tests.test_cpu_benchmark`, `tests.test_cpu_affinity` and
`tests.test_simulator_benchmark` for the offline gates.

In [attention](src/training/attention.py), the collector and replay encoder
usually score one observation. `_routes` then chooses the same mode as
`_batch_routes`, reuses read-only row indices and broadcasts one state
over the legal slots. Mixed minibatches still gather rows by owner.
Keep the reduction order and the hidden state identical. The singleton
case also occurs in the final optimizer minibatch. Compare forward values
and gradients with `tests.test_action_attention`.

The encoder adds replay timings to
`Prepared.timing` and the training thread aggregates them after joining.
These parallel durations overlap. Only `rollout`, `replay_wait`, `learning`,
`save` and the remaining `other` divide the wall clock. Occupancy divides
worker busy time, including failed attempts, by configured lane capacity
from the first attempt to the last return. See [timing tests](tests/test_ppo_profile.py),
[worker tests](tests/test_ppo_maps.py) and [resource tests](tests/test_ppo_resources.py).

`GET /api/benchmarks` exposes `ppo`. The simulator-only
`POST /api/ppo-training` takes `run_id, update, fresh, updates`
and optionally both booleans `extended, relic_bonus`. Only fresh runs
accept the optional boolean `attention`. The optional `context: true`
starts V6 on a fresh run or explicitly upgrades V5 on continuation.
The separate `combat: true` option starts V7 or explicitly upgrades V6.
Use `action: true` alone for V8 or to continue a V7 learner in V8.
Omitting the model flags preserves the saved model. Only expanded
training offers the bonus. The original API preserves the current mode
on resume. The `/cancel` suffix accepts just the current run ID and update.
The only zero-update request completes a missing final assessment.
Original mode collects two independent draws per map with whole-batch retries.
Expanded mode samples 40 distinct seeds. The deterministic schedule uses
only the previous 25 training summaries for up to ten V4/V5 later-act revisits.
[V6 practice](src/training/practice_maps.py) allocates up to eight slots
each to Act 3 and Act 2, assigning maps by deepest act reached. Unused slots
transfer between acts. Two or more boss or elite losses in that act take
priority within each group. Ties and the uniform remainder use separate
deterministic shuffles. Reconstruct practice history for all prior batches
from completed training cases and omit it from the dashboard payload.
V7 uses up to eight Act 3 revisits and at least 32 uniform draws from
2,000 distinct seeds including `SPIREZ0000` through `SPIREZ1499`.
V8 extends that pool through `SPIREZ7499` for 8,000 maps. It ranks
recent Act 3 candidates with the same loss priority and a versioned
tie break. It draws a deterministic uniform prefix just large enough
for all eight rounds plus overlap with the eight revisits. Only the
training schedule uses these streams. The [V8 allowlist](patches/divine-action-maps.patch)
adds these maps and the separate fresh panel after checking the V7 pin.
[The campaign patch](patches/divine-combat-maps.patch) extends the native
allowlist for training, recurring tests and independent tests. It also
reports the event probe's initial roster at map combat entry. The pilot
reconciles initial IDs, summons and terminal outcomes even when turn-start
effects remove an enemy before the first choice. The map graph allows a
single boss on row 17 in Acts 2 and 3. Row 16 encodes its outgoing edges
and the legal destination column, preserving the 16-row input. The V6
progress target saturates at 48 completed rooms.
After a native exchange fails, a recycled worker can retry the failed
slot on up to seven distinct preassigned maps. Preserve the original three
reserves and their draws. The four additional rounds use draws in
[100000, 1000000), separate from the evaluation panels and prior training
streams. Only batches that use an extra round bind `extra_reserves` into
the specification. Recompute each slot, retry depth and revisit count on load.
Expanded GAE discounts its trace once per noncombat decision across
fights. The optional bonus credits only inventory-confirmed free choices
in training targets. The campaign ledger and reported fitness stay unchanged.
Reject inconsistent evidence before optimization. Publish only after the
[checkpoint transaction](src/ppo_checkpoint.py) commits.

`ppo-training.sqlite3` keeps the latest learner per run and the complete
case summaries, metrics and weight digests for every update. Every 25th
update also retains the frozen actor and a separate Act 1 assessment
on draw 71001. Interrupted assessments can resume from that actor.
Restore the newest committed run only after checking its specification,
state, contiguous batch history, scheduled cases and assessments.
Invalid checkpoints disable PPO while leaving Campaign available.
The pre-Lantern checkpoint format binds batches to the original campaign
host through the run specification. Later batches record the collector
fingerprint individually. Check each digest against its original host
and reject unknown fingerprints or a reversal of the order in
`CAMPAIGN_HOSTS`. A successful continuation updates the learner
specification without changing the digests of historical batches. The
worker build always requires the current source fingerprint.
V4 uses schemas 1 and 2 for original and expanded schedules. V5 uses
schemas 3 and 4 and binds the auxiliary loss weight. V6 uses schemas 5
and 6, a `policy=6` marker per new batch and the `ppo-v3` learner.
The upgrade copies the V5 actor, critic columns and both Adam moments
and zeroes the added projections, columns and moments. It preserves
the optimizer step. The first V6 save commits the transition atomically.
Readers verify the historical V5 prefix and reject model reversals.
V7 uses schemas 7 and 8, `policy=7` and `ppo-v4`. The transition copies
the optimizer step, all existing weights and Adam moments. It zeroes the
new moments and three new critic columns. Earlier assessed V5 and V6
actors remain readable. Original V8 uses schemas 9 and 10, `policy=8` and `ppo-v5`.
It preserves V7 weights and optimizer state with new numeric projections,
critic columns and moments initialized to zero. The first upgraded batch
binds the prior policy's [combat probabilities](src/behavior_probe.py)
to the batch digest. Each V8 assessment wraps its usual panel(s) as
`results` alongside a `probe` dictionary. The dashboard exposes
`baseline_probe` with the earlier update and probe or null for fresh runs.
Each comparison uses 36 intent and 144 finish fixtures, without sampling.
No probe contributes to fitness or training. The grouped-map host starts
schemas 11 and 12 for V8. `ppo-v6` retains the V8 actor format, stores
the turn projection after the critic and appends its Adam moments to
their respective blocks. `upgrade_turn` zeroes only the new arrays on
a private copy before collection. The first complete save commits the
new learner. The dashboard's `ppo.turn` flag describes the saved learner.
Expanded plans
start at `PRE_FAST_CAMPAIGN`, extra reserves at `PRE_ENCOUNTERS_CAMPAIGN`.
Match each batch and assessment to its recorded host, schedule and bonus
setting. Pending panels finished after an Act 1 host upgrade record the
evaluation hosts in the assessment while retaining the old batch digest.
Every 100th expanded update stores the Act 1 panel and a separate frozen
campaign panel of 100 maps in V7 and V8 (50 previously) together in one transaction. Invalid trials have
no outcome score. Neither panel may influence the training schedule.
See [map tests](tests/test_ppo_maps.py), [credit tests](tests/test_ppo_credit.py),
[job and API tests](tests/test_ppo_training.py), [dashboard tests](tests/ppo_view.test.cjs)
and the [isolated pilot](tests/check_ppo.py).

The separate [independent evaluation](src/ppo_evaluation.py) reads one
frozen actor through `load_actor`. Only the `ppo-test-v1` campaign request
accepts `SPIREY000` through `SPIREY199` on draws 73001 and 73002.
V7 adds `SPIREV000` through `SPIREV299` while preserving the shared
200-map summary. V8 keeps this 500-map panel by default. Only V8 accepts
`--fresh` for a disjoint 500-map panel, `SPIREU000` through `SPIREU499`,
with no common subset. V8 also accepts [grouped evaluation](patches/divine-group-maps.patch)
on `SPIREQ0000` through `SPIREQ4999` on draw 73001 only. Each thousand
is sorted by SHA-256 of the seed to define nested 50, 200 and 1,000-map
prefixes. One frozen actor and one restricted pool serve every requested
group. The denominator for the pooled interval is the total number of
valid campaigns. Failed attempts remain in the report.
The V7 and V8 recurring panel adds `SPIREW000` through `SPIREW049`. A failed
trial retires its worker and keeps the original map with a bounded reason.
Require each map exactly once per draw. Report valid campaigns, invalid
attempts, boss encounters and deaths separately. No replacement, scoring
of partial games, dashboard write or optimizer step occurs. See
[panel boundary tests](tests/test_ppo_evaluation.py).

#### V10 targeted replay

The [V10 actor](src/training/act_policy.py) extends the V8 action policy
with a 255 × 64 projection. [Attention](src/training/attention.py)
interpolates current HP, maximum HP, their ratio, block, energy, maximum
energy and pooled enemy numbers from existing observations. The projection
adds a query for both attention pooling and per-option scores. Keep
[Torch](src/training/ppo_torch.py) and NumPy in sync, including the gradient
through both paths. Actor version 10 uses 4,903,816 bytes. The
[`ppo-v7` learner](src/training/ppo.py) uses 14,802,440 bytes including
the required turn projection and Adam moments. A dashboard transfer calls
`initialize` before `upgrade_v10` so the optimizer and training heads start
fresh and the added projection is zero. Existing V10 weights transfer intact.

[PPOTraining](src/ppo_training.py) accepts a single objective on a new
expanded mixed job. `slow=true` selects lower-rate V8 (schema 15).
`v10=true` selects schema 16, `weighted=true` selects schema 17,
`focused=true` selects schema 18, `tactical=true` selects schema 19,
`coverage=true` selects schema 20, `forecast=true` selects schema 21
and `boss_replay=true` selects schema 22.
All eight use 0.00003, including on CUDA.
The API accepts only one flag.
Internally, schema 17 sets both `v10` (actor and replay) and `weighted`
(objective). Schema 16 omits the extra fields on disk.
Schema 16 pins the replay protocol, attempts per area and credit rule.
The [store](src/ppo_checkpoint.py) verifies every batch's replay counters
and binds the original actor fingerprint before any conversion. Resume
infers settings from the saved run. A V10 parent cannot warm-start V8.

[Replay](src/training/counterfactual.py) for schemas 16–18 uses `ppo-strata-v1` on the first
four slots per area, including any replacements. A separate RNG chooses full
HP rest (3/8), injured rest (1/8), a card reward menu (1/8), elite (1/8)
or boss (2/8). For the last three, draw Act 2 or Act 3 with probabilities
1/3 and 2/3, then a nonforced occurrence. Rest targets use the first match
in any act. The worker and verifier locate the same prompt independently.
The alternative is uniform among the other legal actions. Retain the original
PPO path even if the alternative fails. Credit uses only the signed difference
in completed campaign fitness. Divide each rest contrast by the number of
verified pairs in its HP band in the batch. Never impute missing pairs.

Schema 17 additionally scales the signed gain by the losing option's
collector probability conditional on the two options. Ties have zero gain.
`better`, `worse` and `tied` count alternative outcomes and must sum to
`verified`. The [NumPy loss](src/training/ppo.py) adds KL from the frozen
collector (weight 0.5) on all rows. There is no pressure toward a uniform
distribution. The [Torch path](src/training/ppo_torch.py)
uses log-softmax and preserves double
precision in the embedding gradient through forward observation rounding.
See the [loss tests](tests/test_weighted_learning.py) and
[checkpoint tests](tests/test_weighted_checkpoint.py). The restricted
`--weighted` comparison warms both objectives from one V10 checkpoint.

Schema 18 stores `v10` and `focused`, pins `focus_step` and records the
same outcome counts as schema 17. It uses the unweighted, health-balanced
V10 loss. After the normal optimizer update on either backend,
[`_focus`](src/training/ppo.py) recomputes a small CPU batch containing
only verified, non-tied replay decisions. It takes one step on
`gauge_query` using the signed contrast gradients with the step's
Frobenius norm capped at 0.03. Other weights, Adam state and update
counts are unchanged by this extra step. See the [finite difference tests](tests/test_focused_learning.py),
[checkpoint checks](tests/test_focused_checkpoint.py) and the
[`--focused` pilot](notes/mixed-regression.md#v10-focused-replay).

#### Tactical replay

Schema 19 retains the V10 actor and Focused step. The
[intervention protocol](src/training/counterfactual.py) `ppo-tactical-v1`
assigns six attempts per area. For each attempt, five of twelve equally
likely draws target Act 3 bosses, one Act 2 bosses, one later elites, two
combat anywhere, two card menus and one a rest. Card menus require only
card offers and exits to remain. One draw targets Act 1, the other Act 2
or 3. The two runs share a verified prefix and a single changed decision.
Only a complete, verified alternative supplies a second outcome vector.
The actor still samples later decisions normally.

The [learner](src/training/ppo.py) conditions seven future predictions on
the selected action while keeping the value baseline state-only. The
menu trace decay increases from 0.97 to 0.99. After validating the
original defeat evidence, auxiliary target 7 becomes a fight win with
zero remaining turn cycles. The immediate defeat target stays separate.
Both backends finish with the same small CPU prediction update on the
paired decisions. The step uses masked cross-entropy with norm capped at
0.01. It contributes no extra PPO samples or optimizer steps. Terminal
fitness alone determines the sign of the policy contrast.

The dashboard counts Act 3 bosses within boss pairs, early and late
deck offers separately, and combat pairs where only one continuation
won in the current turn cycle. See the [replay tests](tests/test_tactical_replay.py),
[CPU and GPU checks](tests/check_ppo_torch.py) and
[isolated comparison](tests/check_v10.py). The
[deck report](tests/analyze_ppo_decks.py) reads verified checkpoint
history and matching frozen panels, including boss inventories and HP.
It never supplies features, rewards or evaluation feedback to training.

#### Coverage replay

Schema 20 keeps the V10 actor and optimizer layouts. The
[collector](src/training/counterfactual.py) uses `ppo-coverage-v1` on six
slots in each area. It assigns a bucket before any policy draw. Each
twelfth of the distribution is equally likely, without fixed quotas.

- Three buckets sample a single living enemy at 1–4, 5–8 or 9–12 HP.
  They skip a geometric number of eligible decisions starting at zero.
  Three target the final boss. One samples across fights.
- Three target the first cards-only offer in a randomly assigned later
  act. One does the same in Act 1. One samples a full or injured rest.
- The [verified pair counts](tests/test_coverage_replay.py) include
  differing turn-cycle player HP loss and differing fight winners. These
  can overlap each other and the turn-win count. Failed alternatives
  contribute no training example.

[Learning](src/training/ppo.py) keeps action-conditioned predictions and
the turn-win target from Tactical. Menu GAE returns to 0.97. The focused
terminal-return gradient clips the existing enemy HP and block rows of
`gauge_query` separately from the other numeric rows, each at 0.03.
One combat-only prediction step fits the difference between the two
branches for fight win, turn win, fractional HP lost and remaining fight
duration. It uses half the mean squared error of the predicted differences,
a norm cap of 0.01 and no extra Adam or PPO sample. The same CPU step runs
after NumPy or Torch training. See the [derivative and isolation tests](tests/test_coverage_learning.py).

A new mixed Coverage or Forecast warm start can request `from_parent=true` instead
of `from_update`. The [dashboard](src/dashboard.py) accepts no client
source ID, file or hash. The [coordinator](src/ppo_training.py) offers the
single retained V10 source of the active mixed V10 job. The
[store](src/ppo_checkpoint.py) binds the new source to the active
`via_run_id` and `via_update`. It verifies the current spec, the retained
actor and SHA-256 both at initialization and inside the first save.
Detached history can resume independently. A missing or corrupt parent
disables that option. See [warm-start tests](tests/test_mixed_training.py).

The [matched runner](tests/check_v10_ablation.py) isolates the Tactical
turn-win target and paired prediction in four arms. Its switches are
test-only. [Synthetic combat probes](tests/analyze_combat_grid.py) vary
HP, block, intent, hand order and energy. They measure the first choice.
The prediction report reads the complete learner and compares its
probability of taking each action with the learned outcome estimates
on the same 36 attacking states per HP boundary. It never scores
candidate actions for training or Live Play.
See the [pilot results](notes/mixed-regression.md#coverage-replay-pilot).

#### Forecast replay

Schema 21 keeps Coverage's 12 random branch attempts, rollout format,
V10 actor, turn-win prediction, comparison loss and optimizer settings.
It adds a frozen state baseline to the [policy update](src/training/ppo.py).
For each combat decision, compute the sigmoid of critic column 8 plus
the action-specific turn projection for every legal slot. Average those
probabilities with the collected policy distribution. The current turn
signal is 1 if the fight was won before another player turn, otherwise
0. Add 0.20 times the observed signal minus its expectation to the
normalized campaign advantage. Exclude masked outcomes. Fix this
adjustment before the first optimizer step and keep it constant across
epochs. The campaign value target remains unchanged.

[CUDA and Torch CPU](src/training/ppo_torch.py) run a detached minibatch
pass over the same encoded observations. CUDA groups up to 1,024 frozen
predictions per call. Optimizer minibatches still hold up to 256 examples.
CUDA forward timing includes that pass. [Unit tests](tests/test_forecast.py) check the expected value,
action independence, actor credit and unchanged campaign targets.
[Parity tests](tests/check_ppo_torch.py) cover mixed batches and menus.
[The paired launcher](tests/check_forecast.py) copies the verified
dashboard database into two separate stores and uses the same previous
policy and schedule for both comparison arms. It verifies reload and
frozen development cases. The [window check](tests/check_averaging_windows.py)
reconstructs the same four-snapshot mean in each of two consecutive
Focused blocks, with no write access to the source.

#### Boss replay

Schema 22 requires a direct warm start from the active mixed V10 run.
Select its latest actor or a retained assessed actor. The first save
rechecks the source under the write transaction. Continue restores
`boss_replay`. The public objective flags are mutually exclusive.
The trainer uses Forecast credit internally on both backends.

Protocol `ppo-boss-replay-v1` assigns six slots per area as in Coverage.
In [counterfactual.py](src/training/counterfactual.py) a separate draw
redirects three quarters of the card-only targets to an Act 3 boss.
Skip 12 nonforced boss decisions plus the usual geometric skip with
probability 1/16. This raises the expected fraction of boss targets
from 3/12 to 6/12. Sampling never inspects who survived, the boss
identity or the future length of the fight. The counterfactual pairs
reuse Forecast verification and counters. An unreached target produces
no pair. Test with `tests.test_boss_replay`, `tests.test_boss_replay_checkpoint`,
`tests.test_mixed_training` and `tests/ppo_view.test.cjs`. For a disposable
matched comparison use `tests.check_v10 --boss-replay --source 2500`
with a new folder, run ID and the verified Forecast history. Add
`--timing-only` for a cost check without development panels.

#### Balanced replay and phase tracking

Schema 23 stores `balanced_replay` and protocol `ppo-balanced-replay-v1`.
As with Boss replay, only a direct mixed V10 warm start is accepted.
`counterfactual._card_or_boss` preserves the original draw stream and
delayed offsets. On the Coverage menu draws it keeps one quarter of
Act 1 and three quarters of Act 2–3 card targets, averaging 4.5 Act 3
boss attempts and 2.25 later card attempts per 12. Forecast credit,
optimizer and legal masks are unchanged. The preset in
[benchmark.js](src/web/benchmark.js) is specific to the measured run.
Training trends pool verified counts over all attempts in the selected
window. Use `tests.check_v10 --balanced-replay --source 2400` for the
isolated Boss replay control and Balanced replay comparison.

[boss_stats.py](src/training/boss_stats.py) records optional
`metrics.bosses[2].phases` with downed and revived counts for Test Subject.
It follows the same combat ID through observed reviving states and the
100, 200 and 300 max HP forms of the pinned single-player game. Missing
evidence stays unmeasured. A death while down belongs to the last
confirmed form. Only the final kill counts toward the combat ledger.
Both boss summaries share the same phase counters. Campaign replay
compares phase evidence when recorded, preserving prior rows without it.
See `tests.test_boss_stats` and `tests/ppo_view.test.cjs`.

[check_replay_progress](tests/check_replay_progress.py) reads a V10
checkpoint and its retained V10 starting policy from the active history.
The third development panel uses positions 851–900 in each group with
both areas and draw 73001. Its data stays separate from training and
the final reserved maps.

#### Rotating development maps

At each V10 campaign assessment, [the coordinator](src/ppo_training.py)
also evaluates the frozen actor on a [deterministic panel](src/ppo_checkpoint.py).
Each of the five staged groups contributes ten seeds per checkpoint starting
at position 201. Update 2,500 ends at position 450. Both areas use identical
seeds and draw 73001. [The worker](src/act_worker.py) keeps the existing
verified builds and read lease open but creates separate evaluation-only
workers. The training channels still reject independent evaluation requests.
Never select, train or reset a policy based on the panel.

The `results.generalization` assessment field contains cases keyed by
starting area in panel order. Historical records can omit it. The assessment
transaction binds all reports to the saved actor. A stop or failure leaves
that same update due on resume. The API exposes a separate `generalization`
summary list, `generalization_interval`, progress phase and evaluation
seconds. The [rotation tests](tests/test_ppo_rotation.py) cover disjointness,
identity and invalid cases. [Job tests](tests/test_mixed_training.py)
verify retry before collecting another batch.

The [worker pool](src/act_worker.py) reserves two of the 64 host games
before each paired request and releases one slot only on an explicit
missed target. Failed alternatives retire the host. An ordinary V10 rollout
can reuse the previous paired request's immutable actor bytes on that pipe
with matching version and fingerprint. The next trial rebuilds the policy
and validates the new request and payload normally.

Check [numeric gradients and transfer](tests/test_v10_policy.py),
[replay strata](tests/test_v10_replay.py), [archive and corruption](tests/test_v10_checkpoint.py),
[dashboard lifecycle](tests/test_mixed_training.py) and [backend parity](tests/check_ppo_torch.py).
The [restricted comparison](tests/check_v10.py) checks exact first-batch
equality, repeated interventions, reload and positions 951–1000 of each
independent group in both areas. Those positions are now development data.

#### Mixed V8 training

The [learner archive](src/ppo_archive.py) lists complete states and
exports one verified history prefix. Before replacing a 100-update head,
[the store](src/ppo_checkpoint.py) archives its state, settings and digest
in the same transaction as the next batch. Restore revalidates the learner,
all batches and assessments before publishing a new directory. See
[rollback and restore checks](tests/test_ppo_archive.py). The dashboard's
comparison of recurring campaign checks is descriptive. It does not change
selection, rewards, saves or the evaluation schedule.

New dashboard jobs in both areas can opt into `v9=true`. This preserves the
[V8 actor](src/training/act_policy.py) and the existing Live Play format.
The [checkpoint store](src/ppo_checkpoint.py) pins the learning objective
and constants in schema 14. Resume uses the saved schema. For a warm start,
`from_update` selects an earlier assessed actor from the active run
with an explicit objective (`v9=false` for standard V8).
Omit it to use the latest. Verify the selected policy before collection
and check the parent head, retention and fingerprint again in the first
write transaction. Existing V8 jobs retain their original objective.

[V9 PPO](src/training/ppo.py) uses a 0.00006 learning rate, menu GAE
lambda 0.99, and two legal-action penalties. KL from uniform to the new
policy has weight 0.01. KL from the collector to the new policy has weight
0.5. The [NumPy](src/training/attention.py) and [Torch](src/training/ppo_torch.py)
paths use the selected action for the first seven auxiliary outcomes.
The value baseline and policy remain independent of the sampled action.
Check [gradients and credit](tests/test_v9_learning.py) and
[backend equivalence](tests/check_ppo_torch.py).

[PPOTraining](src/ppo_training.py) accepts `mixed=true` only for a fresh,
expanded action policy job with the relic bonus off. Optional `warm=true` copies the
selected expanded actor through `ppo.initialize` and initializes
the training-only turn projection. Reset Adam and the critic. The first
transaction checks the source run, update and actor digest, and inserts a
new learner. Failure before that save restores the original selection.
On resume the saved environment controls both training and campaign checks.

[Schema 13](src/ppo_checkpoint.py) binds both derived host pins, one prior
run, slot order, uniform schedule and optional source identity. Even slots
use Overgrowth, odd slots Underdocks. Draw 40 primary maps and seven reserve
rounds without replacement from the V8 pool. A failed slot keeps its area.
[The mixed pool](src/act_worker.py) shares 16 workers across two pinned builds
and one replay encoder pool. Each area queues and recycles its own workers.
Its [child mode](src/benchmark_worker.py) accepts V8 and V10 training rollouts and
recurring campaign checks only. Compute per-area counts from restored slot
order before discarding invalid assessments. The original Act 1 panel is
unchanged. See [worker](tests/test_mixed_worker.py), [store](tests/test_mixed_store.py),
[job](tests/test_mixed_training.py) and [native pilot](tests/check_mixed_ppo.py) checks.

The [returning builds](tests/check_linked_build.py) handle
[Punch Off](patches/divine-punch-off.patch) in Underdocks,
[duplicate summoned Gas Bomb death notifications](patches/divine-recovery.patch)
and [Lord's Parasol follow-ups](patches/divine-reward-continuation.patch).
The [Trial patch](patches/divine-trial-confirmation.patch) preserves the
event callbacks and exposes a separate confirmation menu. Cancel must
return to the unchanged event. Confirm requires native abandonment,
zero HP and [matching menu and terminal evidence](src/training/trial_event.py).
Only completed progress counts. The `abandoned` outcome stays separate
from deaths and invalid cases. See [tests](tests/test_trial_confirmation.py).

The [combat patch](patches/divine-thorns.patch) checks native room completion
when Fabricator dies on its own turn and then summons a living minion.
[The pilot](tests/check_act_pilot.py) verifies the summon, ledger and
reward boundary without awarding the bot as a kill. Test Subject can be
reviving on turn one. Battleworn Dummy can finish before a player decision
only with the corresponding selected setting, initial roster and verified
defeat. See [combat ending checks](tests/test_campaign_endings.py).

The [opening loss patch](patches/divine-opening-defeat.patch) permits
a native loss during map entry before a first player decision in a
monster or elite fight. The previous player must be alive. Check the
first turn, zero HP, a living enemy, no outstanding prompt, the opening
roster and the completed native ledger. No action is fabricated.

The [Underdocks patch](patches/divine-giant-reset.patch) observes a
Waterfall Giant HP reset after its death event. Reconcile that event
only for an Act 1 boss end-turn loss with the matching two-member roster,
observed reset, terminal HP and player death. The native state is
untouched. [Probe tests](tests/check_defeat_probe.py) exercise this
lifecycle and reject incomplete evidence.

Each mixed batch binds its host pair. Legacy schema 13 batches without
the field retain the original pins. The loader checks the historical
`PRE_TRIAL_HOSTS`, `THORNS_HOSTS` and `OPENING_HOSTS` for older rows and allows one-way advancement to
the current hosts. The intermediate `TRIAL_HOSTS` is a build check only.
Failed rollout slots
log scheduler-owned map, draw, area, actor digest and replacement.

#### Isolated learning experiments

[Matched arms](tests/check_learning.py) use their own directory, 40
verified mixed campaigns per update, the same starting learner and the
same run ID for scheduling. Each arm varies one part of V8. The rate arm
uses 0.00003. The outcomes arm conditions the first seven predictions on
the selected action. Branches add a randomized intervention. None of these
CLI modes is a dashboard setting. See the [regression study](notes/mixed-regression.md).

Only the mixed V8 rollout path accepts `ppo-pair-v1` on a training map.
For four slots per area, [the worker](src/act_worker.py) reserves two
campaigns from that lane's lifetime budget. The [pair collector](src/campaign.py)
first completes an ordinary campaign. A separate draw selects a nonforced
decision by geometric sampling with mean 160, before the first action.
When reached, replay from the same seed and action RNG. Verify the trace
through the current state (including forced steps), legal slots and
sampled action before exchanging that action for a uniform legal alternative.
The policy still consumes the original RNG draw and samples all follow-ups.
An incomplete alternative retires the worker and supplies no extra credit.
An incomplete control follows the normal reserve procedure.

[The replay check](src/training/counterfactual.py) validates the second
terminal case and packet with the same actor, map, draw, projected history
and legal intervention. Only the original trajectory supplies PPO ratios,
returns, value regression and prediction labels. A separate gradient uses
the signed terminal fitness difference in integer tenths. At one row,
subtract `4 tanh((original - alternative) / 1000)` times the log probability
ratio of those two actions from the loss before minibatch averaging.
The shared normalizer cancels. Equal outcomes give zero. This is an
experimental auxiliary objective and does not change game rules or rewards.

The experimental `ppo-prompt-v1` protocol pairs eight slots per area at
the lower learning rate. A [separate sampler](src/training/counterfactual.py)
chooses a prompt kind and occurrence from the draw before play. Half of
draws in expectation select a rest in any act. One quarter each target
Act 2 and Act 3 combat. The geometric occurrence has mean two for rests
and 45 for combat actions. Count only nonforced decisions of the chosen
kind and act. A missing prompt contributes no paired term. Selection
never reads HP, action identities or future outcomes. The alternative
remains uniform among the other legal choices.

The parent independently locates the chosen prompt from the original
verified packet and checks the new version in the paired checksum.
Combat reports compare the map prefix through that room and both observed
fight results. Only the signed fitness difference enters the paired loss.
The [prompt analysis](tests/analyze_prompts.py) separates Heal versus Smith
from other rest pairs, stratifies by HP after collection and can vary
visible HP on archived menu copies. This never contacts the game. See
[prompt tests](tests/test_analyze_prompts.py) and the [replay protocol
checks](tests/test_counterfactual.py).

[Survival analysis](tests/analyze_survival.py) uses the [verified learners
and frozen cases](tests/analyze_learning.py) from each experiment. Compare
common valid area and seed pairs, preserving pre-boss deaths and boss entry
measurements. Reject mismatched sources, repeated run IDs or inconsistent
training slots. Check the action RNG schedules before starting independent
replications. See [reproduction](notes/mixed-regression.md#matched-training-experiment)
and [tests](tests/test_analyze_survival.py).
See [protocol checks](tests/test_counterfactual.py), [lane tests](tests/test_mixed_worker.py)
and [NumPy and PyTorch comparisons](tests/check_ppo_torch.py).

#### Player history in frozen evaluation

The [PPO evaluator](src/ppo_evaluation.py) passes `returning_area` into
`act_worker.prepared`. Original PPO runs and their routine campaign checks
use the zero-run Overgrowth host. A larger seed pool leaves
`UnlockState` unchanged. Compare `first_area`, `prior_runs`, `campaign_host`,
model identity, maps and draws before combining reports. See the
[frozen commands](README.md#frozen-ppo-evaluation) and
[measured differences](notes/plan.md#returning-player-evaluation).

For `--returning-player`, [the build](tests/check_linked_build.py) checks
the standard campaign source first, applies the [one-run profile patch](patches/divine-returning-player.patch),
then verifies a separate source pin. Only the prior run count in
`UnlockState` changes. The [parent](src/act_worker.py) and
[restricted child](src/benchmark_worker.py) both reject training and
recurring assessment requests on this pool. The frozen report includes
`prior_runs` (0 or 1) and the corresponding `campaign_host`. The original
training host, checkpoint identity and simulator rules stay unchanged.

The frozen worker option `returning_area` selects the returning-player
host for Overgrowth or the [additional Underdocks patch](patches/divine-underdocks.patch).
The default `None` retains the historical campaign. The build verifies
each intermediate source, including the Overgrowth returning-player pin
before applying the Underdocks patch. Underdocks has separate pins for
the environment and death observer. The observer accepts one repeated
death notification from a confirmed dead, zero-HP, original Waterfall
Giant. A third notification, subsequent revival, changed identity or
conflicting life evidence rejects the trace. Run
`python -B -W error -m tests.check_defeat_probe` for all three ledgers.

#### Campaign scores and worker lifecycle

Graph `avg_fitness` and `max_fitness` in chronological order, in displayed
points (divide by ten and by the map count). Both are derived from all completed network totals
on load or commit. Champion `fitness` is not necessarily the maximum because
clears rank first. Never fill legacy scores with zero or graph partial batches.

`src/act_worker.py` sends exact weights to up to 16 restricted campaign
workers or 17 Act 1 workers. The read lease precedes build verification
and lasts through worker shutdown. Pooled requests use a bounded header
and the version's exact payload size, or a verified reference to the
previous immutable snapshot on that pipe. For Act 1 populations the draw,
slot, version and digest must match. A fresh policy is constructed and
verified for each game. The scheduler uses steps from the last complete
matching panel to start long games first. Idle workers can take either
map. Mixed campaign queues, pair assignments and retries are separate.
Reset only after confirmed end, at most 64 trials per host. Only the initial
map graph is reused: verify its hash, fresh player, path and RNG. Hash the
full native observation before sending just the hand from the combat piles.
During live combat the diagnostic score projection carries only identity
and coordinates. Retain the complete projection at terminal checks.
Worker copies freeze embedding tables for read-only lookup reuse. The
policy still sees the current inventory, path and legal actions at each step.
Verify the model digest and terminal evidence before publishing.
The pilot cross-checks permanent deck, upgrades, relics and HP against the
terminal observation. Never reconstruct inventory from starter cards.
All parents play every scheduled seed on action draw 20000 + generation +
1000 times the retry index (0 through 3). Rank
by (boss clears, fitness in tenths), using the same seeded tie shuffle for
history and breeding. See [reward evidence](src/training/act_reward.py) and
[breeding](src/training/act_genetics.py). Record the winning parent, not its child.
Only complete training matrices can breed. [Frozen holdouts](src/holdout.py)
use separate SPIREVAL00..49 maps and never update the training store.
Read the latest local holdout.json at dashboard startup only for the same
run. An interrupted worker invalidates that attempt; recycle the worker
before continuing. Do not replace unsupported seeds or rank on holdouts
when breeding. See [instructions](README.md#unseen-maps).

[`measurements.py`](src/measurements.py) evaluates committed champions at
25-generation intervals on the Act 1 holdout pool. It validates the draw,
host, run, generation, weight digest and 50-map coverage before surfacing
a report. The separate files and failure status are observational only.
Cancellation leaves the completed generation intact. The next continuation
retries a missing evaluation at the current boundary.
The job opens this separate pool on demand and reuses it until failure or
shutdown. The native watchdog pauses between pooled requests and runs for
each trial and close. Old host pins are accepted only for historical data.

`Checkpoints.save` writes the new population before dropping the old table
in the same transaction as champion and active metadata. The database thread
inserts children in slot order while three threads pack and hash weights.
New databases use 64 KiB pages. Existing databases keep their page size.
`tests.check_campaign_speed` runs the dashboard training job on a temporary
backup and checks reload, campaign digests and an optional worst-case limit.

The pilot records [campaign metrics](src/training/campaign_metrics.py)
after each verified transition. `validate_training` checks counters against
the full route. `act.metrics` covers only completed cases with evidence in
the requested generation. Legacy rows have no metrics. Snapshots are taken
on room entry and each relic counts once per act for clear rates. These
counts never enter features, masks, scores or selection. Historical replay
still compares all recorded fields. See `tests.test_campaign_metrics`.

`Checkpoints` commits champion weights, trial summaries and the active
offspring in one local SQLite transaction. Only the active population is
resumable. Schema 1 cases are bare lists, ranked by kills only. Schema 2
stores cases and diversity in the checksummed payload. Schema 3 records
the sequential card policy and matching host pin. Schema 4 adds shuffled
pairs. Schema 5 pins campaign mode and multi-act scoring. Schema 6 supports
six living enemies in campaigns. During combat only, the first menu inputs
hold enemy six's identity, powers, intents and stats. Menu outputs 0–9
target it by hand slot and 10–14 by potion slot. Use the full input vector
even when no legal action targets it. The first five enemies, network shape
and historical weights are unchanged. The campaign host also skips the
missing debug audio call in Doll Room's opening hook so the native event
can initialize its options. Amalgamator's continuation can request the
screen-shake receiver after the event's initial presentation scope ends.
Only that event's nested callers get the existing placeholder for
`NGame.Instance`. Card selection and deck changes still run natively.
Schema 7 pins the schedule and policy version for experiments. Each
checksummed record includes both flags even before map counts change.
Schema 8 binds `species-v1`, the population size, schedule, policy and
lineage state. [Species breeding](src/training/species.py) samples 256
weights per tensor at most and initially finds up to floor(sqrt(N))
founders by genetic distance. Descendants stay in their own contiguous
family blocks. After ten generations a block of at least eight may split
if the farthest child differs from the surviving representative by more
than 0.06 RMS and each side has at least two members. IDs never recycle.
Rank by the same complete results and seeded tiebreak as the champion.
Use the top half of each group rounded up. Each surviving family copies
its best member first. The global champion always takes slot zero.

Schema 11 adds `archive-breeding-v1`. Bind the archive flag into each
experiment record. Publish the saved schedule and the fresh schedule separately.
At width three, rotate around a 20-map permutation for 20 generations.
After species breeding, [archive breeding](src/training/archive_breeding.py)
uses a separate RNG seeded by run, generation and 11. Keep species elites,
reconstruct three-generation descendant targets from qualified history and
verify policy hashes before loading historical parents. Origins identify
archive tiny, archive small and explore slots. The displayed species is the
receiving family. See tests.test_archive_breeding and tests.test_species_campaign.

History also includes bottom_fitness and top_fitness in mean per-network
total tenths for the lower half (rounded down) and top tenth (rounded up).
Optional [boss measurements](src/training/boss_stats.py) follow boss_result
verification and aggregate into act.metrics.bosses. Preserve legacy replay
when the saved trial predates these fields. See tests.test_boss_stats.

Schema 10 enables mean fitness first for selective species runs. Rank shared
generation scores as (fitness tenths, clears) for both winner and family
selection. Keep raw ledger totals in their original order. Before breeding,
[qualification](src/qualification.py) tests the winner on all 20 training
maps at draw 84001 via the restricted worker scheduler. Store the panel
inside the signed generation record and validate it on load. Publish
`act.selective` and `history[].qualification` (maps, summed fitness tenths,
summed clears). Archive, bonus, frozen selection and Live Play compare
qualification means, then clears, retaining incumbents on ties. Resumes
preserve the objective that generated the checkpoint.

Schema 9 adds `top-ten-v1` to species runs. [Champion selection](src/training/champion_archive.py)
deduplicates policy hashes and ranks generation winners with comparable_score.
The first successful schema 9 commit prunes only the active run. Evicted
rows store NULL model, the policy hash and a checksum binding it to the raw
trial record. Verify old assessment headers against this identity. The
latest parent is also recoverable from the checked slot-zero clone for
immediate assessment. A first-time breakthrough can increase the winning
parent's small-mutation draw weight for one breeding cycle.

The simulator dashboard publishes ordered `act.live_play.top_generations`
and `history[].weights_saved`. Local same-origin POST `/api/live/play`
accepts exactly integer `run_id, generation, network` for a listed champion
or `run_id, update` for the latest or an earlier assessed PPO actor.
The Live Play picker and launch guard require `history[].action === true`
for PPO, so only saved V8 actors are offered.
The server checks for an open game and a busy simulator, then starts a
companion thread. The launcher rechecks the selection and game build.
`src.ppo_checkpoint.Checkpoints.load_actor` verifies the active run in
one read-only transaction and freezes the requested weights. The latest
learner is replaced on continuation. Only assessment intervals retain
separate actor blobs in `batches`. Back up the [complete store](notes/handoff.md#resume-safely)
before advancing an intermediate baseline. PPO supports Observer 0.6.0,
0.7.0, 0.8.0, 0.8.1, 0.9.0, 0.9.1 and 0.9.2. Versions 0.7.0 and later project V6 offer details and
next room types. In 0.8.0, `CardPilot.TickCombat` binds the current top overlay,
selection task, exact card instances and legal controls. Generated cards and
discard or exhaust choices share the existing policy. `Pilot` keeps the parent
card or potion locked until executor completion. A stalled selector emits
`waiting_prompt` in optional audit logs. Its audit session uses `update` in place of the Campaign
generation and network. No launch from forwarded traffic.
Check tests.test_ppo_training, tests.test_champion_archive, tests.test_dashboard, live.test_launch
and tests/live_play.test.cjs.

Fitness sharing averages tied population percentiles over members, then
over up to ten generations. Cube that average for proportional allocation
by highest averages. Reserve two slots for new species through age ten
and at least one for the global champion's species thereafter. Compare
adjacent five-generation windows for each species to adapt its mutation
strength. These thresholds are experimental. The dashboard publishes
`history[].species` and `species_id` for species runs and `detail.members`
only on completed generations. Each species profile uses
`campaign_metrics.species_profiles` to pool the same generation's trials
by network slot. The chart compares opportunity counts across all acts,
Act 1 depth and boss results, and final deck sizes. The dashboard
computes percentages after pooling counts. Profiles never enter breeding.
`_lineage` stays internal. See
`tests.test_species`, `tests.test_species_campaign` and `tests/trial_progress.test.cjs`.

The shared Act host handles the verified Dense Vegetation fight as one
map node, including reward completion before leaving its parent event.
Campaign Crystal Sphere suspends native screen presentation and passes
the visible fog grid, tool and remaining divinations through existing
event menu slots. The same policy chooses a tool and covered cell on
each turn. Native code processes clicks, payment and rewards.
`tests.test_event_regressions` checks menus and transitions. Historical
host digests are valid only for reading old records and reports.

Checkpoint reload and frozen reads share `decode_record`. The prior
schema 6 pin remains readable. Load only explicitly
recognized older specifications and never recompute past scores. The prior
schema 3 host differs only in Demon Form animation handling. Suppress
`NDemonFormVfx.Create` only, never power application or turn effects.
For failures, use the dashboard's generation, network, seed and draw to
replay a trial on a checkpoint copy. Inspect the first worker traceback
in server stderr, not just the parent process's closed-worker error.
Keep native traces and local paths out of HTTP responses. Legacy rows may
precede modern rows, never follow them. The first modern score starts
the temperature schedule. A failed fresh run before its first commit restores the previous
run. Do not change `SPEC` or the host pin without a checkpoint migration
or an explicit backup and fresh start. Test with `tests.test_act_worker`,
`tests.test_act_training`, `tests.test_act_genetics`, `tests.test_act_reward`,
`tests.test_act_speed` and `node --test tests/trial_progress.test.cjs`.
Run the [native A/B](README.md#act-1-performance) separately.

### What evolves

[Two-room training](README.md#simulator-training) is a separate experiment
from Act 1 and the synthetic demo. GET `/api/benchmarks` includes `training`;
all job types share one slot. POST `/api/training` with the current
`run_id` and `generation`, boolean `fresh`, and integer `generations` (1-100,
or the remaining capacity if continuing). For a pending holdout or
`/api/training/cancel`, send only `run_id` and `generation`. Stale IDs or
generations conflict. The old generation-only request targets run 0 only.
The server passes actual weights to restricted workers; the network ID
is now a slot, not an initialization seed, for training cases. Each worker
confirms a digest of the policy used. The parent checks event counts,
opening hashes and a complete matrix before calling `evolution._breed`.
Only enemy points rank these policies. The holdout never selects parents.

The active local binary checkpoint contains a SHA-256 checksum, canonical
JSON header (schema, build, policy version, settings, metrics and openings),
then 25 fixed-size little-endian float64 policies. No pickle. Only replace
it atomically on complete batches. Schema 1 is the original run 0 (initial
seeds 0-24). Schema 2 stores the random run ID; reconstruct the initial
population with `_initial(run_id)`. A fresh baseline archives the old
checkpoint before replacing it; failure or cancellation before that commit
restores the old population. Treat incompatible data as an error,
never as a new population. Mutation and draw streams derive from generation;
an interrupted block retains the last committed offspring. A pending
validation takes priority over more breeding. Bump the schema for changes
to layouts, selection, RNG or experiment semantics.

Schema 3 adds `matrices` keyed by generation number as a string, `baseline`
or `validation` (only the latest completed holdout). Old summaries remain
readable; missing matrices are unknown. Optional `replayed_through` labels
verified reconstructions, not original recordings. GET `/api/benchmarks`
returns one `training.detail` at a time, live if running, otherwise the last
training batch. Append `?generation=1`, `?generation=baseline` or
`?generation=validation` to pin a result. The worker validates individual
cells before publication and commits complete batches only. Cells use
the two-room starter inventory verified at reset plus the checked card
delta, including upgrades. No deck changes or relic rewards beyond this
subset are supported; never apply that shortcut to Act 1 or screenshots.
Generation rows evaluate parents, not their offspring. Test with
`tests.test_dashboard`, `tests.test_linked_training` and `tests.test_worker_weights`.

For the original offline Act 1 scoring contract, create a fresh `ActOneTrial` per policy and scenario. On each
verified final enemy death, call `confirm_enemy_defeat(fight=..., combat_id=...)`.
Use a run-local fight ordinal and that enemy's numeric ID, not its model
name. New defeats give +1, duplicate reports give 0. Set `boss=True` only
for a verified final boss defeat, not an add or an ordinary room clear.
The flag is required for a clear but cannot prove act history by itself.
Call `finish(cleared=True)` for a verified full clear or `finish(cleared=False)`
on confirmed player death. Death preserves earned points. Never close a
trial with missing evidence. The caller must verify the entire death feed;
the linked probe is verified only for the two fixed routes. A disappearance, escape, temporary death,
phase change or room clear is not evidence of a final enemy defeat.

Pass `next_generation(population, act_trials=rows, rng=rng)` one dictionary
per policy mapping the same scenario IDs to completed trials. More total
clears always wins; with equal clears, more total enemy points wins. Exact
ties use the seeded shuffle. Neither score is a policy input. These are
offline contracts; the dashboard uses the pilot's linked boss check,
enemy ledger, progress fitness and a separate adaptive breeder.

`evolution_smoke.run_experiment()` uses a synthetic hidden pair of choices.
It does not simulate card effects. Every network faces the same trials in a
generation. `next_generation()` takes a complete boolean matrix indexed by
policy and trial. Only total wins select parents in this demo. Ties are randomized, elites
are copied unchanged, and independent offspring inherit mutated weights and
biases. Opening matches are diagnostic only. An interrupted trial must not
be cast to `False` or included as a loss.

`training/smoke.py` separately tests gradient learning through
`NeuralPolicy.update()`. Evolution never calls it. Neither experiment
measures game win rate. Even real first-fight results cannot measure an
opening bonus that applies only after that fight.

## Verify a change

Run from the repository root using the same Python environment as pip.
The CLI runs as a script; tests and learning experiments run as modules.
For example, after changing a card reader:

```powershell
.\.venv\Scripts\python.exe -W error -m unittest tests.test_titles tests.test_cli tests.test_observations -v
.\.venv\Scripts\python.exe -W error -m unittest discover -v
```

Add a failing example before a fix. Pair a positive case with an obscured,
unknown or misleading one. Check abstentions separately from wrong readings.
For model changes test legal choices and learning signals, not a "best" move.

Use [the baseline commands](AGENTS.md#reproduce-the-baseline) for replay,
learning checks and the optional desktop check. `tests/ironclad-01.json`
holds manual expectations, never detector inputs. Two views of one hand
and resized copies are not independent runs. Report missing samples and
distinguish unit tests, replay evidence, synthetic learning and live results.

When changing an interface, update its producer, consumers, focused tests
and this guide together. Keep measured results in the plan and user-facing
commands in the README. Follow the [GitHub workflow](AGENTS.md#github-workflow)
for staging, review and push.
