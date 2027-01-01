# Spire Slayer

New to the codebase? Start with the [current handoff](notes/handoff.md)
and [code bible](CODE_BIBLE.md).

**Current results.** On [1,000 matched simulator campaigns](notes/forecast-2500.md),
Forecast update 2,500 reached Act 3 in 579 and won 69. Focused update
2,000 reached Act 3 in 459 and won 23. Forecast blocked less often
with an estimated finish available, took gold less often and rested
more often at full health. See the [next experiments](notes/next-steps.md#before-the-next-training-run)
for live checks and follow-up work on reward menus and final bosses.

Spire Slayer is a Python project to build an AI that can win a single-player
run of Slay the Spire 2. It captures the game, replays local PNGs and reads HP,
energy, starter card titles, costs, slot numbers and some enemy intents on an Ironclad
combat screen. This screenshot reader sends no game input.

The separate [Spire Observer campaign pilot](live/README.md) uses a
frozen model for solo Ironclad decisions. On the game PC, open
[Live Play](http://127.0.0.1:8766/#live) and click **Launch game**.
The PPO tab shows the active V8 or V10 policy and defaults to its latest saved update.
Pick an earlier evaluated checkpoint or switch to **Campaign** for the top ten
champions. Keep the server running during play. The standalone
`live\Play.cmd` keeps its Campaign default.
Start a Standard Ascension 0 run and press F8 at the opening. F8 pauses
or resumes the run. F7 and F9 adjust the move preview delay.
For a supervised V8 test, use the [PPO audit command](live/README.md#optional-decision-log).
[PlayWithAudit.cmd](live/PlayWithAudit.cmd) launches a Campaign champion
with route planning and a private log. See the [live V8 results](notes/plan.md#live-v8-audit).
With Spire Observer 0.6.0 through 0.9.2, the map highlights the next room in gold and
the rest of the planned route in turquoise. F8 pauses for inspection.
The mod also reports the purpose of supported card pickers to v4 champions.

The [campaign](#three-act-training) trains Ironclad on Standard, Ascension 0,
from Neow through death or the Act 3 boss. The isolated simulator supplies
legal actions. The policy learns from outcomes, not the screenshot reader.
Restricted native trials have cleared all three acts. See the
[training and evaluation results](notes/plan.md#ppo-training).

## Setup on Windows

Run from the repository root with Python 3.11+ (tested on 3.13). Create the
environment once, then install dependencies again whenever requirements change.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

<a id="act-1-training"></a>
## Three-act training

Open [Simulator](http://127.0.0.1:8766/#simulator) using the
[Windows simulator setup](#simulator-benchmark). Choose **Campaign** for
population training. [**PPO V8**](#ppo-training) trains a single policy.
Choose **Start training** or **New run** for 25, 50 or 100 Ironclad A0 networks.
**Continue** uses the saved offspring and original training settings. Enter
up to 1,000 generations total per run. Allow space for the full offspring
population and trial history, especially with adaptive maps.
**Stop** discards the incomplete generation. A restart never starts work.
For a longer continuation choose **Continue > 400 generations**, check the
target, then **Continue training**. This adds 400 to the saved generation
without replacing the population.

**New run** defaults to 50 networks, 500 generations, adaptive maps,
learned embeddings and the reward curriculum. This gives 120,000 population trials,
10,000 qualification trials and 20 Act 1 assessments of 50 games each.
Use **New run** to train a v4 policy. The first successful save replaces
the resumable population. **Continue** preserves the old model and schedule.

- **Adaptive map count** is on by default. Turn it off for two rotating
  maps throughout. Both modes give every network the same maps and action
  draw. Three-map batches rotate through a shuffled list of 20 maps three
  times before reshuffling. No batch repeats a map.
- **Learn card and relic embeddings** is on by default. It lets the network evolve how
  it represents each card and relic across the deck, hand, inventory,
  shops and choices. It learns from outcomes alone. Turn it off to use
  the original fixed identity features.
- **Shared menu scoring and reward curriculum** requires learned embeddings.
  This uses the same weights for an option in any slot. Known card operations
  such as gaining, upgrading and removing cards have separate inputs.
  Skip stays available when legal. During generations 1–10 the trainer
  counts fights following optional rewards on each training map. For
  generations 11–100 it alternates five generations on the ten maps with
  the most such fights and ten generations covering all 20 maps. Uniform
  counts keep the ordinary rotation. At generation 101 the normal schedule
  resumes. This changes map exposure only. No reward is paid for taking
  or skipping a card. Disable the setting to use the v3 embedding policy.
- **Hybrid learning** is experimental and off by default. Leave both
  learned embeddings and the reward curriculum on to enable it. Each
  network plays two practice games on the same training map with different
  random draws. The difference in fitness drives a small update to the
  network's output layer. Ties leave it unchanged. The trainer freezes
  those weights, scores all networks on other maps, then breeds the next
  generation. Practice adds 50,000 games to a 50-network, 500-generation
  run. The [first matched comparison](notes/plan.md#hybrid-training-experiment)
  favored evolution alone on average floor reached.

| Adaptive generations | Maps per network | 25 networks | 50 networks | 100 networks |
| --- | ---: | ---: | ---: | ---: |
| 1–100 | 2 | 50 | 100 | 200 |
| 101–250 | 3 | 75 | 150 | 300 |
| 251–400 | 5 | 125 | 250 | 500 |
| 401–1,000 | 10 | 250 | 500 | 1,000 |

The last three columns count scored population trials per generation. Practice,
qualification, retries and [assessments](#unseen-maps) are separate. Continuing an old run
keeps its original map schedule and breeding rules.

The same network chooses at Neow, navigates the map, plays fights and makes
room and reward choices. A single jump in fitness may reflect easier maps.
For a repeatable timing check, run the following in PowerShell while training
is idle. This uses a temporary database and includes retries, breeding and
saves. It reports actual act reach, not a projection of Act 3 speed.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_act_speed --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --campaign-generations 12 --population-size 25 --reward-curriculum
```

Add `--hybrid` to include practice. To compare both modes at equal cost in
games, use the isolated pilot below. It plays 1,680 campaign games per
mode and evaluates each frozen champion on the same 50 unseen Act 1 maps.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_hybrid --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --run-id 7
```

Each trial continues until death or the Act 3 boss result. New species campaigns rank models by mean
fitness per map, then total boss clears on those same maps. Fitness sums
across acts within each map and awards +10 per completed floor, +3 per confirmed kill,
+15 per won elite node, +30 on boss entry, +200 for a clear. A lost
fight earns up to 10 more for the fraction of initial HP removed from
surviving enemies. Kills don't also earn damage credit. No points for
individual actions. Old generations retain their original kill ranking.

**Dynamic species** are enabled on new dashboard runs. Networks are
grouped by sampled weight distance. A family can split as descendants
diverge. The top half of each species (rounded up) can reproduce. Each
surviving species keeps its best model. Other slots can receive local
mutations, crossovers or descendants of archived champions. Relative performance over
the last ten generations determines how many slots a species receives.
New species have ten generations of protection. Mature species can die
out. The overall champion always survives. Each species adjusts its own
mutation strength as its relative performance changes.

**Species population** shows how the fixed population is divided at
each completed generation. Hover, tap or use the arrow keys to inspect
the table. **Latest** returns to the newest generation. Colors and IDs
follow lineages within a run. The table shows the parent, birth generation,
population, mean fitness per map, total boss clears and mutation multiplier.
Weight distance does not establish that two species play differently.

Choose a species in the table to compare how its models played against
all others, or select a second species. The comparison uses completed
trials from the same generation. Elite choices exclude forced fights.
Relic reward and shop counts use separate opportunities. Larger decks
can reflect longer survival. No comparison influences selection.

**Continuing a pre-species checkpoint** keeps the original 25 networks
and breeding rules. Three elites survive unchanged. From the top six, create ten small
mutations, five large mutations and four two-parent crossovers. Three
completely new networks enter every generation. A record cools mutation
strength by 20%; five generations without a record raise it by 50%
(range 0.5 to 2 times normal). This is adaptive mutation, not probabilistic
acceptance of worse solutions. Diversity estimates variation in sampled
weights; it doesn't measure how differently the networks actually play.
After two scored generations, **Mean fitness** and **Highest fitness** plot
the average and maximum network scores for each generation. Adaptive
history, trends and mutation records compare scores per map. The large
number is the latest value; the peak label marks the best value across the
run. These are training results, not holdouts. In older runs the highest-scoring network
can differ from the champion because boss clears took priority.

In **Champion history**, tap a column header to sort highest first, or
tap it again to reverse. **Gen** restores newest first. Fixed runs show
totals across seeds. Missing legacy scores sort last in either direction.
Select a map cell or **View maps** for that generation's winner.
Switch seeds to compare the opener, route, final permanent deck (including
counts and upgrades) and relics. A slot number is local to one generation.
The network picker also lets you inspect every other network. Descriptions
are display-only summaries, not game text or policy inputs. Unknown effects
stay unavailable. References: [Neow](https://slaythespire.wiki.gg/wiki/Slay_the_Spire_2%3ANeow),
[Guilty](https://sts.wiki/cards/guilty), [Neow's Fury](https://sts.wiki/relics/neows-torment),
[relics](https://teemo.dev/game-design/slay-the-spire-2/wiki/relics/) and the card sources below.

**Elites and relics** shows optional elite choices, forced encounters,
elite wins, relic rewards taken and skipped, shop purchases, average relics
on room entry and act clears by relic. These statistics are available for
newly completed generations. A relic associated with more clears may simply
be more common in runs that survived longer. Choosing an elite and collecting
a relic give no extra points. The existing reward for winning an elite remains.

The local `runs/simulator-dashboard/act-training.sqlite3` stores every trial
summary and the active offspring. Species campaigns retain weights for
the ten best distinct generation champions. In a new run, each generation
winner plays 20 additional trials on the same 20 training maps with a fixed
draw. Live Play and breeding use qualification mean fitness, then act clears.
Exact ties favor incumbents. An incomplete panel prevents the generation
from saving. Resuming a pre-qualification campaign preserves its original clear-rate,
mean-fitness and recency order without qualification. SQLite can reuse released pages without shrinking the file.
Only retained weights support historical replay.

New 50-model runs reserve five slots for broad exploratory mutations.
Once ten distinct champions qualify, ten slots normally go to tiny and small
mutations of archived champions, leaving 35 ordinary species slots. Reserve
3 descendants for a new top-ten entrant, 5 for a top-three entrant, 7 for
a record and 12 for a record at least 10% higher. These counts include the
exact champion. Targets scale with population and halve, then quarter, over
the next two generations while retained. Newer records take priority when
the 24% cap binds. Repeated weights do not restart bonuses. Older selective
runs retain their one-generation weighted parent draws. Independent
assessment results never affect ranking.

Compare the generation best, top tenth, mean, bottom half and qualification
fitness per map on the population chart. Choose raw values or trailing
10- or 50-generation averages. Boss encounters for the selected generation
show attempts and wins by act and boss, HP, relics and decks at entry,
energy remaining on explicit end turns and net HP removed for a single
starting enemy. Missing observations from older runs stay blank. These
measurements do not change rewards or policy inputs.

Starting a new run switches the visible history and replaces the
resumable population on its first successful commit. Older champions remain
in the database. Back up the database with the server stopped to keep an
old population resumable. Two-fight checkpoints are independent.

For multi-card prompts the network picks one card at a time. It sees previous
picks and can finish once the minimum is met. This supports up to 127 cards
without enumerating combinations. Continue an existing run normally: the
saved weights still fit and earlier generations keep their original scores.

Campaigns support Dense Vegetation, Act 2 Lantern Key and Act 3 Battleworn
Dummy fights, Test Subject revivals, Crystal Sphere tool and tile
choices, Doll Room choices, Amalgamator card combinations, independent
card drafts in a single room and up to six
living enemies. Act 1 assessments also handle Dense Vegetation. Use **Continue** with
existing campaign weights.
Unsupported decisions or missing evidence
stop training without scoring the partial generation. A 17-generation continuation on an isolated checkpoint copy
reached Vantom on SPIRETEST2 and lost. In a later run, a continuation from
generation 100 beat Vantom on SPIRETEST2 at generation 102, network #17,
with 8 HP remaining. This was reproduced in isolation, not in the live game.

### PPO training

Before changing the active run, [preserve the baseline](notes/handoff.md#resume-safely).
Only the latest update and assessed actors from the active run are selectable.
The local backup of update 1,976 includes the entire optimizer. This update
falls between assessments and will disappear from the active picker on save.

Open [Simulator](http://127.0.0.1:8766/#simulator). Choose **Start training**
for a first run, **Upgrade to V8** for a saved V7 learner or **Continue**
to keep the saved objective and optimizer. **New run** starts from scratch.
Versions before V7 cannot upgrade directly. The dashboard leaves the
separate Campaign population alone. **Live Play** lists the latest
update and evaluated action policies in the current run, newest first.

**Warm start** is available on expanded V8, V9 and V10 runs. Choose the latest
or an earlier assessed policy in **Source checkpoint**. It copies that
policy into a new run at update 1, resetting the value
estimates, turn projection and optimizer. Confirm **Start new run from policy**.
After the first save, use **Continue** to resume that run. Starting fresh also
defaults to **Returning · both areas** and offers **Original · Overgrowth**
for V8 reproduction. The player history is fixed for the life of the run.

**Training objective** offers standard V8 (0.0001), lower-rate V8
(0.00003), experimental V9 (0.00006) and three V10 objectives (0.00003).
Warm starts from V10 keep the V10 architecture. New runs default to standard V8.
V9 uses the same V8 policy format in Live Play. During training it predicts longer-term
outcomes for the action taken, carries more credit across room decisions,
and discourages both premature loss of legal alternatives and abrupt changes
in the policy. No move receives a scripted preference or extra reward.

Returning players have one prior run. Each update uses 20 Overgrowth and
20 Underdocks games, uniformly sampled from 8,000 maps. Only the Underdocks
half has the Underdocks epoch unlocked. The native game generates rewards.
There are no targeted revisits or relic bonus. Replacements stay in the
same area. **Results by starting area** shows training and the latest
100-game campaign check, split 50/50. The separate 50-game Act 1 check
every 25 updates retains introductory Overgrowth rewards for historical
comparison. Use the campaign check every 100 updates and
[independent panels](#frozen-ppo-evaluation) to assess transfer.

The default 100 expanded updates starting at a multiple of 100 run 4,000
training games, 100 campaign evaluation games and 200 Act 1 evaluation
games before retries. In the original environment **Expanded training** draws 40 distinct maps per
update from 8,000, with up to eight Act 3 revisits. All campaigns start at Neow.
If a native worker fails, only that slot retries on up to seven reserved
maps. The policy stays fixed until 40 complete campaigns pass validation.
Turning expanded training off restores two games on each of the original
20 maps and the original credit assignment.
Proximal policy optimization (PPO) trains the whole network, including the
learned card and relic representations. A value estimate helps assign
credit to earlier decisions. All versions use the same campaign fitness
and choose among verified legal actions. Expanded training
credits noncombat choices across intervening fights. The optional relic
experiment adds two points to the learning target for a confirmed
skippable relic pickup. It defaults off and leaves reported fitness unchanged.

**Job timings** appears when you start or continue training. Expand it to see
the first update, later updates, throughput, simulator setup, evaluation time,
and CPU and GPU use. System counters include other applications. GPU usage
tracks the busiest engine. Missing readings appear as dashes.
The worker breakdown includes separate host stages such as playing cards,
ending turns, building maps and computing state hashes. These are totals
across concurrent workers within **Host processing**. Paired replay now
includes the original game and each completed alternative. Their simulator
times are also shown separately. The slow-choice and turn-end rows show how
many calls took at least 10 ms and the time spent in those calls. Counts and
times are averages per saved update. These rows overlap the stage totals.

Use **Time per update** to see what delayed a save. The campaign workers
and replay encoders run concurrently. Only the wait for unfinished replay
after the last campaign adds to wall time. Combined worker times can exceed
the update duration. The estimate uses up to ten recent warm updates and
flags pending evaluations whose duration is still unknown.

Each request starts a new timing summary. The dashboard keeps it until the
next job or server restart. Detailed measurements remain in
`runs/simulator-dashboard/ppo-performance.jsonl`, grouped by run and UTC
start time. No profiling data is written into the learner.

**Training trend** shows fitness, progression, decision rates or learning
metrics for the last 25, last 100 or all updates of the current model. Batch outcomes precede the
learning step. **Training breakdown** pools counts over the same window and
compares against the previous full window in percentage points. **Held-out
maps** spans all checks for this model. A gap means no valid games. The
pre-upgrade view gives way to V8 data after its first save.

**Bosses, cards & relics** follows the training window or shows the latest
held-out full campaigns separately. The Act 2 and Act 3 boss reach trends
use all training games as the denominator. Each boss win rate uses only
games that reached that fight. The table reports mean HP, deck size and
relic count on entry. Damage coverage excludes encounters without a
measurable single starting enemy.

Switch between **Cards** and **Relics**, search by name or sort by frequency,
copies, end holdings or wins. An observed gain counts a game once, even
with multiple copies. Card counts use increases between the starting kit,
boss entries and final deck. Upgrading a card leaves its identity unchanged.
Relics include items seen entering rooms and those held at the end.
These are minimum additions, including transformations. A pickup removed
before the next snapshot may be invisible. Offer frequencies and causes
of wins cannot be inferred from these counts.

**Act 1 evaluation** tests the newly saved policy every 25 updates on the
same 50 held-out maps. Compare wins,
bosses reached and average floor across these evaluations. Invalid games
are reported separately. Every 100th expanded update also tests 100
separate full campaigns through death or the Act 3 boss. Evaluation
never updates or selects the policy or supplies curriculum maps.

**Stop** keeps the last complete update. **Continue** restores the policy,
value estimator and optimizer from `runs/simulator-dashboard/ppo-training.sqlite3`.
An interrupted assessment runs before the next batch. At the 2,500-update
limit, **Run evaluation** can finish a missing final assessment.
**New run** and **Warm start** change the resumable PPO run only after the first save.
Earlier PPO runs stay on disk. Restarting the dashboard never starts training.

#### V10 Balanced replay

For the [completed Boss replay run](notes/balanced-replay.md), select
**Simulator** → **PPO V10** → **Overnight preset**. Check **Update 2,400**,
**Returning · both areas**, **V10 · Balanced replay** and **2,500** new
updates. Click **Start new run from policy** to begin. The preset fills
the form without starting a job. It applies only to the tested Boss
replay run and requires the retained assessment at 2,400. Use **Warm
start** to choose a different retained mixed V10 actor.

The new learner copies only the selected policy. It verifies that earlier
checkpoint on the first update, so expect a longer initial wait.
**Continue** resumes the new learner after its first save. Each update
still uses 20 campaigns per area and 12 replay attempts. Balanced replay
redirects fewer Act 2–3 card comparisons to late boss decisions.
The learning rate is 0.00003. Game rules and legal actions are unchanged.

In the training trend picker, **Share of replay attempts** shows the
fraction that produced verified pairs overall, at Act 3 bosses or at
Act 2–3 card menus. These fractions measure practice, not win rates.
The boss report shows Test Subject phase reach and deaths when recorded.
Its denominator excludes fights without a verified sequence of forms.

#### V10 Boss replay

From the completed Forecast update **2,500**, open **Simulator** →
**PPO V10** → **Overnight preset** on the PC. Check **Update 2,500 · Latest**,
**Returning · both areas**, **V10 · Boss replay** and **2,500** new updates.
The preset only fills the form. Click **Start new run from policy** to
begin. After the first save use **Continue**. The new run copies the
policy, resets predictions and optimizer state, and preserves Forecast
on disk. Each update collects 40 full campaigns across both areas.

This experiment keeps Forecast's learning rule and 12 replay attempts per
update. Half of attempts now target Act 3 bosses on average, up from a
quarter. The extra attempts come from card-only reward comparisons and
start at the 13th decision with more than one legal action in the boss
fight or later. Short fights can miss the target. Check the verified
Act 3 boss count, card choices, earlier act clears and rotating results
before judging the tradeoff. No particular move earns extra credit.

#### V10 Forecast replay

The [completed Forecast run](notes/forecast-2500.md) reached the update
limit. The **Overnight preset** was offered on the preceding completed
Tactical run under **Simulator** → **PPO V10**. On that run the summary names
the previous Focused run `1344261900747977`, update **2,000**, with
**Returning · both areas**, **V10 · Forecast replay** and **2,500**
updates. The count is editable. The preset only fills in the form.
**Start new run from policy** starts the job. If paused later,
**Continue** keeps the saved learner and its settings.

Forecast is experimental. It compares the observed fight result for
the current turn with the expected chance of winning that turn under
the model's own policy. The difference makes a small adjustment to
training credit on combat decisions. It never specifies which card
to play. Campaign scoring and Live Play use their existing rules.
The new learner copies the previous policy with fresh prediction heads
and optimizer. The [implementation notes](CODE_BIBLE.md#forecast-replay)
describe how to compare it against Coverage.

#### V10 targeted replay

The [second short run](notes/mixed-regression.md#v10-second-100-updates)
used **Warm start** from the first V10 update 100 with **V10 · Targeted
replay**, **Returning · both areas** and 100 updates. **Continue** retains
the optimizer and the original objective.

To reproduce the transfer from a mixed V8 run, open **Simulator** → **PPO V8**
→ **Warm start**. Select **Update 500** under **Source checkpoint**,
**V10 · Targeted replay** under **Training objective** and **100** updates.
Leave **Returning · both areas** selected. Confirm **Start new run from policy**.
After the first save the tab reads **PPO V10**. Use **Continue** for further
updates. The previous run stays on disk, but only the active run is selectable.
Keep the [verified backup](notes/handoff.md#resume-safely) for comparisons.

V10 learns how visible numbers such as HP, block and energy affect the relative
probability of each legal choice. Transferring V8 weights initially leaves
those probabilities unchanged. Each batch of 40 training games assigns eight
possible replays across the two areas. A replay requires a specific opportunity
at full or injured HP at a rest site, or a later elite fight, boss fight or
reward menu offering cards. The simulator reruns the same campaign, changes
one random legal choice and compares both final outcomes. Every original
campaign still counts once. Only verified alternatives contribute extra credit.
There are no scripted choices or reward changes.

**Targeted replay** shows how often the assigned opportunities occurred and
how many alternatives finished verification. Compare those counts with
**Combat choices** and the returning-player campaign checks. Use replay
counts to judge coverage and frozen campaigns to judge playing strength.
See the [25-update pilot](notes/mixed-regression.md#frozen-v10-comparison)
before committing to a longer run.

#### V10 Weighted replay

To test this experimental objective, select **V10 · Weighted replay**
instead of Targeted replay in **Warm start**. The saved policy carries
over. Training restarts with fresh optimizer state and value estimates.
**Continue** always keeps the saved objective.

When the less likely of two legal choices produces a better campaign result,
this objective gives that comparison more weight. It also penalizes large
changes from the policy that played the games. The simulator, legal choices,
reward and replay budget stay the same. The replay panel counts how often
the alternative finished with better, worse or equal campaign fitness.
See the [matched test](notes/mixed-regression.md#v10-weighted-replay) before
interpreting those counts as evidence of better play.

#### V10 Focused replay

The overnight experiment used **Warm start** from the second V10 update
100, **V10 · Focused replay** and **Returning · both areas**. It finished
2,000 updates in 4 h 22 min. **Continue** preserves the saved objective,
optimizer and training heads.

Focused replay gives the model one extra, bounded adjustment to how it
uses visible numbers. Only verified replay pairs with different final
fitness contribute. It keeps the same legal actions, game rules, rewards
and replay budget. The [comparison](notes/mixed-regression.md#v10-focused-replay)
showed fewer Act 3 entries and three wins on 500 development campaigns.
Treat it as an experiment. Full-health healing remains frequent.

For all V10 objectives, **Results every 100 updates** separates training
from the recurring campaign and the new **Rotating maps** check. Each
check plays 50 seeds once per starting area. The seeds change at every
checkpoint within a run. The draw and schedule repeat across runs for
comparison. Invalid games are counted separately. Earlier checkpoints
without rotating data display **No result**. No evaluation result affects
learning. Keep the reserved final maps sealed.

#### V10 Tactical replay

The [100-update Tactical trial](notes/mixed-regression.md#tactical-replay-at-100-updates)
started from Focused update 2,000. **Continue** on that learner keeps
Tactical replay. Live Play can still use the saved V10 policy.

Each update collects 40 campaigns. Up to 12 of them get one replay with a
different legal choice. The model plays the rest of both campaigns. More
attempts target the Act 3 boss, and card offers now include Act 1.
The learner predicts whether the fight ends in a win this turn, including
the enemy response, and how the chosen action affects later outcomes.
Legal choices and campaign scoring stay the same.

Read **Tactical replay** for verified pairs in the selected window.
An attempt can miss its target when the campaign ends early. Final bosses
are included in boss fights. A turn win on only one branch is evidence
about those two continuations. It cannot prove a guaranteed lethal move.
Confirmed Trial abandonments appear separately from replacements.
For a breakdown of cards at boss entry, use the
[read-only deck report](notes/mixed-regression.md#deck-composition-at-boss-entry).

#### V10 Coverage replay

This experimental objective samples more fights with one low-HP enemy
and more card offers in Acts 2 and 3. It uses the same 40 campaigns and
12 replay attempts per update as Tactical. It compares observed fight
wins, turn wins, HP lost and remaining turns after two legal choices.
Game rules, legal actions, rewards and the live actor format stay the same.

To start from the original Focused model while Tactical is active, open
**Simulator** → **PPO V10** and select **Warm start**, **Returning · both
areas**, **V10 · Coverage replay** and **Source checkpoint** → **Previous
run · 2,000**. Check that the summary names run `1344261900747977`.
The latest Tactical policy remains selected until you change the source.
Warm start copies the selected policy into a new learner with fresh
training heads and optimizer. The previous source is available only if
the dashboard can verify that retained V10 checkpoint.

Read the [six-update comparison](notes/mixed-regression.md#coverage-replay-pilot)
before choosing a training length. The dashboard counts how often the
two choices changed the fight winner and the player's turn-cycle HP loss.
One pair can change both. For detailed synthetic opening probabilities
on a retained checkpoint of the active run, use
`python -m tests.analyze_combat_grid --directory runs/simulator-dashboard --update 100`.
Omit the update to check the current policy. Add `--predictions` to
compare the learned estimates for Strike and Defend on exact and
one-short hands. Prediction heads require the latest complete learner
in that folder. Tactical, Coverage and Forecast label a win this turn.
Other V10 learners predict at least one enemy defeat in the turn cycle.
These estimates do not drive Live Play directly.

#### Defend with no incoming attack

In the simulator's PPO breakdown, select a training window. New V8+
rollouts distinguish hands with only playable basic Defends from hands
with alternative cards. The rates include decisions when the policy
could have ended its turn or used a potion. Attack, other Skill, Power,
unclassified card, estimated Strike finish and possible block synergy
can overlap. Order counts put each quiet Defend in one position among
observed card plays. A last play can still have alternatives.

Older summaries cannot recover the hand. The coverage note shows which
updates have the additional evidence. See the [400-draw comparison](notes/forecast-2500.md#defend-when-another-card-was-playable)
for the completed Forecast and Focused policies. These diagnostics
describe simulator decisions and do not affect how the model plays.

#### Compare and restore PPO checkpoints

In **Compare campaign checkpoints**, choose two recurring mixed campaign
checks. The dashboard shows valid counts and percentage-point changes by
area. A warning appears when all three recent checks fall at least five
points below the prior three-check average for Act 1 clears or Act 3
reach, even allowing for invalid games. Repeated maps can hide changes
on other seeds. See the [mixed V8 analysis](notes/mixed-regression.md).

Every 100 updates the full learner is retained, including the value
estimator, turn projection and Adam state. The latest update is always
complete. Older runs may have only their last full learner. The CLI
lists available full states. Supply a listed update and a new directory
to export a verified continuation with its original history and schedule.
Use a backup or idle source for a large export. The dashboard's current
job stays selected.

```powershell
.\.venv\Scripts\python.exe -B -m src.ppo_archive --history runs/simulator-dashboard
.\.venv\Scripts\python.exe -B -m src.ppo_archive --history runs/simulator-dashboard --update 2500 --output runs/restored-2500
```

Add `--run-id` to choose an earlier run. Each archive point adds about
14 MB for a V8 learner or 14.8 MB for V10. An exported directory contains just the selected
full learner and its history. Old actor snapshots still support warm
starts and frozen evaluation. They cannot recover missing optimizer state.

#### Optional CUDA learning

The default is NumPy. With the local `--ppo-cuda` flag, V8, V9 and V10 use
PyTorch on the GPU. Campaigns, action sampling, replay and frozen evaluations
still run on the CPU. Either backend can resume the same checkpoint.
GPU reductions can round differently and produce different later decisions.
The dashboard identifies CUDA in the PPO configuration. A failed GPU
update stops before saving. Restart without the flag to resume on CPU.

These PowerShell commands use a separate package directory for this
Windows Python 3.13 environment. Skip installation if already present.

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --target runs/torch-prototype --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
$env:PYTHONPATH = (Resolve-Path runs/torch-prototype).Path
.\.venv\Scripts\python.exe -B -W error -m tests.check_ppo_torch -v
.\.venv\Scripts\python.exe -B -W error -m tests.benchmark_ppo_torch --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --repeats 3
```

The benchmark reads the latest expanded V8 checkpoint, collects the
next 40 games once and replays them through both learners without saving.
Use `--history` to read a separate checkpoint directory. For dashboard
training, add `--ppo-cuda` to the usual simulator dashboard launch command
in the same shell. Only one dashboard can own that history.
See [measured V8 timings](notes/plan.md#v8-cuda-and-native-profiling).

#### Matched simulator benchmark

Use the same frozen expanded V8 checkpoint before and after a host change.
This replays six recent map and draw schedules against one policy, including
the normal reserve and replay checks. The first batch includes worker
startup. The remaining five measure collection plus the final replay wait.
No learner updates or history writes occur.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_campaign_dispatch
.\.venv\Scripts\python.exe -B -W error -m tests.benchmark_simulator --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --history runs/ppo-baseline-3322684396578780-u1600
```

Add `--expect-digest` followed by the baseline digest on the second run.
The digest covers the actor and ordered case reports, including the
action and state trace hashes. Use `--batches` for 2–16 batches. Both
runs need the same count and history. See [future experiments](notes/next-steps.md).

#### CPU worker comparison

Close competing games and leave training stopped. Use a disposable
recovery copy of the same expanded V8 history. On this 16-thread PC,
the following compares 8, 10, 12, 14 and 16 simulator workers with
3, 4 and 6 replay processes.

```powershell
.\.venv\Scripts\python.exe -B -u -W error -m tests.benchmark_cpu --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --history runs/ppo-baseline-3322684396578780-u1600 --expect-digest 4295b0bd18f1a9e6ba2153ae1f039cdfa2718d060207afa6a83b486da41d0fd4
```

The sweep uses the first three of the six schedules above. Each simulator
pool runs one cold batch. Replay pools start outside the timed panels,
then each runs the same two warm batches with the simulator pool reused.
Replay order rotates between simulator pools. Each JSON result includes
worker occupancy, machine-wide CPU samples when available and the final
replay wait. A different checkpoint needs its own digest. Omitting
`--expect-digest` uses the first configuration as the reference.

For a longer comparison use `--workers 16 --encoders 4 --panels 6`
with the six-batch digest. Repeat with `--replay-cores 2` to reserve two
physical cores for replay in the benchmark only. The remaining complete
cores serve the simulator. This requires one Windows processor group.
The dashboard never changes processor affinity.

#### V8 action outcomes

On an existing V8 checkpoint, choose **Continue**. The next successful
update adds a training-only predictor for how the selected action relates
to a defeat in this turn cycle, HP loss by the next turn or fight end,
and remaining fight duration. Its new weights start at zero. The existing
policy, predictions, optimizer step and moments carry over. Cancelling
before the first save leaves the original learner intact. The dashboard
identifies the revised learner as **V8 action and turn outcomes**.

With a saved V7 learner, use **Simulator → PPO V8 → Upgrade to V8**.
Leave **Expanded training** checked and **Experimental relic bonus** off.
Enter 100 additional updates for a first measurement. That gives 4,000
training games, four 50-map Act 1 checks and one 100-map campaign check.
**Upgrade and train** starts the migration. The first successful V8 save
upgrades the resumable model in place. Earlier evaluated actors stay on disk.

The upgrade preserves the V7 policy, value predictions and Adam history.
V8 gives small changes in visible HP, block, energy, costs and enemy
intents more distinct representations. A training-only predictor sees
the selected move and learns immediate enemy HP loss, player HP loss
and confirmed enemy defeat from resolved combat actions. A later kill
in the same turn still contributes to the separate turn prediction.
No move receives a bonus for attacking, blocking or matching a rule.

Each expanded update draws 40 distinct maps from 8,000, including at most
eight recent Act 3 revisits. Every 25 updates **Combat choices** compares
the frozen policy on 180 fixed synthetic examples. Check the chance of
Defend against Buff or Defend alongside its chance against an attack.
The Strike gap measures the change in Strike probability when six damage
is enough to finish versus one HP short. Two-Strike checks measure the
opening move. The first comparison uses the saved V7 policy when upgraded.
These numbers are separate from observed choices in **Recent updates**.
Neither diagnostic supplies learning targets or selects checkpoints.

To compare four full updates on separate disposable copies, use a
completed V7 backup. This checks reload and fresh versus reused workers.
Each version uses its own expanded schedule.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --run-id 3322684396578780 --compare-action runs/ppo-baseline-3322684396578780-u1500 --updates 4
```

#### V7 combat attention

This historical architecture can be upgraded to V8 through the dashboard.

The upgrade preserves the V6 action probabilities, value predictions,
optimizer step and moments. The new layers learn how individual cards,
enemies and player resources interact. Three extra training predictions
cover enemy defeats during the rest of this turn cycle, net HP loss to
the next turn or fight end, and remaining fight length. No action receives
a special reward for matching a strategy.

Each expanded update plays 40 distinct maps from 2,000 training seeds.
Up to eight revisit maps that reached Act 3 in the previous 25 updates.
The other slots sample the remaining pool uniformly. Every 100 expanded
updates cost 4,000 training games, 200 Act 1 tests and 100 campaign tests
before any retries.

In the training breakdown, a possible Strike
finish means one or two legal basic Strikes appear affordable and their
printed damage covers a lone enemy's HP and block. The check requires
Defend to be legal and excludes active powers. Relics, card triggers and
later legality can change the actual result. These counters only describe
decisions.

**Did the fight end in a win this turn?** uses the verified result through
the enemy response. Last energy filters possible finishes to one energy,
only one-cost playable cards and no usable potion. Remaining opportunities
go in the second row. Quiet turns can overlap both. Rates count decisions,
so multiple choices in a turn can share a win. The table reports how many
updates have this evidence. Older data stays blank. The comparison is
observational and cannot establish what another action would have done.

Check [Observer 0.9.2](live/README.md) for combat choices such
as Skill Potion, Headbutt and confirmations.

To compare training speed from a completed V6 update on disposable copies,
supply the saved run ID and learner directory. Each arm uses its own
expanded schedule. The command verifies checkpoint reload, earlier actor
access and cold versus reused trajectories.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --run-id 3322684396578780 --compare-combat runs/ppo-baseline-3322684396578780-u1000 --updates 4
```

#### V6 attention

The historical V6 upgrade copies V5's weights, value estimates, optimizer
step and Adam history. New weights start at zero so the initial decisions stay the same.
The first successful save makes V6 the resumable model for this run. Earlier
assessed V5 actors remain on disk for offline evaluation. To keep a
resumable V5 optimizer, retain a separate copy of the idle PPO database.

V6 sees the act, visible gold amounts, card upgrades and the next connected
rooms at rewards and rest sites. It can learn how cards interact with owned
relics. Unknown rooms remain unknown. For these extra offer and route fields
in Live Play, use [Observer 0.7.0](live/README.md#visible-decision-context).
With 0.6.0 the policy treats missing details as unknown.

Four more training outputs estimate HP after the next fight, whether the
policy reaches the next boss, whether it completes five more floors and
how much of the campaign remains to be completed before the run ends.
The predictions share the policy's network. They never change the rewards
or legal choices. Compare outcome loss within the same version.

Expanded V6 reserves up to 16 of the same 40 games for later-act practice,
initially eight per act. It favors maps with repeated boss or elite deaths
in the last 25 updates. Each game starts at Neow. At least 24 maps are
drawn uniformly from the remaining pool. Held-out maps stay separate.

For a timing check, replace the run ID below with the active V5 run ID.
This uses two disposable copies and each version's own expanded schedule.
The comparison checks saved weights and cold versus reused worker traces.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --run-id 3322684396578780 --compare-context runs/simulator-dashboard --updates 5
```

#### V5 attention

V5 is a historical architecture. The dashboard no longer starts V5 runs.

V5 scores each legal card and target together, independent of their display
slots. The same policy handles rooms, rewards and routing. Three training-only
outputs predict fight survival, clearing the current act and winning the
campaign. The recent update log shows their combined prediction loss.
Measure play quality separately on frozen maps.

#### Frozen PPO evaluation

Use these read-only commands while training is idle. The first shows
probabilities on paired synthetic inputs for enemy intents, full-health
rests, gold offers and one- or two-Strike finishes. The second uses two
fixed action draws on 500 independent V7 and V8 maps (200 in V4–V6).
The `common_200` summary covers just the original maps. On V8 only,
add `--fresh` for a separate 500-map panel with `common_200` set to null.
Reserve this panel for a final check after settling on an experiment. It reports failures separately,
never replaces a map and writes no scores to the training store. Both
commands default to the current learner and accept `--run-id` and `--update`
for an explicit saved selection in the active run. To read a separate
checkpoint directory, pass `--directory` to `live.ppo_probe` or `--history`
to `src.ppo_evaluation`.

```powershell
.\.venv\Scripts\python.exe -B -W error -m live.ppo_probe
.\.venv\Scripts\python.exe -B -W error -m src.ppo_evaluation --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"
```

For a quick V8 comparison, test one frozen checkpoint on five disjoint
groups of maps. The command below runs 50 maps per group, 250 in total.
Use the same groups, size and player history when comparing checkpoints.
The default frozen evaluator initializes a player with zero prior runs. This
repeats introductory card rewards across different maps. For a better
estimate of ordinary play, use the returning-player check below.

```powershell
.\.venv\Scripts\python.exe -B -W error -m src.ppo_evaluation --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --groups 1 2 3 4 5 --per-group 50 --returning-player
```

The flag sets the simulator's prior run count to one for this evaluation
only. The game's own reward generator handles the difference. Epochs and
encounters seen stay empty. No profile is read or updated. Omit the flag
to reproduce the original zero-run panel. The report identifies both
`prior_runs` and `campaign_host`. See the [paired results](notes/plan.md#returning-player-evaluation).

Use `--underdocks` to evaluate the alternate first area. This implies
`--returning-player`, unlocks just the Underdocks epoch in the isolated
simulator and selects that area on every seed. Check `first_area` in the
report. The same seed generates a different map when the area changes.
Keep each area's results separate. Neither option changes training.

To reproduce the [update 1,976 comparison](notes/plan.md#returning-player-evaluation),
add `--history runs/ppo-baseline-3322684396578780-u1976 --run-id 3322684396578780 --update 1976` to the grouped command
above. Run once without either player flag, once with `--returning-player`
and once with `--underdocks`. Keep the same checkpoint and group sizes.
Compare clears on the same valid pairs and report invalid attempts separately.

Choose any distinct group IDs from 1 to 5. Use 200 or 1000 per group
for a wider check. Each larger stage repeats the smaller sample, so use
the largest report on its own. Results show elapsed time, valid games,
failures, boss outcomes and 95% Wilson intervals for the win rate.
All groups use a single fixed action draw per seed. They are separate
from training, recurring assessments and the reserved `--fresh` panel.
This evaluates one model without the cost of training five separate folds.

For a disposable speed comparison run the following command. Each arm uses
the original paired training schedule from scratch with the same map and
draw sequence. It stops if a retry breaks the pairing. The command checks
checkpoint reload and fresh versus reused trajectories. The report includes
the same paired decision probes for both final actors. It accepts 2–25
updates and includes the Act 1 assessment at 25, timed separately from learning.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --run-id 7 --compare-attention --updates 25
```

#### Other PPO diagnostics

For an isolated check with the dashboard idle, use the game folder from
the simulator setup. The default exercises 25 updates and one evaluation.
Add `--compare` for 1,680 training games per method across original PPO, hybrid
and evolution, plus 50 games at PPO update 25 and two paired 50-map
evaluations per method at the end. The check uses disposable checkpoints.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --run-id 7
```

To investigate a failed PPO batch, use the run ID and draw numbers from
the failure with the checkpoint immediately **before** that update.
`--replay-next` takes a directory, opens the database read-only and
validates a temporary snapshot. It accepts up to 40 distinct draws from
the next update and its retries. It compares results and decisions twice
with frozen weights and leaves the learner and history unchanged.
To compare the optional relic reward, use `--compare-bonus DIRECTORY`
with the matching run ID and optionally `--updates 3` (1–25 per arm).
Both arms start from disposable copies of one complete checkpoint and
finish with a frozen campaign panel. Later maps can diverge with progress.
For replay, add `--expanded` when switching an older save to the new
schedule. For example, with the local update 270 backup available, run

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_ppo --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --run-id 1855907281086845 --replay-next runs/route-1855907281086845-u270 --draw 4231299488 4231299532
```

### Before continuing training

This preflight covers the genetic Campaign population. For PPO V8,
see [the current recommendation](notes/handoff.md#start-here).

With training idle and a resumable campaign, run the optional preflight
from the repository root. It reads the checkpoint once and uses the
restricted headless workers. Hybrid runs first repeat the two practice
games per network on disposable copies, with up to three pair retries.
The check freezes the resulting population. It never breeds, saves
results, changes the dashboard history or controls the live game.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_act_speed --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --preflight runs/simulator-dashboard
```

The first batch matches the next scheduled generation. The check covers
all 20 training maps using the upcoming action draw and three retry draws,
for up to 80 trials per network. Draws change how the policy samples legal actions.
They do not force specific cards into a hand. New routes, decks and later
populations can still hit unsupported decisions, including other nested event fights.

A failed worker ends that batch. The check reports its map, draw and
network, continues with the other batches and exits unsuccessfully. Only
complete batches count. Validation errors stop the check immediately.
Look for the first worker traceback above the summary. A rejected card
play includes the selected card name when the simulator reports an error.

### Unseen maps

Run `python -B -m src.assessment_baseline` to compare archived Act 1
assessments offline. It reads the dashboard database and measurement files
without changing them. Within each simulator build, `latest_common` compares
the same generation on maps valid for every run. `latest` shows each run's
last assessment separately. These are interval champions and may differ
from the model selected for Live Play.

The separate [curriculum pilot](notes/plan.md#curriculum-pilot) compares
shuffled and easy-first training at equal exposure. The following opt-in
command runs 2,500 restricted campaign trials and 100 frozen Act 1 trials
while the dashboard is idle. It writes no checkpoints. The last output
line is JSON. A failed campaign batch aborts the comparison.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_curriculum --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --run-id 7
```

After saving every 25th generation, campaign training evaluates its
frozen champion on the 50 Act 1 evaluation maps with action draw 71001.
The reports live in separate `measurement-<run>-<generation>.json` files.
Invalid attempts stay separate from deaths and never affect breeding.
To fill missing intervals while idle, run

```powershell
.\.venv\Scripts\python.exe -B -W error -m src.measurements --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"
```

Restart the dashboard to reload reports generated via the command line.
The separate ranked comparison below samples champions by training results.

With training idle, compare up to ten distinct saved champions on 50 Act 1
evaluation-only maps. This reads the active checkpoint without updating
it. The fixed action draw is 71001. Restart the dashboard after the command
to load the latest local report under **Champion history > Unseen maps**.

~~~powershell
.\.venv\Scripts\python.exe -B -W error -m src.holdout --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"
~~~

Champions are selected by the saved campaign ranking before
evaluation. The table ranks by wins then valid attempts. Errors are neither
wins nor deaths; means exclude errors and Win HP covers clears only. The
same maps are reused for comparisons, not as fresh evidence on every run.

### Frozen champion test

With training idle, open **Simulator > Campaign** and scroll just below
**Champion history**. The selected generation's champion is shown next to
**Frozen champion test**. Select another generation in the table or picker,
then press **Test through Act 3**. This runs each recorded training map separately.

- **Recorded draw** checks the saved campaign result. For older champions
  it checks the Act 1 trace, then continues after a win.
- **Fresh draw** samples new decisions with the same weights on the same
  maps. It is not a test on unseen seeds.

Each attempt starts at Neow and stops at death or the Act 3 boss result.
No retraining, checkpoint changes or extra fitness. The dashboard keeps the
last test in memory until another test or server restart. An unsupported
choice stops evaluation as an error, not a death. Native runs have reached
Act 2; the Act 3 ending has only been tested with synthetic transitions.

To repeat a recorded test from the repository root (omit --generation for
the best ranked champion, or add --draw 42 for a different action draw):

~~~powershell
.\.venv\Scripts\python.exe -B -W error -m src.campaign --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --generation 100 --repeat
~~~

### Campaign performance

For full training timings, leave the dashboard idle and run this command.
It makes a disposable SQLite backup under `runs/` and requires enough
free space for the database plus new generations. The active run must
have at least 16 generations remaining, or set `--generations` to a
smaller number (minimum 2).

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_campaign_speed --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --generations 16 --max-seconds 2
```

Each timed generation includes all trials, retries, breeding and saving.
The maximum includes cold workers. The job clock also includes host builds,
assessments and shutdown. Copying and checking the backup are outside both
clocks. The check reloads every result and compares all 25 offspring byte
for byte. Repeat with `--expect-digest <printed-sha256>` on the same source
and generation count to verify matching summaries and traces.
The optional time limit fails on **any** slower generation, even when the
median passes. See [measured results](notes/handoff.md#speed-checks).

While the dashboard is idle, replay the next generation from the active
campaign without writing to it. Requires a current campaign checkpoint
below the generation limit. The default 24 batches exercise worker restarts.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_act_speed --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --replay-next runs/simulator-dashboard
```

For a before/after comparison, keep the same checkpoint and add
`--expect-digest <first-run-hash>` on the second run. Compare total time
and steps, not just the fastest batch. This excludes breeding and saves;
use `--campaign-generations 10` instead of `--replay-next ...` for a fresh
end-to-end test. See [measured results](notes/handoff.md#speed-checks).

### Act 1 performance

Run the matched speed check outside a training job. It builds a temporary
host, checks 50 fresh-process trials against the versioned digest (3,738
steps for policy v2, 3,751 for v1),
then compares every result to cold and repeated warm evaluations. Each
requested repeat also runs a generation with breeding and a save in a
temporary directory. Nothing is added to
the dashboard. Close training before updating the game: the job holds the
verified runtime files read-only until its workers exit.

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_act_speed --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"
```

The default 50× target applies to median warm **Act 1 evaluation**.
Add `--repeats 7 --target 100` to test the 100× goal. The
[matched Windows check](notes/worker-speed.md) measured 36.742 s fresh,
5.599 s on the first pooled batch and 0.548 s warm (67.09×).
Build and verification took 5.130 s separately. The median warm generation
including breeding and persistence took 0.816 s. The check exits nonzero
below its requested target. Use the [mixed V10 measurements](notes/worker-speed.md#v10-balanced-replay)
to estimate the cost of the overnight preset.

## Act 1 pilot

From Neow, one Ironclad A0 network picks the route and plays until
death or the Act 1 boss result. No boss rewards, Act 2 or live inputs. This
is a separate diagnostic, not a full-act training mode. Requires the Windows
[simulator setup](#simulator-benchmark) and a saved two-room population:

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_act_pilot --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --network 19 --draw 94 --seeds SPIRETEST1 --verbose --repeat
```

Use `--fresh` for random weights without a checkpoint. Omit `--seeds` for
both development maps. Each attempt runs in a fresh low-integrity worker.
The command reads but never updates weights. Combat weights can transfer;
new navigation, menu and potion outputs are untrained.
[Scope and evidence](CODE_BIBLE.md#act-1-pilot).

## Simulator training

Open [Simulator](http://127.0.0.1:8766/#simulator). Use the [launch command](#simulator-benchmark)
below if it is offline. Select **Two fights** for the older **Native training** experiment:

- **New run** (or **Start training** on first use) starts 25 newly randomized
  Ironclad networks. Enter **1 to 100 generations** and confirm. The old
  checkpoint is archived when the new baseline succeeds.
- **Continue** adds the number of generations you enter, up to 100 total
  per population. For example, adding 3 at generation 5 ends at 8.
- **Stop** discards only the unfinished batch. If a holdout is pending,
  select **Run holdout** before continuing.

**Training population:** Follow live results or select a generation, baseline
or latest holdout. Each row is a slot in that generation, not a permanent
network identity. Cell numbers count confirmed enemy defeats. The Act 1
progress scale starts at red (lost fight 1), then orange (lost fight 2)
and amber (won both). Gray is pending. Green requires a confirmed boss
clear and is unreachable in the current two-fight experiment. Sort by
points, wins or second-fight entries. Select a cell or a trial in the inspector
for HP after each fight, the reward, final permanent deck and relics. These
are items held, not a log of cards played. Only the first card reward can
change inventory in this two-room experiment. The item notes are display-only
summaries, not text read from the installed game. References:
[Ironclad effects](https://playtested.guide/slay-the-spire-2/guides/ironclad-cards/)
and [Burning Blood](https://sts.wiki/relics/burning-blood).

Each generation uses eight common trials per network: two fixed game maps
and four new action draws. Each confirmed enemy defeat earns one point,
including on losses. The three highest scorers survive unchanged; the other
22 are mutated copies drawn from the top six. No scripted card preferences.
Generation rows describe the parents; the holdout compares the initial
population to the actual offspring on the same separate action draws.

The [first five generations](notes/divine-two-fights.md#genetic-training)
raised both-fight wins from 107 to 169 of 200 on that holdout. This tests
the two supported routes only. The latest population and metrics live in
`runs/simulator-dashboard/linked-training.bin`. Previous runs are saved beside it
as `linked-training-<run_id>-g<generation>.bin`. To restore one, stop the
server, back up the active file, then copy the archive to the active filename.
Keep these files local. Server restart
loads but never starts training. The frozen benchmark below always uses the
original untrained weights, not the checkpoint.

## Phone access

Dashboard launches always enable private phone access. Sign into Tailscale
on the PC and phone with the same account, enable MagicDNS and keep the PC
awake. Startup stops if the dashboard cannot verify the device name and
owner. Existing commands with `--tailscale` still work.

Check `tailscale serve status` first. If the simulator route is absent
and the port is free, set up the private route once.

```powershell
tailscale serve --bg --http=8766 http://127.0.0.1:8766
```

Start the [simulator dashboard](#simulator-benchmark). Open the full
`http://...` name printed by Serve with `/#simulator` on the phone.
Check that the current update loads through the private address. The dashboard
accepts only the PC owner's Tailscale login via Serve. Training controls
work on the phone. Launching live play requires the desktop.
Do not bind to the LAN, use Funnel, or forward router ports.
The route persists after the dashboard exits. Before reusing that port
for anything else, remove it with `tailscale serve --http=8766 off`.
The dashboard never edits Serve routes. For a different dashboard port,
use that same port on both sides of the Serve command.

## Simulator benchmark

Open [Simulator](http://127.0.0.1:8766/#simulator) and select **Two fights**, then **Start benchmark**.
If the server has stopped, use the Windows project environment from the repo root:

```powershell
.\.venv\Scripts\python.exe -B -m src.dashboard --port 8766 --tailscale --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"
```

Requires the local [linked build dependencies](notes/divine-two-fights.md#linked-build),
Windows pywin32 and the pinned installation. Run as a normal user. The dashboard
builds the temporary host at startup and checks game and engine hashes both
at startup and before each batch. Opening the page never starts a run.
The game itself can stay closed.

- **Preset:** 25 frozen Ironclad A0 networks, 2 verified game seeds, 4 phased
  draw seeds (0, 1, 42, 73), 200 trials, 4 parallel workers. No automatic replays,
  training or breeding. Each trial stops at death or the second fight result.
- **Results:** one point per confirmed enemy defeat, even on loss. Select a
  network for reward choice and HP after each fight. A pending cell is unscored.
  Sort by points or wins, and download the selected batch as JSON.
- **History:** closing the tab does not cancel a batch. Stop prevents further
  scheduling after current work drains. Incomplete batches retain partial
  results, never a final comparison. Each batch starts fresh. The simulator
  server uses `runs/simulator-dashboard/`, separate from the default server.
  It allows one job at a time and up to 100 benchmark snapshots.

The desktop server uses the [restricted Windows bridge](CODE_BIBLE.md#dashboard-contract).
Do not remove isolation checks to get past a failed launch.

**Speed check:** the original 200 trials took 141.814 s. Three local batches
took 7.820, 7.951 and 6.978 s with identical results. To repeat the comparison,
provide a completed pre-optimization snapshot from the same machine and preset:

```powershell
.\.venv\Scripts\python.exe -B -W error -m tests.check_benchmark_speed --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --baseline runs/simulator-dashboard/benchmark-1.json
```

This runs real simulator batches in temporary history. It fails if any cell
or opening changes or any batch is less than 10x faster. Startup is reported
separately. See [measurement details](notes/divine-two-fights.md#dashboard-speed).

## Training dashboard

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m src.dashboard
```

Open [the local dashboard](http://127.0.0.1:8765/) and choose **New run**.
[Phone access](#phone-access) requires Tailscale and a matching Serve route
on port 8765. The synthetic dashboard needs no game or model download.
Stop the server with Ctrl+C.

- **Overview:** each generation evaluates 100 networks on 20 shared synthetic
  trials each. Success requires both choices to match a hidden pair. The
  summaries show the last generation's raw mean and maximum. The chart
  defaults to a trailing average of up to five generations. Select a chart
  point or generation to inspect its population, then a cell for all 20
  outcomes. Color limits follow that generation's minimum and maximum.
  Network numbers are positions in that generation, not persistent identities.
- **Runs:** review seeds, progress, durations and results. Only runs launched
  here are recorded. One run at a time, 1 to 100 generations. A seed controls
  the synthetic task and random draws, not the initial network weights or a game.
- **Model:** see network dimensions, genetic settings and the separate fixed
  evaluation before and after training. No rate here is a game win rate.

History is local to `runs/dashboard/` (100 records maximum). Restarting marks
unfinished runs interrupted. Archive completed JSON files elsewhere with the
server stopped to free slots. Snapshots contain metrics, not weights. For
resumable weights use the [checkpoint CLI](#save-and-resume) separately.

## Capture and replay

Launch the game through Steam. Run one of the capture commands, then focus
the game within five seconds. Keep it visible, unobstructed and on one display.
The first command replaces `screen.png`. The second gives a sample its own name.

```powershell
.\.venv\Scripts\python.exe src/main.py
.\.venv\Scripts\python.exe src/main.py --delay 5 --output runs/my-run/01.png
```

Inspect a PNG or replay a folder in filename order with the game closed.
Use zero-padded filenames. Annotated copies go in a separate directory and
replace previous previews with the same names.

```powershell
.\.venv\Scripts\python.exe src/main.py --replay screen.png
.\.venv\Scripts\python.exe src/main.py --replay runs/my-run --debug-dir runs/preview
```

The saved opening hand gives this output (after the filename and dimensions):

```text
player HP 80/80, energy 3/3, enemy 1 HP 39/39 at (1786, 996, 2053, 1017), intent: attack 8 + debuff, visible costs: 2 1 1 1 1, titles: Bash | Defend | Defend | Strike | Strike
```

Cyan marks player HP and energy, yellow marks enemy bars and intent icons,
and green circles mark likely cost badges from left to right. With card
numbers visible, `#3: Defend (1)` means slot 3, Defend, displayed cost 1.
The CLI lists slots and titles in the same
order as costs. `unknown` or `?` indicates insufficient evidence, distinct from zero.
Badges may be missing, so their count does not establish hand size. These
coordinates describe visible evidence, never click targets.

Intent describes **recognized markers only**. `attack 8 + debuff` reports a
displayed attack value and a downward arrow. It does not identify which
debuff, compute HP loss after block or exclude other effects. `attack ?`
means the attack marker was visible but its value was unreadable. Multi-hit,
block, buff and other intent types still need examples.

The detector checks the Ironclad orb and button colors before looking for
paired bar edges or bright fill around HP text. Only 16:9 frames at 720p or
larger are analyzed. The real samples cover one full-health turn at 2560x1440.
Block, overlays, different layouts and changed cost colors remain unverified.
It cannot yet confirm player turn or recommend a play.

Capture reads visible desktop pixels. Overlays can appear even with the game
focused. Keep raw frames under the Git-ignored `runs/` directory. A failed
capture exits with an error and leaves any older screenshot in place.

## Card observations

Use `--json` with capture or replay to get one JSON object per frame, in
the same order as the normal output. This example works offline with the
local opening screenshot:

```powershell
.\.venv\Scripts\python.exe src/main.py --replay runs/ironclad-01/03-opening.png --json
```

`combat.visible_cards` keeps duplicate cards in left-to-right order. Each
entry has an optional keyboard `slot`, a `displayed_cost` from the badge and
a `definition` from the [Ironclad catalog](src/knowledge/cards.py). A cost
of zero is valid. An unreadable cost stays `null` even when the printed
cost is known. Effects are in resolution order, before combat modifiers.

`combat: null` means the detector abstained. A missing title yields
`definition: null`. A missed badge can omit a card entirely. The JSON
excludes filenames, seeds and screen coordinates. `catalog_build` identifies
the reference rules, not the version detected on screen.

Only Bash, Strike and Defend have been read on real screenshots so far.
The upgraded variants have synthetic tests only. The title reader uses
Pillow's default font plus Windows Cambria and Georgia Bold when available.
Missing fonts can reduce recognition. See the [catalog notes](notes/plan.md#starter-card-catalog).

## First battle experiment

This smaller experiment covers the opening choice through the first battle result.
One network handles the offers, any supported card selection that follows,
and combat. The route is fixed for comparison. Stop before post-fight rewards.

```powershell
.\.venv\Scripts\python.exe src/main.py --replay runs/ironclad-01/01-event.png --json
.\.venv\Scripts\python.exe -W error -m src.training.evolution_smoke
```

The first command requires the local event PNG. Its `offers` field lists Lead
Paperweight, Precise Scissors and Silver Crucible in screen order. This reader
only supports the recorded three-title layout. An uncertain read gives
`offers: null`. The titles alone do not establish legality or predict effects.

The second command needs no screenshots. It evolves 100 networks over 30
generations on a **synthetic two-decision task**. A random hidden combination
defines success. Only the combined result affects reproduction. The opening
match rate is reported separately to check what improved. Neither measure
is a game win rate. Weights stay in memory unless you request a checkpoint.

The [episode interface](src/training/first_battle.py) takes an act number
and verified legal options from an external environment. Other act layouts,
real follow-up screens, branching transitions and battle outcomes are still
unverified. See [the first battle plan](notes/plan.md#first-battle-experiment).

### Save and resume

Run from the repo root. Use a **new** filename for each synthetic experiment.
The second command continues to 30 generations total, not 30 more.

```powershell
.\.venv\Scripts\python.exe -m src.training.evolution_smoke --checkpoint runs/pair.npz --generations 5
.\.venv\Scripts\python.exe -m src.training.evolution_smoke --resume runs/pair.npz --generations 30
```

One writer per file. Each completed generation replaces the previous
population and random states together. An interruption during evolution
leaves the last complete generation available. Resume checks the experiment,
model layout, vocabulary and NumPy version. The first reported rate is for
the population at the start of this invocation. Do not deploy these weights.

### Offline decision traces

Use [Trace](src/training/trace.py) to record manually verified decisions.
The recorder does not watch the desktop or infer legal actions. Here is an
entirely synthetic example to run in Python from the repository root:

```python
from pathlib import Path
from src.knowledge.cards import CATALOG_BUILD
from src.knowledge.offers import OFFER_TITLES
from src.training.trace import Trace

blank = {"catalog_build": CATALOG_BUILD, "combat": None, "offers": None}
opening = dict(blank, offers=list(OFFER_TITLES))
hand = dict(blank, combat={
    "player_hp": [20, 80], "energy": [0, 3], "visible_cards": [],
    "visible_enemies": [{"hp": [10, 10], "visible_intents": [], "displayed_damage": None}],
})
trace = Trace(act=1)
trace.record("opening", opening, [True, True, True], 2, hand)
trace.record("combat", hand, [True], 0, blank)
trace.finish(won=False)  # Supplied outcome, never inferred from a blank screen.
Path("runs").mkdir(exist_ok=True)
trace.save("runs/synthetic-trace.json")
```

```powershell
.\.venv\Scripts\python.exe -m src.training.trace runs/synthetic-trace.json
.\.venv\Scripts\python.exe -m src.training.trace runs/synthetic-trace.json --choices 2 0
```

Each `after` is the next decision's `before`, not an animation frame. Use
decoded `--json` records and independently checked masks. For a follow-up,
use phase `"follow_up"` with ordered `titles=[...]` and a record with both
`combat` and `offers` null. Save without `finish` for an interrupted trace.
`Trace.load(path)` can continue it. `replay(choices)` requires a complete,
exact path and returns the recorded observations and result. A different
choice has no known outcome. Never use the recorded actions as move labels.

## Divine compatibility

The [divine-sts2 adapter](src/training/divine.py) is an **offline reader**.
It does not install anything, launch a worker, change saves or run a battle.
The reviewed [upstream revision](https://github.com/favet/divine-sts2/tree/7cb715916fc9abfb0281c0adf4939c74468e05a4)
pins an older build. Neither fingerprint matched the local Steam installation.

```powershell
.\.venv\Scripts\python.exe -m src.training.divine --check-build "D:\Steam\steamapps\common\Slay the Spire 2"
.\.venv\Scripts\python.exe -m src.training.divine --observation runs/observation.json
```

Use your own install directory for the first command. It reads the DLL and
PCK as data, reports two SHA-256 comparisons and exits 1 on mismatch or error.
A match is necessary but does not prove the game transitions are correct.
Do not change the pins to force a match.

The second command requires a separately supplied **v2 observation object**,
not a screenshot record or complete worker response. It checks the declared
build and prints only the supported combat record and legal flags. It does
not verify the source of the snapshot. Only a single-enemy Ironclad Play
decision with supported starter cards and intents is represented. Unknown
actions reject the turn, even if other options could be mapped. See the
[integration limits](CODE_BIBLE.md#divine-observations).

### Headless catalog check

This **optional Windows test loads native code** from a trusted local install,
unlike the offline reader above. It sends only `hello`, `catalog`, `close`.
Use a restricted environment with no write access to real saves. Redirecting
profile variables to a temporary directory is not a security sandbox.
Do not use the plain .NET host: its logger crashed outside Godot.

For a fresh setup, use .NET 9 and a clean checkout of the reviewed Divine
revision above at `runs/vendor/divine-sts2`. Extract the official
[Godot .NET 4.5.1 Windows x64 archive](https://github.com/godotengine/godot/releases/tag/4.5.1-stable)
under `runs/` (folder `Godot_v4.5.1-stable_mono_win64`, archive SHA-256
`8ce2346c05c8a9674ab267b4a0a7e2764a6e47da730713aa932c2a6db774a239`).
Use the bundled `GodotSharp/Tools/nupkgs` as the NuGet source for this
checkout. Run each command from the project root and stop on any error:

```powershell
git -C runs/vendor/divine-sts2 rev-parse HEAD
# Verify 7cb715916fc9abfb0281c0adf4939c74468e05a4 before applying once.
git -C runs/vendor/divine-sts2 apply ../../../patches/divine-startup.patch
dotnet build runs/vendor/divine-sts2/src/Sts2.NativeSim.GodotHost/Sts2.NativeSim.GodotHost.csproj -c Debug -m:1
python -B -W error -m tests.check_divine_catalog "D:\Steam\steamapps\common\Slay the Spire 2"
```

The last command alone repeats the check on this machine. It checks the
game files, upstream revision, patched source and engine before launch.
Use a fresh trusted build: these checks do not authenticate all local
dependencies or the compiled host. Build `cc1f9462` returned 596 distinct
card IDs, 5 characters and 85 encounters. These are catalog entries, not
verified playable cards or combat transitions. The training pins are unchanged.

### Isolated combat diagnostic

A [separate patched host](notes/divine-first-battle.md) repeated untrained
neural decisions on two Ironclad starter combat seeds and verified defeat
with a separate negative control. All five networks won both test cases.
This tests simulator consistency only. It is not connected to training or the dashboard.
The [boss result check](src/training/act_one.py) also runs in the Act 1
simulator. Run `python -m unittest tests.test_act_one` for synthetic coverage.
Run `python -m unittest tests.test_divine_battle` for offline protocol tests.

A [linked diagnostic](notes/divine-two-fights.md#frozen-neural-decisions) runs
up to two normal fights. In an isolated worker, `tests.check_linked --network 0`
uses one untrained network for both fights, enemy targeting and card take/skip.
The route and gold are fixed. Omit `--network` for uniform combat and fixed
skip, or use `--card 0` for a fixed take. Add `--repeat` for an exact replay.
Run `python -m unittest tests.test_linked_policy tests.test_linked_diagnostic tests.test_two_fights`
for offline coverage without launching a worker.

### Frozen population comparison

Only in the [isolated simulator environment](notes/divine-two-fights.md#population-comparison),
compare three untrained networks on the same two game seeds and two sampling seeds:

```powershell
python -B -W error -m tests.check_linked_population --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --networks 0 1 2 --draws 42 73 --repeat --save
```

`--repeat` checks a fresh replay of every trial. `--save` replaces the local
`runs/linked-population.json` only after a complete batch. It includes each
case, scores by network and scenario, and ties. Use `--phased` with
`tests.check_linked --network 0` to reproduce a single population case.
Offline tests: `python -m unittest tests.test_linked_population`.
No selection or model updates occur.

## Offline gradient check

The neural network starts with random weights. It learns from outcomes,
without a list of good moves, card rankings or a scripted player. Run this
small experiment from the project root with the game closed:

```powershell
.\.venv\Scripts\python.exe -W error -m src.training.smoke
```

Two synthetic observations differ only in card title. The network samples
an abstract action and receives +1 or -1. The second trial starts from the
same weights with the rewards reversed. The output is the probability of
earning +1 for each observation after 1,000 one-step episodes per trial.
These are **not game win rates**. The check does not save weights.

The [encoder](src/training/observations.py) accepts a decoded `--json`
combat record and uses only visible readings and card identities. The
[network](src/training/policy.py) needs a separate list of which actions
are legal (a boolean mask). Screenshots do not establish that list or what
happens after a choice. Simulator-trained weights are separate; no live control.

## Keyboard-only mode

[Mega Crit's v0.111.1 update](https://store.steampowered.com/news/app/2868840/view/708914425087656392)
includes Keyboard-Only mode. The local `keyboard_only_mapping` has these
bindings. They can be changed. Recheck the active profile before testing.

| Action | Local binding |
| --- | --- |
| Select card slot | `1` through `9`, `0` for slot 10 |
| Navigate | Arrow keys |
| Select / Confirm | `Space` / `Enter` |
| Cancel / Back | `Esc` |
| End Turn | `E` |

These are configured actions, not a tested play sequence. In particular,
Select and Confirm are distinct. The position reader supports visible single
digits 1 through 9. Neither an inferred position nor a stale slot number
should drive a keypress. Selection, targeting and cancellation still need
live verification. The bot does not load game settings or press keys.

## Tests

```powershell
.\.venv\Scripts\python.exe -W error -m unittest discover -v
```

See [AGENTS.md](AGENTS.md) for optional desktop checks, local replay data and
the next development task. PNG replay runs without animation delays, but it
cannot predict a different move's outcome. See the [training plan](notes/plan.md#animation-free-training).
