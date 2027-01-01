# Campaign handoff

## Start here

Before launching, check the [dashboard](#check-the-dashboard) for any
subsequent job. Mixed V10 Boss replay `823134075269537` finished 2,500
updates. Use the [Balanced replay preset](../README.md#v10-balanced-replay)
from its retained **2,400** actor. The [new panel](balanced-replay.md)
found 49 wins versus 33 at 2,500 and 35 for Forecast in 500 campaigns
per policy. The [prior comparison](boss-replay-2500.md) found 93, 72 and
69 wins respectively across 1,000 other campaigns. Group positions
851–1,000 are now development data. Keep the separate final panel sealed.

The verified Boss replay learner copy is under
`runs/boss-replay-2500-before-balanced/`. Keep using the active dashboard
store for warm starts. The cost checks are disposable. After a first save
use Continue. The old run stays on disk. For frozen comparisons against
the recorded parent see [check the next run](balanced-replay.md#check-the-next-run).

The [V10 speed checks](worker-speed.md#replay-and-combat-encoding) use
the same source and schedule in disposable stores. The local project
environment includes `threadpoolctl` from `requirements.txt`. It keeps
the four replay workers at one BLAS thread each. No change to the warm
start, assessment schedule or saved learner is required. The dashboard's
worker totals now include both completed games of a replay pair.

[Observer 0.9.2](../live/README.md) adds scrolling for large draw,
discard and exhaust prompts. Check the game log for `prolonged wait`
if combat stalls again. Verify these changes in supervised live play.

Observer 0.9.1 addresses three live hand waits after
Armaments, the Droplet of Precognition draw picker and a locked request
file. Offline regressions pass. Check for a same-turn decision after an
upgrade and a completed draw choice in the next supervised game.

Observer 0.9.0 added live card review, scrolling
deck selections, Crystal Sphere divinations and Test Subject revival
support. These are offline-tested changes. Live verification remains
open. The training host already handles the revival separately.

Mixed V10 Forecast run `181004427499397` completed 2,500 updates
from Focused `1344261900747977` update 2,000 via Tactical
`2103352025782436` update 100. The [overnight report](forecast-2500.md)
separates training, recurring, rotating and frozen development results.
The [overnight preset](../README.md#v10-boss-replay) applied to
Forecast and used that run's own latest actor. The earlier Tactical
preset used a different policy and objective.

The [quiet-turn replay](forecast-2500.md#defend-when-another-card-was-playable)
found 1,023 of 1,517 Forecast Defends had no other kind of card playable.
Use the [new breakdown](../README.md#defend-with-no-incoming-attack) for
future training rows. Do not label historical quiet rates as mistakes.

See the [follow-up plan](next-steps.md#before-the-next-training-run).
Preserve the current learner. Leave training and Live Play idle unless
the user requests them. No live trials were part of this analysis.
The [Forecast pilot](mixed-regression.md#forecast-pilot) and earlier
[averaging comparison](mixed-regression.md#additional-averaging-windows)
are historical. Keep the [repaired losses](mixed-regression.md#two-verified-losses)
separate from the original invalid counts.

The [reset comparison](mixed-regression.md#focused-reset-comparison)
found no clear restart benefit. The [private continuation](mixed-regression.md#intact-continuation-and-averaging)
in `runs/focused-intact-2100/continuation` is a **different store**
with the same run ID as the Focused baseline. Never use the number alone
to select a store. Only the active dashboard controls the user's job.
[Replayed finishes](mixed-regression.md#checking-missed-finishes)
confirmed 56 legal immediate Strike wins after observed Defends.
Keep that diagnostic out of the policy and learning targets.
Across [two development panels](mixed-regression.md#second-development-panel-and-combined-results)
the four-actor average won 30/1,000 versus 23 for the source and 24
for update 2,100. The difference remains uncertain. The
[duration pilot](mixed-regression.md#duration-pilot) lost ground. Leave
the experimental arms offline. For the saved comparison use
`runs/focused-intact-2100` and `runs/secondary-2100`. Both sets of
group positions 901–1000 are now development data.

### First V10 run

V10 targeted run `2684024890816279` completed 100 updates from mixed
V8 update 500. Check the [dashboard](#check-the-dashboard) before acting.
The [frozen results](mixed-regression.md#v10-update-100) improved Act 1
clears from 299 to 328 of 500, with 105 Act 3 entries and no wins.
The policy still healed in 1,565 of 1,577 full-HP opportunities with
Smith available. Retain both reference policies.

The second short test used **Warm start**, **Update 100**,
**V10 · Targeted replay**, **Returning · both areas** and **100** updates.
**Continue** resumes the saved objective and optimizer. In the
[isolated comparison](mixed-regression.md#v10-weighted-replay), Targeted
replay reached 37 final bosses and won twice on 499 shared campaigns.
Weighted replay reached 16 and won none. Keep Weighted replay experimental.
No experimental learner was deployed. Leave busy jobs running unless
the user requests a pause.

### Earlier mixed training

Mixed V8 run `4060282957518679` finished at the 2,500-update limit.
It started from update 1,976 of `3322684396578780`. Keep mixed update
500 as the reference. After the [first comparison](mixed-regression.md#frozen-comparison-after-100-updates)
we ran two [independent replications](mixed-regression.md#independent-rate-replications).
The lower learning rate (0.00003) beat control (0.0001) on Act 1 clears,
Act 3 entries and wins in all three schedules. It matched the source's
31 final boss visits on average. Keep the fresh maps separate.
The isolated learners are in `runs/learning-1976002/`,
`runs/learning-2016002/` and `runs/learning-2056002/`. Ignore the incomplete
1976003 control with overlapping draws. No experimental weights were
deployed. The lower rate is available as **V8 · Lower rate** and in V10.
See [next steps](next-steps.md#before-the-next-training-run).

Keep the [prompt pilot](mixed-regression.md#frozen-prompt-comparison)
experimental. Its 976 completed pairs included 660 Heal versus Smith
comparisons. On 498 matched campaigns it reached 38 final bosses versus
26 for the lower rate alone. It also cleared Act 1 less often, took 6.10 s
per warm update and reinforced full-health healing. The 47 archived menu
probes are offline predictions. No new live games were played.

The [25-update V10 pilot](mixed-regression.md#frozen-v10-comparison)
cleared Act 1 on 307/500 versus 299/500 for update 500, but reached
Act 3 on 79 versus 111. It still healed at every observed full-HP rest
with Smith available. Retain the baseline. Results under
`runs/v10-test-2136002/` are isolated. Group positions 951–1000 are
now development maps. No live V10 run has been measured.

The earlier standard V8 and experimental V9 ten-update branches did
not improve Act 1 clears over update 500. See [recovered trials and pilot](plan.md#mixed-recovery-and-v9).

The original run starts every campaign in Overgrowth with zero prior runs.
On the same 246 valid independent map pairs, changing the prior run count
to one cut Act 1 clears from 203 to 71. The [live V8 audit](plan.md#live-v8-audit)
found four clears in 13 ordinary random games. We have no matched live
replay proving full simulator parity. See the [controlled results](plan.md#returning-player-evaluation).

The [mixed V8 pilot](plan.md#mixed-v8-training) used disposable stores.
Warm starts use a fresh optimizer and fresh value estimates. Each update draws 20
games per area with one prior run. Use campaign results by area and the
[frozen CLI](../README.md#frozen-ppo-evaluation) to judge progress.
The frequent Act 1 panel still uses introductory rewards.
The overnight test ended with no unfinished run on Profile 2. The game
and companion exited normally. Profile 1 was untouched.

### Earlier update 1,600 baseline
Read [AGENTS.md](../AGENTS.md) and check the dashboard before acting.
The [follow-up list](next-steps.md) records future speed experiments,
model and evaluation ideas, and unresolved live prompts. See the
[matched simulator checks](plan.md#headless-campaign-dispatch) for
the latest speed work. Preserve game mechanics when optimizing.
Leave the learner stopped unless requested. The dashboard now profiles
each PPO job automatically. See [Job timings](../README.md#ppo-training)
and [isolated V8 measurements](plan.md#v8-job-timings). The measured
updates 1,601–1,605 ran on copies only. Keep their timings separate
from the dashboard's history. The [CPU tests](plan.md#v8-cpu-scheduling-and-attention)
cover the worker sweep, affinity and dispatch order. Leave the dashboard
at 16 simulator workers on this PC, four replay workers and automatic
CPU placement. Use the [isolated comparison](../README.md#cpu-worker-comparison)
with competing games closed to repeat the sweep. The original V8 learner
at 1,600 has a verified SQLite recovery copy under
`runs/ppo-baseline-3322684396578780-u1600/`. Continuation added the
training-only turn projection after that baseline. The live
policy format stays V8. See the [five-update pilot](plan.md#v8-action-outcomes)
and [grouped evaluation CLI](../README.md#frozen-ppo-evaluation). All five groups
have used their 50-map prefixes. Keep the separate fresh panel in reserve.

[CUDA learning](../README.md#optional-cuda-learning) is a local dashboard
launch option. Use the project interpreter with `runs/torch-prototype`
on `PYTHONPATH` and `--ppo-cuda` for V8, V9 and V10.
Check `ppo.v8_backend` after a restart. The default is NumPy. Both
load the same learner, with small numerical differences during training.
See the [matched timings](plan.md#v8-cuda-and-native-profiling). The
dashboard limit is 2,500 updates.

Update 1,500 reached the final boss 273 times on 998 valid independent
campaigns and won 14. Against the same 500 maps, update 1,100 reached
217 in 992 valid attempts and won 18. Blocking regressed late in V7.
A gap between familiar and unfamiliar maps has not been established.
See the [measured results and V8 checks](plan.md#v8-action-outcomes).
Keep the new 500-map panel in reserve for a final check.

V8 uses action-conditioned training outcomes and more detail at small
HP and block values. The upgrade reproduced the saved 50 Act 1 and
100 campaign results before learning. Compare **Combat choices** after
25 updates against its V7 baseline, then check full campaigns at 100.
The four-update paired pilot won 2/160 for each model and did not
show reliable kill recognition. Keep these checks out of learning,
selection and action legality.
Never use a single replay pool for two actor sizes. Each training job
owns its encoder buffer. The [dashboard](../README.md#ppo-training) now reports boss visits and
observed inventory gains separately for training and the latest full
assessment. The totals are derived from existing snapshots, so avoid
interpreting gain frequencies as pick rates. Offline checks passed 809
core Python tests, 92 JavaScript tests and 13 optional PyTorch tests
on both CPU and CUDA.

For reported training bugs, the user wants a focused fix, a brief
test and a short completion message. For speed work, prioritize seconds
saved on full updates and report measured percentage gains frequently.

## Resume safely

- Windows, Python 3.13, project `.venv`. Run commands from the repo root.
  [Dashboard](http://127.0.0.1:8766/#simulator) on the PC, or the existing
  private [Tailscale route](../README.md#phone-access) on the phone. No
  live game window required. Never send live input or change the game save.
- Forecast run `181004427499397` has a verified export at
  `runs/ppo-baseline-181004427499397-u2500/`. The update 2,500 actor
  SHA-256 is `8ce9c02316d5aeffb9119298c691774c2e2847cdf0356ffe594c92ece32e0ec5`.
  The export holds this learner and its history. Use the original
  dashboard store to access earlier full optimizer states. Development
  cases are under `runs/dec30-forecast-2500/` and the matched action
  audit under `runs/dec30-turns-2376003/`. Keep both out of training.
- Tactical run `2103352025782436` has a verified full backup in
  `runs/ppo-baseline-2103352025782436-u100/`. Update 100 actor SHA-256
  `d8bcf632673f18d8aaaf95aa731666bc3da5bd05f69c9dd640a9f2dbd780e15e`.
  A single-run export does not include the previous run's actor.
- Focused run `1344261900747977` has a verified full backup in
  `runs/ppo-baseline-1344261900747977-u2000/`. It contains 2,000 updates,
  80 introductory, 20 recurring and 20 rotating assessments, optimizer
  step 336,582, actor SHA-256
  `319873f46de0524d37cac072b9c1f0ced7cc7584e54e37b2bc7e15f64dbc5a7d`.
  The loader verifies earlier returning host pins on their original rows.
  Use the corrected builds for new returning-player campaigns only.
- The second V10 run has a verified resumable copy at
  `runs/ppo-baseline-4298676096628643-u100/`. It has 100 updates, four
  assessments, optimizer step 13,944 and actor SHA-256
  `411cd8eea8edd29d72f1de541f760d95f5f3528f1782f7ff7ed86f7ba3689b9b`.
  Leave the disposable comparison and rotating assessment copies separate.
- The first V10 update 100 has a verified resumable copy at
  `runs/ppo-baseline-2684024890816279-u100/`. It has four assessments,
  step 13,872 and actor SHA-256
  `d3c759e1a1f91f8c391bed2f33cea7c666fa5245fc9927569635b0e72c516614`.
  The [recovery utility](../README.md#compare-and-restore-ppo-checkpoints)
  copied the run to a separate store. Keep the active database intact.
- The completed mixed V8 run has a verified SQLite backup at
  `runs/ppo-baseline-4060282957518679-u2500/`. It includes 2,500 updates,
  100 assessments and optimizer step 339,678. Final actor SHA-256
  `cbb433a14f497c7bdba71d2743477f376a6423835a8abc4957d85feaf537b8a3`.
  The dashboard reads the old host pins for historical batches. New
  returning-player batches use the corrected hosts. Keep the original
  records and separate replay measurements distinct.
- Update 1,976 has a verified full SQLite backup in
  `runs/ppo-baseline-3322684396578780-u1976/`. SQLite integrity,
  `Checkpoints.load()` and `load_actor(3322684396578780, 1976)` passed.
  Optimizer step 349,881. Actor SHA-256
  `cb290e947eafb847fa8c5bc357e273dbf5a53fe82595bd579b96abf85c4589e9`.
  The next save replaces the latest learner on continuation, or changes
  the active run on a fresh start. An actor export alone cannot restore
  the optimizer. Use `--history` for frozen evaluation of a verified copy.
- At 1,976 the run has **79 Act 1 assessments and 19 full campaign
  assessments**. The latest Act 1 check cleared 46/50 at 1,975.
  The latest recurring campaign at 1,900 cleared Act 1 in 87/100,
  reached Act 3 in 59/100 and won 0/100. These checks used the original
  settings. Expanded training is on and the optional free
  relic bonus is off. The local resumable learner and optimizer are in
  `runs/simulator-dashboard/ppo-training.sqlite3`. Recovery copies under `runs/`
  include `ppo-baseline-3322684396578780-u1500/` for V7,
  `ppo-baseline-3322684396578780-u1000/` for V6 and
  `ppo-baseline-3322684396578780-u500/` for V5.
  The older V4 run `1855907281086845` finished at update 1500.
  **Continue** retains the saved player history. **New run** starts
  from scratch and defaults to returning players in both areas.
  Live Play lists the active V8 or V10 policy. Keep all baseline copies separate.
- V4 update 1492 previously exhausted its three reserve maps. The final
  attempt (`SPIREP239`, draw `4231494953`) hit an unsupported popup in
  Trial → Double Down. Commit `fd4449f` extended per-slot recovery to
  seven reserves. The saved update used the fourth round and recorded
  40 completed games and six replacements. The original host identifies the
  confirmation explicitly and stops before abandoning. Never score an
  incomplete game or silently change its action.
- See the [matched timings and bonus pilot](plan.md#ppo-training).
  The faster campaign host takes effect automatically when a job starts.
  The matched 12-update continuation took 58.452 s versus 81.637 s.
  Median warm time was 4.251 s including learning and saves. Assessments,
  startup and late campaigns can increase the time for a full session.
- [Live Play](http://127.0.0.1:8766/#live) defaults to the latest saved
  V8 update and also offers earlier evaluated V8 updates. Keep the game
  closed until the user launches it. The update 270 backup under
  `runs/route-1855907281086845-u270/` is for [replay](plan.md#ppo-update-271).
- Campaign run `2635103826830033` stopped after **330 generations**.
  Preserve the 50-network adaptive hybrid population, 13 assessments
  and generation 306 qualification leader. Two-room generation 20 is
  independent. Check the running dashboard before using those numbers.
  [PPO](../README.md#ppo-training) is a separate simulator tab with a
  separate checkpoint. Never use **Campaign > New run** to start PPO.
  Choose **Campaign** in Live Play for the existing champion list.

## Earlier runs and live setup

- Previous run `1005279504291770` completed **500 generations**. Generation 472,
  model #19 led qualification. The supported game assembly is back.
  Spire Observer 0.8.1 was installed during the audit to catch short F8
  taps. The 0.8.0 backup is in `runs/observer-080-before-short-keys/`.
  See [live controls](../live/README.md) for verified and pending prompts.
  The verified 0.6.0 backup is in `runs/SpireObserver-0.6.0-before-0.8.0/`.
  The verified 0.5.0 backup is under
  `runs/SpireObserver-0.5.0-before-card-purpose`. The restarted dashboard
  loaded the same run, 20 assessments and two-room generation 20.
  The [first 0.4.0 audit](plan.md#campaign-playtest-follow-up) verified
  gold and card offers. Later V8 runs also exercised treasure and card prompts.
  The [audited launcher](../live/README.md#plan-a-route-before-combat)
  enables provisional act routes with an independent map overlay.
  All seven saved map requests passed Python-to-C# replay. A standalone
  Godot scene verified scrolling, scaling and input isolation. The 0.5.0
  alignment fix is installed. The original offset build is backed up under
  `runs/SpireObserver-0.5.0-before-centering-9dc9ecb`. Verify corrected
  alignment and contrast on the next supervised playtest.
  Do not launch or control the game for checks.
- A compact backup of the earlier baseline under `runs/baseline-1005279504291770-g500`
  reloaded 500 generations, 50 offspring, 20 reports and the same qualification
  leader. It excludes older runs. This backup used v3 and schema 11.
  A **New run** in Campaign enables
  [shared menu scoring and the reward curriculum](plan.md#reward-curriculum-and-shared-menu-scoring)
  by default with learned embeddings. The first successful save replaces
  the resumable population.
  The disposable 12-generation v4 check completed with 600 scored and
  240 qualification trials, no retries, and a verified checkpoint.
  The separate 600-trial Act 1 check matched traces and missed the 50×
  speed gate at 43.42×. Both diagnostic budgets have been used.
- [Hybrid learning](plan.md#hybrid-training-experiment) is optional on
  **New run** with the v4 curriculum. Schema 13 keeps the setting on resume.
  Each network practices twice before frozen scoring. The first isolated
  comparison matched 1,680 games per mode. Hybrid averaged floor 5.54
  against 6.64 for evolution alone on 50 valid holdout pairs. That release's
  Act 1 trace comparison passed with a 49.70× speedup, below the 50× gate.
  Neither diagnostic modified the active run.
- [Offline reward probes](plan.md#campaign-playtest-follow-up) found
  strong position sensitivity across all ten retained champions.
  [Curriculum pilot](plan.md#curriculum-pilot) run 7 used all 2,600
  authorized trials. One paired run gave mixed evidence. No further
  simulation, policy changes or dashboard training are pending.
- Previous run `1177517786996430` completed **500 generations** under schema 10.
  Generation 392, model #08 led qualification. The new schema 11 schedule,
  archive descendants and exploration apply to new runs only. The public
  beta failed both build fingerprints. Recheck compatibility on branch changes.
- Previous run `271521073690616` finished 500 generations. The generation 498
  [potion reward fix](plan.md#dynamic-species-and-simulator-regressions)
  passed on a disposable checkpoint copy. Generation 417, model 35 ranked
  first in that run. The verified local backup under `runs/pre-top10-271521073690616-g497`
  contains this run's 497 champions and all 50 offspring. Measurement
  files remain in the original dashboard directory. A disposable migration
  reloaded all 19 assessments, 497 generations and 50 offspring.
- Earlier run `2132110296526118` completed **500 generations** on fixed
  pairs with 25 models and learned embeddings. Its 20 historical reports
  are unchanged. Continue retains the pre-species breeding schedule.
  Use **New run** for [dynamic species](../README.md#three-act-training).
  All new species tests used separate databases.
- At the earlier speed check the dashboard was idle at **500 completed generations**
  on run `3244083835622030`, with two rotating maps, learned embeddings
  and 20 assessments. All benchmark generations after 500 were disposable.
- The earlier run had **260 completed generations** with
  adaptive maps and learned embeddings. Its verified backup is under
  `runs/baseline-1400816693619869-g260` with all ten assessments. The
  [experiment summary](plan.md#experiments-after-the-500-generation-baseline)
  records the two completed runs and the next comparison.
- The earlier dashboard showed **500 completed generations** for the fixed-pair
  baseline. Its local backup under `runs/baseline-548070533329588-g500`
  reloaded with 283 Act 2 entries, no Act 3 entries and eight retries.
  Both generation 500 champion cases matched. Two isolated replays of
  generation 501 matched and were never saved. The 20 frozen assessment
  reports are separate from the database.

## Check the dashboard

If busy, leave it running. In the genetic Campaign tab, **Continue** adds
generations with the original settings. **New run** defaults to 50 models,
500 generations with adaptive maps, learned embeddings and the reward
curriculum. Hybrid learning starts unchecked. A new run replaces the
resumable population on first successful save. Do not start either
without user direction. A cancelled job can resume from the last
completed generation.

```powershell
$s = Invoke-RestMethod http://127.0.0.1:8766/api/benchmarks
$s.busy
$s.ppo | Select-Object run_id,status,update,target,action,turn,v8_backend,extended,mixed,source,relic_bonus,blocked,error
$s.ppo.assessments | Select-Object -Last 1
$s.ppo.campaign_assessments | Format-Table update,valid,invalid,clears,act3,victories
$s.act | Select-Object status,generation,target,limit,error
```

Always enable [private phone access](../README.md#phone-access). The CLI
requires Tailscale even when the legacy flag is omitted. Verify the full
Serve URL and `/api/benchmarks` through Tailscale after every restart.
If the server is offline, see [Windows setup](../README.md#simulator-benchmark).
The existing private server uses `--port 8766 --tailscale` with
`--isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"`.
Check for an existing process first. Look for recent dashboard logs under `runs/`.
The separate genetic Campaign database is `runs/simulator-dashboard/act-training.sqlite3`.
Use read-only SQLite for inspection and SQLite backup to a disposable
directory for save/reload tests. Never commit local runs, logs or weights.

## Training contract

The goal is single-player Ironclad Standard A0 through the Act 3 boss.
One network makes all strategic choices, including Ancient prompts, map,
combat and rewards. No hand-coded strategy, action labels or seed inputs.
The legal mask comes from verified simulator data, never screenshots.

- The [scheduler](../src/act_training.py) gives all parents the same
  set of maps. Current adaptive runs use 2, 3, 5 or 10 maps. A failed trial
  can trigger up to three whole-batch retries on the same maps with a new
  common draw. Validation errors stop the job. Never score partial batches.
- [Campaign](../src/campaign.py) and [pilot](../tests/check_act_pilot.py)
  validate every act. New species runs use mean fitness then clears and
  a separate 20-map qualification for the archive. V4 measures fights after
  optional rewards to schedule early maps. Keep holdouts out of calibration.
  Legacy runs retain their saved ranking and breeding rules.
- [PPO](../src/ppo_training.py) trains one V4–V8 learner on 40 complete
  games per update. Original mode plays each of 20 maps twice. Expanded mode
  uses 40 distinct maps, with up to ten revisits for V4/V5 and 16 for
  V6. V6 favors maps with repeated Act 2 or Act 3 boss or elite losses.
  V7 and V8 reserve up to eight Act 3 revisits and draw at least 32 maps
  uniformly from pools of 2,000 and 8,000 seeds respectively. Earlier
  expanded modes use 500 seeds. Frozen evaluations run every 25 updates
  for Act 1 and every 100 expanded updates for the full campaign.
  Continue restores the model and Adam and finishes any pending evaluation
  first. The optional independent evaluation uses 500 maps for V7 and V8
  and 200 for older versions. It has no dashboard writes or replacement
  seeds. V8's separate `--fresh` panel also has 500 maps.
- [Worker](../src/act_worker.py): keep isolation, host pins, weight digests
  and 64-trial cap. The input grid has 16 rows. The boss can be on
  rows 15–17 in Act 2 and 14–17 in Act 3.
  Generation 515 failed before saving because Act 2 ended on row 15.
  Fixed in `6638e33`; no manual retry or database repair is pending.
  See [contracts and migrations](../CODE_BIBLE.md#campaign-training).

## Speed checks

See the [worker and V10 measurements](worker-speed.md) for the current
16-thread machine. The seven-repeat Act 1 test passed the 50× minimum
and missed 100×. Preserve the full-trace check across worker lifetimes.
Earlier .NET optimization changed a trace after several matching batches.
The CUDA changes leave the learning schedule and saved model formats intact.

Run only while training is idle. [Campaign commands](../README.md#campaign-performance)
cover read-only replay and disposable training. Compare identical population,
maps, draw, steps and full result digest. Generation 515's old digest is
**not** the expected digest for the next generation of a later checkpoint.
Time cold starts, warm batches and total elapsed time separately.

On the 16-thread Windows machine, generations 501–516 of run
`3244083835622030` gave 800 scored trials with 123,666 steps. Each
generation timed the full matrix through breeding and SQLite commit.
The baseline and first optimized check used temporary databases with
the saved parents and ranking history. The dashboard check ran the job
on a full SQLite backup. All three agreed on every summary and trace.

| Seconds | First | Warm median | Maximum | Sum of 16 | Within 2 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before (45a54c5) | 5.56 | 2.67 | 6.74 | 51.78 | 1 |
| Optimized, same timing harness | 6.28 | 1.96 | 6.28 | 40.51 | 10 |
| Optimized, dashboard job | 6.42 | 1.99 | 6.42 | 40.90 | 8 |

The full job took 48.46 s including setup and shutdown. All offspring
reloaded byte for byte. No assessment fell in this interval. No generation
beat one second. More workers delayed the 64-trial restart beyond this
window, so the total gain can vary over long runs. The retry on generation
504 reproduced an invalid death/revival sequence on SPIRETRAIN08, network
21, draw 20504 at step 229. The whole attempt was discarded.

For this exact checkpoint only, add `--expect-digest 98c600f18d346d461adc964407e84ba14ee0d7bd365f2ce0847069ecdfa9eff0`
to the 16-generation check. Its two-second maximum gate failed.
The separate 50-map assessment matched the saved generation 500 report
twice. Build took 5.13 s, first assessment 5.86 s and reuse after 31 s
idle 1.77 s. Reuse keeps up to 12 additional workers resident after the
first assessment of a training job.

- Generation 515: 50 trials, 8,141 steps. Median warm evaluation 1.877 to
  1.770 s. With the same frame/menu optimization, grouping host restarts
  reduced 24 batches from 58.835 to 50.342 s (51.137 s repeat). These are
  evaluation timings only. [Evidence](plan.md#act-1-boss).
- The [fixed Act 1 benchmark](../README.md#act-1-performance) compares
  against fresh processes. The species release check measured 5.467 s preparation,
  40.024 s fresh, 5.411 s cold pool and 1.020 s median warm evaluation.
  The 39.24x result missed the 50x gate. Median full warm training took 1.234 s.
  Do not confuse that ratio with incremental campaign speed gains.
- A disposable copy saved and reloaded generations 515 and 516.
  For new changes run:

```powershell
.\.venv\Scripts\python.exe -W error -m unittest discover
node --test tests/trial_progress.test.cjs
```

## Open work

Prioritize [training environment coverage](next-steps.md#before-the-next-training-run)
over the older investigations below.

1. Inspect the first recorded PPO training victory at update 663 in
   the saved batch evidence. Compare later-act outcomes against frozen
   evaluations. A recorded training win alone cannot establish performance
   on unseen maps. Keep the holdouts out of training and model selection.
2. Returning-player builds now verify the Trial confirmation, Fabricator
   retaliation, first-turn Test Subject revival and Battleworn Dummy
   opening victories. Confirmed abandonment has its own terminal result.
   For other errors, inspect the first worker
   traceback. Keep unsupported event fights, ambiguous rosters or hands,
   unverified revivals, concurrent prompts and exhausted budgets unscored.
3. Measure learning on [Act 1 holdouts](../README.md#unseen-maps), separate
   from training. A previous 400-to-500 comparison did not show a clear
   gain. Compare multiple populations and report invalid attempts separately.
4. For future speed work, profile long late-game campaigns, checkpoint
   writes and retries separately. More steps per trial can increase wall
   time even at the same steps per second.
5. The [first curriculum pilot](plan.md#curriculum-pilot) tested a different
   easy-first schedule. Compare independent v4 populations on frozen
   holdouts and probe event follow-ups before claiming a strategic gain.
