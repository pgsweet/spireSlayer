# Campaign handoff

Snapshot after the v4 hybrid run and [PPO pilot](plan.md#ppo-training).
Read [AGENTS.md](../AGENTS.md) before changing anything. Leave training
stopped unless requested.

For reported training bugs, the user wants a focused fix, a brief
test and a short completion message. Leave unrelated work for later.

## Resume safely

- Windows, Python 3.13, project `.venv`. Run commands from the repo root.
  [Dashboard](http://127.0.0.1:8766/#simulator) on the PC, or the existing
  private [Tailscale route](../README.md#phone-access) on the phone. No
  live game window required. Never send live input or change the game save.
- PPO run `1855907281086845` reached **1491 updates** with 59 Act 1
  assessments. Update 1492 exhausted the original three reserves. A
  disposable copy completed it on the fourth reserve. Nine more updates
  reach the existing target of 1500. The earlier update 500 recovery copy
  is under `runs/ppo-baseline-1855907281086845-u500/`. The requested
  continuation targets update 1500 with expanded training and outcome
  rewards only. Check the dashboard before acting. The user controls
  stop and resume. See the [matched timings and bonus pilot](plan.md#ppo-training).
  The faster campaign host takes effect automatically when a job starts.
  The matched 12-update continuation took 58.452 s versus 81.637 s.
  Median warm time was 4.251 s including learning and saves. Assessments,
  startup and late campaigns can increase the time for a full session.
  [Live Play](http://127.0.0.1:8766/#live) defaults to the latest saved
  PPO update and also offers earlier evaluated updates. Keep the game
  closed until the user launches it. The update 270 backup under
  `runs/route-1855907281086845-u270/` is for [replay](plan.md#ppo-update-271).
- Campaign run `2635103826830033` stopped after **330 generations**.
  Preserve the 50-network adaptive hybrid population, 13 assessments
  and generation 306 qualification leader. Two-room generation 20 is
  independent. Check the running dashboard before using those numbers.
  [PPO](../README.md#ppo-training) is a separate simulator tab with a
  separate checkpoint. Never use **Campaign > New run** to start PPO.
  Choose **Campaign** in Live Play for the existing champion list.
- Previous run `1005279504291770` completed **500 generations**. Generation 472,
  model #19 led qualification. The supported game assembly is back.
  Spire Observer 0.6.0 is installed. The verified 0.5.0 backup is under
  `runs/SpireObserver-0.5.0-before-card-purpose`. The restarted dashboard
  loaded the same run, 20 assessments and two-room generation 20.
  The [first 0.4.0 audit](plan.md#campaign-playtest-follow-up) verified
  gold and card offers. Treasure and hand prompts retain offline coverage.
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
- Check current state first. If busy, leave it running. **Continue** adds
  generations with the original settings. **New run** defaults to 50 models,
  500 generations with adaptive maps, learned embeddings and the reward
  curriculum. Hybrid learning starts unchecked.
  It replaces the resumable population on first successful save.
  Do not start either without user
  direction. A cancelled job can resume from the last completed generation.

```powershell
$s = Invoke-RestMethod http://127.0.0.1:8766/api/benchmarks
$s.busy
$s.act | Select-Object status,generation,target,limit,error
```

If the server is offline, see [Windows setup](../README.md#simulator-benchmark).
The existing private server uses `--port 8766 --tailscale` with
`--isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2"`.
Check for an existing process first. Look for recent dashboard logs under `runs/`.
The active database is `runs/simulator-dashboard/act-training.sqlite3`.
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
- [PPO](../src/ppo_training.py) starts a single v4 learner. Each update
  uses 40 games across all 20 training maps. Only complete batches can
  update the policy. Every 25 updates the frozen policy plays the Act 1
  panel after the checkpoint commits. Continue restores Adam and resumes
  a missing assessment before collecting new training data.
- [Worker](../src/act_worker.py): keep isolation, host pins, weight digests
  and 64-trial cap. Row 16 is the grid maximum. The boss can be on
  row 15 in Act 2 and row 14 in Act 3.
  Generation 515 failed before saving because Act 2 ended on row 15.
  Fixed in `6638e33`; no manual retry or database repair is pending.
  See [contracts and migrations](../CODE_BIBLE.md#campaign-training).

## Speed checks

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

1. Verify an Act 3 victory on a native trace. [Update 271](plan.md#ppo-update-271)
   reached two different Act 3 bosses and lost both fights.
2. Investigate remaining simulator errors from the first worker traceback:
   event fights beyond Dense Vegetation, The Lantern Key and Battleworn Dummy,
   ambiguous roster or hand, death or
   revival evidence, concurrent prompts and exhausted action budgets.
   Preserve rejected cases as errors. Never silently substitute maps.
3. Measure learning on [Act 1 holdouts](../README.md#unseen-maps), separate
   from training. A previous 400-to-500 comparison did not show a clear
   gain. Compare multiple populations and report invalid attempts separately.
4. For future speed work, profile long late-game campaigns, checkpoint
   writes and retries separately. More steps per trial can increase wall
   time even at the same steps per second.
5. The [first curriculum pilot](plan.md#curriculum-pilot) tested a different
   easy-first schedule. Compare independent v4 populations on frozen
   holdouts and probe event follow-ups before claiming a strategic gain.
