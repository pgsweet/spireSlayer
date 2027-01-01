# Simulator and V10 speed checks

## Matched Act 1 evaluation

The 100× target compares 50 fresh process launches with the median time
for the same 50 trials on warm workers. It measures the benefit of pooling
over repeated launches. To measure the improvement from this change,
compare seconds in the same row across builds.

The latest repeat after the V10 encoding changes measured **67.09×**.
Build and verification took 5.130 s, fresh processes 36.742 s, and the first
pooled batch 5.599 s. Seven warm evaluations took 0.739, 0.629, 0.538,
0.520, 0.566, 0.548 and 0.504 s. The median was 0.548 s. Full generations
including breeding and saves had a median of 0.816 s. All result and reload
checks passed. The 100× assertion failed and would have required a median
of at most 0.36742 s. See `runs/speed-next-act.log` locally.

### Earlier dispatch comparison

| Windows, 16 logical CPUs | Before | After |
| --- | ---: | ---: |
| Temporary build and verification | 6.208 s | 5.160 s |
| Fresh processes | 44.504 s | 36.559 s |
| First pooled batch | 5.109 s | 5.429 s |
| Median of seven warm evaluations | 0.664 s | 0.543 s |
| Median of seven generations with breeding and saves | 0.951 s | 0.773 s |
| Fresh / median warm | 67.03× | 67.34× |

The explicit 100× check failed. At 36.559 s fresh, the median needs to be
0.36559 s or less, about a third below the current time. The existing 50×
minimum remains in place. The new first pooled batch took 0.320 s longer.
Warm evaluation used 18.2% less wall time and full generations used 18.7%
less. Fresh-process times also changed substantially between runs, so keep
both measurements and repeat them before extrapolating.

The check compared every result to the cold run and verified the policy
v2 digest across all 3,738 steps. It also reproduced the first training
batch and reloaded the saved history. The seven warm times in seconds were
0.678, 0.560, 0.551, 0.543, 0.539, 0.515 and 0.528. Local logs are
`runs/speed100-base.log` and `runs/speed100-final.log`.

```powershell
.\.venv\Scripts\python.exe -B -u -W error -m tests.check_act_speed --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --repeats 7 --target 100
```

### What changed

- The Act 1 host uses the campaign's headless dispatch and shared property
  readers. Each game still reads its own current values. The gameplay
  source pins, snapshot hashing and prompt provenance remain unchanged.
- Up to 17 Act 1 workers can overlap computation and pipe waits. The last
  complete matching panel supplies a step count for each map and slot.
  Long games start first. When the other map is within 8% of the longest
  waiting job, the same worker can reuse its verified immutable weights.
  The second game stays available to idle workers. Both games execute in
  full and independently verify the returned policy.
- Pooled weight requests use a 256 KiB Windows pipe. The response path,
  mixed area assignments, 16 campaign workers, four replay processes,
  isolation and 64-game lifetime cap stay the same.
- The faster .NET compilation settings changed trace evidence, sometimes
  only after ten repeats. They were discarded. Leave the runtime settings
  intact. A larger native reply pipe also failed to show a consistent gain.

## V10 Balanced replay

These checks used the [same five-update schedule](balanced-replay.md#isolated-timing-check)
2456003 from Boss replay update 2,400 in separate stores. Each job used
CUDA and 40 campaigns per update. Timings exclude the initial archive copy
and verification. No scheduled assessments occur in five updates.

### Replay and combat encoding

| Same parent and schedule | Before | Final |
| --- | ---: | ---: |
| Simulator setup | 10.792 s | 10.990 s |
| First update | 17.807 s | 17.505 s |
| Mean of updates 2–5 | 9.539 s | 9.141 s |
| Collection, warm | 6.429 s | 6.322 s |
| Final replay wait, warm | 0.185 s | 0.106 s |
| Learning, warm | 2.600 s | 2.450 s |
| Save, warm | 0.277 s | 0.227 s |
| Total of all five updates | 55.961 s | 54.069 s |
| Simulator steps per second over all five | 2,161 | 2,237 |
| Replay prediction, combined worker seconds per warm update | 8.343 s | 1.608 s |
| All replay work, combined worker seconds per warm update | 17.978 s | 10.673 s |

The final warm mean fell **4.2%**. The four times were 9.882, 8.999,
8.888 and 8.795 s. Prediction was **5.2×** faster in combined worker time.
Replay runs alongside collection, so only the final wait adds wall time.
The four warm updates averaged 210 optimizer batches over three passes.
Save and collection times vary. This short check excludes scheduled
evaluations and cannot establish an overnight time saving.

All four five-update runs reproduced the same 200 campaign records,
120,945 simulator steps, 43 verified pairs out of 60 attempts, no retries
and a successful learner reload. Normal floating-point variation remains
possible across updates. The local stores in order are
`runs/speed-next-baseline`, `runs/speed-next-fast`,
`runs/speed-next-batch` and `runs/speed-next-final`.

V10 now reuses immutable combat features and frozen embedding tables.
The GPU receives one copy of each distinct embedding reference and an
ordered index for every occurrence. A synthetic CPU check on 336 changing
combat frames with one frozen actor cut encoding time by 24–39% at one,
two and six enemies. On a separate 18,150-decision synthetic workload,
median GPU replay preparation fell from 274 to 122 ms and the full learning
pass from 1.023 to 0.897 s. These measurements cover parts of an update.

The first matched campaign check after those changes was effectively flat
at 9.62 s warm versus 9.54 s before. It also added pair and delay counters.
Of 2,712 native choices across the four warm updates, 153 took at least
10 ms. Those calls accounted for 25.56 of 26.93 combined worker seconds
in choices. Only 102 of 14,053 turn ends crossed the same threshold,
accounting for 1.39 of 38.40 worker seconds. Worker totals now include
completed paired games. Earlier logs omitted both halves of each pair.
Compare wall time across versions and compare native totals only between
versions with identical coverage.

Two experiments explain the final configuration.

- In a frozen replay of all five actors, removing the headless idle sleep
  changed collection including final replay wait from 7.057 s to 7.187 s
  warm. Both runs reproduced all 200 base records and the same 43 verified
  alternatives. Keep the 100 microsecond setting. No native patch changed.
  Compare `runs/speed-next-frozen100.log` and `runs/speed-next-frozen0.log`.
- Grouping 64 frozen V10 decisions without limiting CPU math threads
  regressed to 15.20 s per warm update. Four replay processes could each
  start parallel matrix products alongside the 16 game workers. Limit
  each replay child to one BLAS thread. This leaves the learner settings,
  256-decision optimizer batches and game rules intact. The independent
  frozen check with one thread also matched all 43 alternative digests
  in `runs/speed-next-one.log`.

### Earlier worker and gradient comparison

The first optimization shares the column layout, compresses embedding
addresses and accumulates the hand, menu, inventory and repeated token
gradients in one buffer. In a synthetic 15,000-decision check, peak allocated
GPU memory fell from 872 to 740 MiB. The second optimization groups only
the frozen prediction pass into up to 1,024 decisions. On a separate synthetic
replay this cut median prediction time from 0.169 s to 0.070 s, with equal
outputs. Peak allocation for that test rose from 802 to 1,011 MiB.
Optimizer batches, learning rate, masks, targets and game rules stay fixed.

| Balanced replay | Original | Worker and gradient changes | Also grouping predictions |
| --- | ---: | ---: | ---: |
| Setup | 12.72 s | 10.75 s | 10.74 s |
| First update | 17.36 s | 18.37 s | 18.05 s |
| Mean of updates 2–5 | 10.54 s | 9.54 s | 9.93 s |
| All five updates, excluding setup | 59.53 s | 56.53 s | 57.78 s |
| Steps per second over all five | 2,032 | 2,139 | 2,093 |
| Collect campaigns, warm | 7.21 s | 6.42 s | 6.69 s |
| Wait for replay, warm | 0.23 s | 0.26 s | 0.26 s |
| Learn, warm | 2.94 s | 2.71 s | 2.63 s |
| Save, warm | 0.12 s | 0.09 s | 0.30 s |

Both repeats matched **all 200 campaign records and 120,945 steps**,
including the individual trace hashes. Both had zero replacements, 43
verified pairs out of 60 attempts and an exact learner reload. Each warm
update averaged 210 optimizer batches across three passes. Independent GPU
runs can differ in low-order floating-point bits. Matching campaign records
does not establish bit-for-bit identity of separately trained learners.

The final build used 5.8% less warm wall time than the original. The frozen
prediction change reduced learning time again while the overall time rose
relative to the intermediate check. Collection and saving varied by more
than this extra saving. The first update also took longer than the original.
Four warm updates give a cost check only. Measure several worker lifetimes
and scheduled evaluations before changing an overnight estimate.

The native choice timer deserves a separate check. It varied from 1.59 to
10.64 aggregate worker seconds per warm update on the final build, versus
0.91 to 3.99 in the original run. Total native work averaged 32.97 versus
33.44 worker seconds. These counters cover ordinary instrumented games,
overlap across workers and exclude paired games. They cannot be added
to wall time. No campaign gameplay or native choice code changed.

The local records are under `runs/dec31-balanced-2456003/balanced_replay`,
`runs/speed100-v10` and `runs/speed100-forecast-v10`. Both repeats used
the Balanced arm of `tests.check_v10` and compared records with the first
directory by update and slot. To repeat the complete two-arm comparison
with the same parent available and a new output directory, run

```powershell
$env:PYTHONPATH=(Resolve-Path runs/torch-prototype).Path
.\.venv\Scripts\python.exe -B -W error -m tests.check_v10 --history runs/simulator-dashboard --source 2400 --isolated-simulator "D:\Steam\steamapps\common\Slay the Spire 2" --folder runs/balanced-speed-repeat --updates 5 --run-id 2456003 --balanced-replay --cuda --timing-only
```
