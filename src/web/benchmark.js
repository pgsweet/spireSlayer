"use strict";

// This script loads before app.js, which owns routing, connection state and polling.
// The baseline is a checkpoint even if generation one never finished.
const hasCheckpoint = (t) => t.before != null || t.generation > 0;
const holdoutDue = (t) => t.validated_generation < t.generation;
const itemName = (id) => id.replace("_IRONCLAD", "").toLowerCase().split("_").map(title).join(" ");
// A nonlinear scale keeps the two-room milestones distinct on the full Act 1 ramp.
const progressStops = [
  [0, "#f46469"], [20, "#fa904d"], [40, "#f4bd50"],
  [65, "#efdc62"], [90, "#bedc65"], [100, "#52ce85"],
];

function trialProgress(r) {
  if (!r) return null;
  if (r.outcome === "boss_clear") return 100;
  if (r.outcome === "death") {
    const row = r.route?.at(-1)?.row;
    if (!Number.isInteger(row) || row < 1 || row > 16) return null;
    // Entering the boss room is not the same as defeating it.
    return row <= 3 ? (row - 1) * 20 : 40 + (row - 3) * 50 / 13;
  }
  if (r.first_won === false) return 0;
  if (r.first_won === true && typeof r.second_won === "boolean") return r.second_won ? 40 : 20;
  return null;
}

function progressColor(value) {
  const i = progressStops.findIndex(([stop]) => stop >= value);
  const [end, color] = progressStops[i];
  if (value === end) return color;
  const [start, previous] = progressStops[i - 1];
  return `color-mix(in srgb, ${previous}, ${color} ${100 * (value - start) / (end - start)}%)`;
}

function outcome(r) {
  const value = trialProgress(r);
  if (value == null) return "Pending";
  if (value === 100) return "Act 1 boss defeated";
  if (r.outcome === "death") return "Lost on row " + r.route.at(-1).row;
  return r.second_won ? "Won both fights" : r.first_won ? "Lost fight 2" : "Lost fight 1";
}

function trialStyle(r) {
  const value = trialProgress(r);
  return value == null ? "" : `style="--progress-color:${progressColor(value)}"`;
}

// Display only. The policy never sees these descriptions or trial results.
function inventory(t, trial) {
  if (!trial) return "<p>Awaiting trial results</p>";
  const plus = trial.card_upgrades > 0;
  const effects = {
    STRIKE_IRONCLAD: "Deals 6 damage.",
    DEFEND_IRONCLAD: "Adds 5 Block.",
    BASH: "Deals 8 damage and applies 2 Vulnerable.",
    SETUP_STRIKE: plus ? "9 damage and 4 Strength this turn." : "7 damage and 3 Strength this turn.",
    BLOOD_WALL: plus ? "Trades 2 HP for 20 Block." : "Trades 2 HP for 16 Block.",
    TREMBLE: plus ? "Applies 4 Vulnerable." : "Applies 3 Vulnerable.",
    BURNING_BLOOD: "Restores 6 HP after combat.",
  };
  const entry = (id, count, reward = false) =>
    `<div class="item${reward ? " reward" : ""}"><b>${count > 1 ? count + " &times; " : ""}${itemName(id)}${reward && plus ? "+" : ""}</b>
    <span>${effects[id] || "Effect unavailable"}</span></div>`;
  const cards = Object.entries(t.starter.cards);
  const size = cards.reduce((n, [, count]) => n + count, 0) + Number(!!trial.card_taken);
  return `<div class="row"><strong>${trial.seed} · Draw ${trial.draw_seed}</strong><span>${outcome(trial)}</span></div>
    <h3>Deck · ${size} cards</h3>
    ${trial.card_taken ? entry(trial.card_taken, 1, true) : ""}
    ${cards.map(([id, count]) => entry(id, count)).join("")}
    <h3>Relics</h3>${t.starter.relics.map((id) => entry(id, 1)).join("")}`;
}

const simulator = {
  data: null,
  selected: null,
  network: 0,
  trainingNetwork: 0,
  trial: null,
  generation: "",
  sending: false,
  submitted: null,
  get locked() {
    return this.sending || this.data === this.submitted || !$("#problem").hidden;
  },
  beginRequest() {
    this.sending = true;
    $("#startTraining").disabled = true;
    $("#newTraining").disabled = true;
    $("#startBench").disabled = true;
  },
  finishRequest() {
    // A poll may have rendered during the POST. Wait for a newer snapshot.
    this.submitted = this.data;
    this.sending = false;
    refresh();
  },
  url() {
    return "/api/benchmarks" + (this.selected ? "/" + this.selected : "") +
      (this.generation ? "?generation=" + this.generation : "");
  },
  openLaunch(fresh) {
    const t = this.data.training;
    const replacing = fresh && hasCheckpoint(t);
    const max = fresh ? t.limit : t.limit - t.generation;
    this.launch = { training: t, fresh };
    $("#trainingLaunchTitle").textContent = fresh ? "New simulator run" : "Continue training";
    const summary = $("#trainingSummary");
    if (replacing)
      summary.textContent =
        "Start with a fresh population? The generation " + t.generation +
        " checkpoint will be archived when the new baseline is saved.";
    else if (fresh) summary.textContent = "Start with a fresh population.";
    else summary.textContent = "Add generations to the checkpoint at generation " + t.generation + ".";
    $("#trainingRange").textContent = "(1 to " + max + ")";
    const input = $("#trainingGenerations");
    input.max = max;
    input.value = Math.min(5, max);
    $("#confirmTraining").textContent = replacing ? "Start new run" : fresh ? "Start training" : "Continue training";
    $("#trainingLaunch").showModal();
    this.updateLaunch();
  },
  updateLaunch() {
    if (!$("#trainingLaunch").open) return;
    const { training, fresh } = this.launch;
    const t = this.data?.training;
    let notice = "";
    if (!$("#problem").hidden) notice = "Disconnected. Waiting for an update.";
    else if (
      !t ||
      t.run_id !== training.run_id ||
      t.generation !== training.generation ||
      hasCheckpoint(t) !== hasCheckpoint(training) ||
      (!fresh && holdoutDue(t))
    )
      notice = "The checkpoint changed. Close this dialog and review the current run.";
    else if (this.data.busy || t.status === "running") notice = "Another job is running.";
    if ($("#trainingNotice").textContent !== notice) $("#trainingNotice").textContent = notice;
    show("#trainingNotice", !!notice);
    $("#confirmTraining").disabled = this.locked || !!notice;
  },
  renderTraining(t) {
    show("#nativeTraining", !!t);
    this.updateLaunch();
    if (!t) return;
    const running = t.status === "running";
    const stopping = running && t.cancelling;
    const checkpoint = hasCheckpoint(t);
    const validationDue = holdoutDue(t);
    const limit = t.generation >= t.limit && !validationDue;
    const blocked = this.locked || this.data.busy;
    show("#newTraining", checkpoint && !running);
    $("#newTraining").disabled = blocked || running;
    const button = $("#startTraining");
    button.disabled = running ? this.locked || stopping : blocked || limit;
    button.classList.toggle("stop", running);
    if (!running && !validationDue && !limit) button.setAttribute("aria-haspopup", "dialog");
    else button.removeAttribute("aria-haspopup");
    if (running) button.innerHTML = icon("square") + (stopping ? "Stopping" : "Stop");
    else if (limit) button.textContent = "Limit reached";
    else if (validationDue) button.innerHTML = icon("play") + "Run holdout";
    else button.innerHTML = icon("play") + (checkpoint ? "Continue" : "Start training");
    const status = stopping ? "stopping" : t.status;
    if ($("#trainingStatus").dataset.status !== status) {
      $("#trainingStatus").dataset.status = status;
      $("#trainingStatus").innerHTML = statusBadge(status);
    }

    const phase = { baseline: "Baseline holdout", training: "Training", validation: "Latest holdout" };
    const generation = "Generation " + (t.phase === "training" ? t.generation + 1 : t.generation);
    $("#trainingStage").textContent = running
      ? generation + " / " + t.target + " · " + (phase[t.phase] ?? "Preparing simulator")
      : generation + (validationDue ? " · Holdout pending" : limit ? " · Limit reached" : " / " + t.limit);
    $("#trainingCount").textContent = running
      ? t.done + " / " + t.total + " trials"
      : this.data.busy ? "Another job is running" : "Outcome-based evolution";
    show("#trainingProgress", running);
    $("#trainingProgress").max = t.total;
    $("#trainingProgress").value = t.done;
    this.renderPopulation(t);

    const bar = (value, max) =>
      `<td><div class="training-score" style="--score:${pct(value / max)}">${value}</div></td>`;
    const history = t.history
      .slice()
      .reverse()
      .map((row) =>
        `<tr><th scope="row">${row.generation}</th>${bar(row.points, 800)}${bar(row.wins, 200)}<td>${row.best}</td></tr>`,
      )
      .join("") || '<tr><td colspan="4">No completed generations</td></tr>';
    if (history !== this.lastHistory) {
      $("#trainingHistory").innerHTML = history;
      this.lastHistory = history;
    }

    $("#holdoutLatest").textContent = t.after ? "Latest · Gen " + t.validated_generation : "Latest";
    const metrics = [["points", "Points / 800"], ["wins", "Both won / 200"], ["best", "Best / 32"]];
    $("#trainingHoldout tbody").innerHTML = metrics.map(([key, name]) => {
      const change = t.before && t.after ? t.after[key] - t.before[key] : null;
      const tone = change > 0 ? "gain" : change < 0 ? "loss" : "";
      return `<tr><th scope="row">${name}</th><td>${t.before?.[key] ?? "–"}</td>
        <td>${t.after?.[key] ?? "–"}</td><td class="${tone}">${change > 0 ? "+" : ""}${change ?? "–"}</td></tr>`;
    }).join("");
  },
  renderPopulation(t) {
    const d = t.detail;
    const pick = $("#generationPick");
    const choices = [
      ["", t.status === "running" ? "Follow live" : "Latest generation"],
      ...[...(t.available || [])].reverse().map((n) => [String(n), "Generation " + n]),
      ...(t.holdouts || []).map((k) => [k, k === "baseline" ? "Baseline holdout" : "Holdout · Gen " + t.validated_generation]),
    ];
    const options = choices.map(([key, name]) => `<option value="${key}">${name}</option>`).join("");
    if (options !== this.lastOptions) {
      pick.innerHTML = options;
      this.lastOptions = options;
    }
    pick.value = this.generation;
    show("#populationPanel", !!(d || t.generation || t.holdouts?.length));
    show("#populationResults", !!d);
    show("#populationNotice", !d);
    $("#populationNotice").textContent = "Only totals were recorded for this generation.";
    const label = d?.phase === "baseline" ? "Baseline holdout"
      : d?.phase === "validation" ? "Holdout · Gen " + d.generation
      : d ? "Generation " + d.generation : "Training population";
    $("#populationTitle").textContent = label + (d?.replayed ? " · Replay" : d && !d.complete ? " · Live" : "");
    if (!d) return;
    const batch = [t.run_id, d.phase, d.generation].join(":");
    if (this.lastBatch !== batch) this.trial = null;
    this.lastBatch = batch;
    const done = d.cases.length;
    const reached = d.cases.filter((r) => r.first_won).length;
    const wins = d.cases.filter((r) => r.second_won).length;
    const points = d.cases.reduce((sum, r) => sum + r.enemy_points, 0);
    const stats = [
      ["layers", "Trials", done, t.total, this.data.config.networks.length + " networks"],
      ["target", "Enemy points", points, done * 4, "1 per defeat"],
      ["network", "Reached fight 2", reached, done, (done - reached) + " lost fight 1"],
      ["circle-check", "Both fights won", wins, done, (reached - wins) + " lost fight 2"],
    ];
    $("#populationStats").innerHTML = stats.map(([symbol, name, value, max, note]) =>
      `<div><div class="stat-label">${icon(symbol)}${name}</div>
       <div class="value">${max ? value + " <small>/ " + max + "</small>" : "–"}</div>
       <div class="note">${note}</div></div>`).join("");
    this.matrix({ ...this.data.config, draws: d.draws }, d.cases, true);
  },
  render() {
    const { config: c, run, active, ids, busy, cancelling } = this.data;
    this.renderTraining(this.data.training);
    const cases = run?.cases || [];
    const done = cases.length;
    const running = run?.status === "running";
    const trials = c.seeds.length * c.draws.length;
    const total = (rows, key) => rows.reduce((sum, row) => sum + Number(row[key]), 0);
    const wins = total(cases, "second_won");
    const stats = [
      ["network", "Networks", c.networks.length, "Frozen weights"],
      ["layers", "Trials", done + " <small>/ " + c.target + "</small>", trials + " per network"],
      ["target", "Enemy points", done ? total(cases, "enemy_points") : "–", "1 per defeat"],
      [
        "circle-check",
        "Both fights won",
        done ? pct(wins / done) : "–",
        done ? wins + " of " + done + " trials" : "Awaiting results",
      ],
    ];
    $("#benchStats").innerHTML = stats
      .map(
        ([symbol, name, value, note]) =>
          `<div><div class="stat-label">${icon(symbol)}${name}</div>
        <div class="value">${value}</div><div class="note">${note}</div></div>`,
      )
      .join("");
    $("#context").innerHTML = icon("cpu") + "Ironclad &middot; A0 &middot; Two fights";
    $("#benchStatus").innerHTML = statusBadge(running && cancelling ? "stopping" : (run?.status ?? "ready"));
    show("#benchMenu", ids.length > 0);
    const menu = $("#benchPick");
    if (menu.options.length !== ids.length) {
      menu.innerHTML = ids.map((id) => `<option value="${id}">Batch #${id}</option>`).join("");
    }
    if (run) menu.value = run.id;
    show("#download", !!run);
    const button = $("#startBench");
    button.disabled = this.locked || (running ? cancelling : busy);
    button.classList.toggle("stop", running);
    button.innerHTML = running
      ? icon("square") + (cancelling ? "Stopping" : "Stop")
      : icon("play") + "Start benchmark";
    $("#completion").max = c.target;
    $("#completion").value = done;
    let stage = "Ready to benchmark";
    if (running)
      stage = cancelling ? "Stopping workers" : done ? "Evaluating networks" : "Preparing simulator";
    else if (run)
      stage =
        run.status === "completed"
          ? "Benchmark complete"
          : run.status === "failed"
            ? "Benchmark failed · Partial results"
            : title(run.status) + " · Partial results";
    if (busy && !running) stage = active ? "Batch #" + active + " running" : "Another job is running";
    $("#benchStage").textContent = stage;
    const eta =
      running && !cancelling && done >= c.workers && done < c.target
        ? " · ~" + duration((run.elapsed * (c.target - done)) / done) + " left"
        : "";
    $("#benchTime").textContent =
      c.workers +
      " workers" +
      (run
        ? " · " + duration(run.elapsed) + eta
        : " · " + c.seeds.length + " seeds · " + c.draws.length + " draws");
    this.matrix(c, cases, false);
  },
  matrix(c, cases, training) {
    const layout = training ? "#trainingLayout " : "#frozenLayout ";
    const find = (name) => $(layout + "." + name);
    const order = find("matrix-sort").value;
    const network = training ? this.trainingNetwork : this.network;
    const columns = c.seeds.flatMap((seed) => c.draws.map((draw) => ({ seed, draw })));
    const trials = columns.length;
    const rows = c.networks.map((id) => {
      const results = cases.filter((row) => row.network === id);
      return {
        id,
        results,
        wins: results.filter((row) => row.second_won).length,
        reached: results.filter((row) => row.first_won).length,
        points: results.reduce((sum, row) => sum + row.enemy_points, 0),
        cells: columns.map(({ seed, draw }) =>
          results.find((row) => row.seed === seed && row.draw_seed === draw),
        ),
      };
    });
    const selected = rows.find((row) => row.id === network) || rows[0];
    if (order !== "id") rows.sort((a, b) => b[order] - a[order]);
    const slots = `style="--draws:${c.draws.length}"`;
    find("matrix-header").innerHTML =
      `<div class="bench-row" ${slots}><b>Network</b>` +
      c.seeds.map((seed) => `<span class="seed-name">${seed}</span>`).join("") +
      "<b>Pts</b></div>" +
      `<div class="bench-row" ${slots}><span>Draw</span>` +
      columns.map((col) => `<span>${col.draw}</span>`).join("") +
      "</div>";
    const resultClass = (r) => trialProgress(r) == null ? "waiting" : "scored";
    const grid = find("networks");
    const oldFocus = grid.contains(document.activeElement) && document.activeElement.dataset.network;
    const markup = rows
      .map(
        (row) =>
          `<button class="bench-row" ${slots} data-network="${row.id}"
      aria-pressed="${selected === row}" aria-label="Network ${row.id}, ${row.results.length} of ${trials} trials, ${row.points} points">
      <b>#${String(row.id).padStart(2, "0")}</b>` +
          row.cells
            .map(
              (r, i) =>
                `<span class="${resultClass(r)}" ${trialStyle(r)} data-cell="${i}" title="${columns[i].seed}, draw ${columns[i].draw}: ${
                  r ? r.enemy_points + " points, " + outcome(r) : "Pending"
                }">${r?.enemy_points ?? "·"}</span>`,
            )
            .join("") +
          `<b>${row.results.length ? row.points : "–"}</b></button>`,
      )
      .join("");
    if (grid.lastMarkup !== markup) {
      grid.innerHTML = markup;
      grid.lastMarkup = markup;
      if (oldFocus) grid.querySelector(`[data-network="${oldFocus}"]`)?.focus({ preventScroll: true });
    }
    find("network-name").textContent = "Network #" + String(selected.id).padStart(2, "0");
    find("network-count").textContent = selected.results.length + " / " + trials + " trials";
    find("network-stats").innerHTML = selected.results.length
      ? `<span>${selected.points} pts</span><span>${selected.reached} reached fight 2</span><span>${selected.wins} wins</span>`
      : "<span>Awaiting trials</span>";
    const active = this.trial ?? selected.cells.findIndex(Boolean);
    const lines = c.seeds
      .map(
        (seed, i) =>
          `<h3>${seed}</h3><div class="trial-line"><span>Draw</span><span>Reward</span><span>HP 1 / 2</span><span>Pts</span></div>` +
          c.draws
            .map((draw, j) => {
              const index = i * c.draws.length + j;
              const r = selected.cells[index];
              const card = !r
                ? "Pending"
                : !r.first_won
                  ? "Not reached"
                  : r.card_taken ? itemName(r.card_taken) + (r.card_upgrades ? "+" : "") : "Skipped";
              const tag = training && r ? "button" : "div";
              const attrs = tag === "button" ? `data-cell="${index}" aria-pressed="${index === active}" title="${outcome(r)}"` : "";
              return `<${tag} ${attrs} class="trial-line ${resultClass(r)}" ${trialStyle(r)}><span>${draw}</span><span>${card}</span>
          <span>${r ? r.hp[0] + " / " + (r.hp[1] ?? "–") : "–"}</span><b>${r?.enemy_points ?? "–"}</b></${tag}>`;
            })
            .join(""),
      )
      .join("");
    const list = find("trials");
    if (list.lastLines !== lines) {
      const focus = list.contains(document.activeElement) && document.activeElement.dataset.cell;
      list.innerHTML = lines;
      list.lastLines = lines;
      if (focus) list.querySelector(`[data-cell="${focus}"]`)?.focus({ preventScroll: true });
    }
    if (training) {
      const info = inventory(this.data.training, selected.cells[active]);
      if (info !== this.lastInventory) $("#inventory").innerHTML = info;
      this.lastInventory = info;
      return;
    }
    const complete = this.data.run?.status === "completed";
    const scores = rows.map((row) => row.points);
    const summary = complete
      ? [
          ["Mean points", average(scores).toFixed(2)],
          ["Min / max", Math.min(...scores) + " / " + Math.max(...scores)],
          ["Distinct totals", new Set(scores).size],
          ["Tied networks", scores.filter((s) => scores.indexOf(s) !== scores.lastIndexOf(s)).length],
        ]
      : [
          ["Policy version", c.policy_version],
          ["Selection", "Off"],
        ];
    $("#benchDetails").innerHTML = summary
      .map(([name, value]) => `<div class="row">${name}<b>${value}</b></div>`)
      .join("");
  },
};

document.addEventListener("DOMContentLoaded", () => {
  const ramp = progressStops.map(([stop, color]) => color + " " + stop + "%").join(", ");
  document.querySelectorAll(".bench-key").forEach((key) => {
    key.innerHTML = `<div class="progress-scale"><span>Lost fight 1</span><span>Act 1 boss defeated</span></div>
      <div class="progress-ramp" style="background:linear-gradient(to right, ${ramp})"></div>
      <div class="progress-key"><span style="--swatch:${progressColor(20)}">Lost fight 2</span>
      <span style="--swatch:${progressColor(40)}">Won both fights</span><span>Pending</span></div>`;
  });
  // app.js reports failed polls without rendering the simulator.
  new MutationObserver(() => {
    if (!$("#problem").hidden) {
      $("#newTraining").disabled = true;
      simulator.updateLaunch();
    }
  }).observe($("#problem"), { attributes: true, attributeFilter: ["hidden"] });

  async function requestTraining({ generation, run_id }, options = {}, stop = false) {
    simulator.beginRequest();
    show("#trainingError", false);
    try {
      const response = await fetch(stop ? "/api/training/cancel" : "/api/training", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ generation, run_id, ...options }),
      });
      if (response.status !== 201)
        throw new Error(
          response.status === 409
            ? "The checkpoint changed or another job is running. Check the current status before retrying."
            : "Training request failed.",
        );
    } catch (error) {
      $("#trainingError").textContent = error.message;
      show("#trainingError", true);
    } finally {
      simulator.finishRequest();
    }
  }
  $("#startTraining").onclick = () => {
    const t = simulator.data.training;
    if (t.status === "running") return requestTraining(t, {}, true);
    if (holdoutDue(t)) return requestTraining(t);
    simulator.openLaunch(!hasCheckpoint(t));
  };
  $("#newTraining").onclick = () => simulator.openLaunch(true);
  $("#trainingLaunch form").onsubmit = (event) => {
    event.preventDefault();
    simulator.updateLaunch();
    if (!$("#trainingLaunch").open || $("#confirmTraining").disabled) return;
    const { training, fresh } = simulator.launch;
    const generations = $("#trainingGenerations").valueAsNumber;
    $("#trainingLaunch").close();
    return requestTraining(training, { fresh, generations });
  };
  $("#generationPick").onchange = (e) => {
    simulator.generation = e.target.value;
    simulator.trial = null;
    refresh();
  };
  $("#trainingLayout .matrix-sort").onchange = () => simulator.render();
  $("#trainingLayout .networks").onclick = (event) => {
    const row = event.target.closest("[data-network]");
    if (!row) return;
    simulator.trainingNetwork = Number(row.dataset.network);
    simulator.trial = event.target.dataset.cell == null ? null : Number(event.target.dataset.cell);
    simulator.render();
    if (matchMedia("(max-width: 900px)").matches)
      $("#trainingLayout .inspector").scrollIntoView({ block: "start" });
  };
  $("#trainingLayout .trials").onclick = (event) => {
    const row = event.target.closest("button[data-cell]");
    if (!row) return;
    simulator.trial = Number(row.dataset.cell);
    simulator.render();
  };
  $("#benchSort").onchange = () => simulator.render();
  $("#networks").onclick = (e) => {
    const row = e.target.closest("[data-network]");
    if (!row) return;
    simulator.network = Number(row.dataset.network);
    simulator.render();
    if (matchMedia("(max-width: 900px)").matches) $("#inspector").scrollIntoView({ block: "start" });
  };
  $("#benchPick").onchange = (e) => {
    simulator.selected = Number(e.target.value);
    $("#startBench").disabled = true;
    show("#benchError", false);
    refresh();
  };
  $("#download").onclick = () => {
    const run = simulator.data.run;
    const file = new Blob([JSON.stringify(run, null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(file);
    link.download = "benchmark-" + run.id + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  $("#startBench").onclick = async () => {
    const run = simulator.data.run;
    const stop = run?.status === "running";
    if (stop && !confirm("Stop this benchmark? Completed trials will be kept.")) return;
    simulator.beginRequest();
    show("#benchError", false);
    try {
      const response = await fetch("/api/benchmarks" + (stop ? "/" + run.id + "/cancel" : ""), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      if (!response.ok)
        throw new Error(
          response.status === 409
            ? "Run status changed. Check the active batch."
            : response.status === 507
              ? "History full or storage unavailable."
              : "Benchmark request failed.",
        );
      simulator.selected = (await response.json()).id;
      if (!stop) simulator.network = 0;
    } catch (error) {
      $("#benchError").textContent = error.message;
      show("#benchError", true);
    } finally {
      simulator.finishRequest();
    }
  };
});
