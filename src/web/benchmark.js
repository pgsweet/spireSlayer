"use strict";

// This script loads before app.js, which owns routing, connection state and polling.
const simulator = {
  data: null,
  selected: null,
  network: 0,
  sending: false,
  url() {
    return "/api/benchmarks" + (this.selected ? "/" + this.selected : "");
  },
  renderTraining(t) {
    show("#nativeTraining", !!t);
    if (!t) return;
    const running = t.status === "running";
    const stopping = running && t.cancelling;
    const validationDue = t.validated_generation < t.generation;
    const limit = t.generation >= t.limit && !validationDue;
    const button = $("#startTraining");
    button.disabled = this.sending || !$("#problem").hidden || (running ? stopping : this.data.busy || limit);
    button.classList.toggle("stop", running);
    if (running) button.innerHTML = icon("square") + (stopping ? "Stopping" : "Stop");
    else if (limit) button.textContent = "Limit reached";
    else if (validationDue) button.innerHTML = icon("play") + "Run holdout";
    else button.innerHTML = t.generation
      ? icon("plus") + "Continue +" + Math.min(5, t.limit - t.generation)
      : icon("play") + "Start training";
    const status = stopping ? "stopping" : t.status;
    if ($("#trainingStatus").dataset.status !== status) {
      $("#trainingStatus").dataset.status = status;
      $("#trainingStatus").innerHTML = statusBadge(status);
    }

    const phase = { baseline: "Baseline holdout", training: "Training", validation: "Latest holdout" };
    const generation = "Generation " + t.generation;
    $("#trainingStage").textContent = running
      ? generation + " / " + t.target + " · " + (phase[t.phase] ?? "Preparing simulator")
      : generation + (limit ? " · Limit reached" : " · 5 generations per batch");
    $("#trainingCount").textContent = running
      ? t.done + " / " + t.total + " trials"
      : this.data.busy ? "Another job is running" : "Outcome-based evolution";
    show("#trainingProgress", running);
    $("#trainingProgress").max = t.total;
    $("#trainingProgress").value = t.done;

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
    button.disabled = this.sending || (running ? cancelling : busy);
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
    this.matrix(c, cases, trials);
  },
  matrix(c, cases, trials) {
    const order = $("#benchSort").value;
    const columns = c.seeds.flatMap((seed) => c.draws.map((draw) => ({ seed, draw })));
    const rows = c.networks.map((id) => {
      const results = cases.filter((row) => row.network === id);
      return {
        id,
        results,
        wins: results.filter((row) => row.second_won).length,
        points: results.reduce((sum, row) => sum + row.enemy_points, 0),
        cells: columns.map(({ seed, draw }) =>
          results.find((row) => row.seed === seed && row.draw_seed === draw),
        ),
      };
    });
    const selected = rows.find((row) => row.id === this.network) || rows[0];
    if (order !== "id") rows.sort((a, b) => b[order] - a[order]);
    const slots = `style="--draws:${c.draws.length}"`;
    $("#matrixHeader").innerHTML =
      `<div class="bench-row" ${slots}><b>Network</b>` +
      c.seeds.map((seed) => `<span class="seed-name">${seed}</span>`).join("") +
      "<b>Pts</b></div>" +
      `<div class="bench-row" ${slots}><span>Draw</span>` +
      columns.map((col) => `<span>${col.draw}</span>`).join("") +
      "</div>";
    const resultClass = (r) => (!r ? "waiting" : r.second_won ? "cleared" : r.first_won ? "lost2" : "lost1");
    const oldFocus = document.activeElement?.dataset.network;
    const markup = rows
      .map(
        (row) =>
          `<button class="bench-row" ${slots} data-network="${row.id}"
      aria-pressed="${selected === row}" aria-label="Network ${row.id}, ${row.results.length} of ${trials} trials, ${row.points} points">
      <b>#${String(row.id).padStart(2, "0")}</b>` +
          row.cells
            .map(
              (r, i) =>
                `<span class="${resultClass(r)}" title="${columns[i].seed}, draw ${columns[i].draw}: ${
                  r
                    ? r.enemy_points +
                      " points, " +
                      (r.second_won ? "both won" : r.first_won ? "lost fight 2" : "lost fight 1")
                    : "pending"
                }">${r?.enemy_points ?? "·"}</span>`,
            )
            .join("") +
          `<b>${row.results.length ? row.points : "–"}</b></button>`,
      )
      .join("");
    if (this.lastMarkup !== markup) {
      $("#networks").innerHTML = markup;
      this.lastMarkup = markup;
      if (oldFocus) $(`[data-network="${oldFocus}"]`)?.focus({ preventScroll: true });
    }
    $("#networkName").textContent = "Network #" + String(selected.id).padStart(2, "0");
    $("#networkCount").textContent = selected.results.length + " / " + trials + " trials";
    $("#networkStats").innerHTML = selected.results.length
      ? `<span>${selected.points} points</span><span>${selected.wins} wins</span>`
      : "<span>Awaiting trials</span>";
    $("#trials").innerHTML = c.seeds
      .map(
        (seed, i) =>
          `<h3>${seed}</h3><div class="trial-line"><span>Draw</span><span>Reward</span><span>HP 1 / 2</span><span>Pts</span></div>` +
          c.draws
            .map((draw, j) => {
              const r = selected.cells[i * c.draws.length + j];
              const card = !r
                ? "Pending"
                : !r.first_won
                  ? "Not reached"
                  : r.card_taken?.toLowerCase().split("_").map(title).join(" ") || "Skipped";
              return `<div class="trial-line ${resultClass(r)}"><span>${draw}</span><span>${card}</span>
          <span>${r ? r.hp[0] + " / " + (r.hp[1] ?? "–") : "–"}</span><b>${r?.enemy_points ?? "–"}</b></div>`;
            })
            .join(""),
      )
      .join("");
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
  $("#startTraining").onclick = async () => {
    const { generation, status } = simulator.data.training;
    const stop = status === "running";
    simulator.sending = true;
    $("#startTraining").disabled = true;
    $("#startBench").disabled = true;
    show("#trainingError", false);
    try {
      const response = await fetch(stop ? "/api/training/cancel" : "/api/training", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ generation }),
      });
      if (response.status !== 201)
        throw new Error(
          response.status === 409
            ? "Generation changed or another job is running. Check the current status before retrying."
            : "Training request failed.",
        );
    } catch (error) {
      $("#trainingError").textContent = error.message;
      show("#trainingError", true);
    } finally {
      simulator.sending = false;
      refresh();
    }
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
    simulator.sending = true;
    $("#startBench").disabled = true;
    $("#startTraining").disabled = true;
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
      simulator.sending = false;
      refresh();
    }
  };
});
