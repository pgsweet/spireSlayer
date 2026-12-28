"use strict";

const $ = (selector) => document.querySelector(selector);
const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="/icons.svg#${name}"/></svg>`;
document.querySelectorAll("[data-icon]").forEach((el) => (el.outerHTML = icon(el.dataset.icon)));
const show = (selector, visible) => ($(selector).hidden = !visible);
const fmt = (n) => Number(n).toLocaleString("en-US");
const pct = (rate) => (100 * rate).toFixed(1) + "%";
const label = (id) => "Run #" + String(id).padStart(3, "0");
const title = (word) => word[0].toUpperCase() + word.slice(1);
const average = (values) => values.reduce((a, b) => a + b, 0) / values.length;
const duration = (s) => (s < 60 ? s.toFixed(1) + "s" : Math.floor(s / 60) + "m " + Math.floor(s % 60) + "s");
const stamp = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "numeric",
  minute: "2-digit",
});
const statusBadge = (value) => `<span class="status ${value}">${title(value)}</span>`;
const pages = {
  overview: "Training overview",
  runs: "Training runs",
  model: "Model details",
  simulator: "Simulator",
  live: "Live Play",
};
let page,
  runs = [],
  config,
  current,
  selected,
  pinnedGen,
  revision = 0,
  timer;

function theme(light) {
  document.documentElement.classList.toggle("light", light);
  const button = $("#theme");
  button.innerHTML = icon(light ? "moon" : "sun");
  button.title = light ? "Switch to dark mode" : "Switch to light mode";
  button.setAttribute("aria-label", button.title);
  localStorage.theme = light ? "light" : "dark";
}
theme(localStorage.theme === "light");
$("#theme").onclick = () => theme(localStorage.theme !== "light");

function route() {
  const key = location.hash.slice(1);
  page = Object.hasOwn(pages, key) ? key : simulator.data ? "simulator" : "overview";
  if (config && page === "simulator" && !simulator.data) page = "overview";
  if (config && page === "live" && !simulator.data?.act?.live_play) page = "overview";
  $("h1").textContent = pages[page];
  document.querySelectorAll("nav a").forEach((link) => {
    if (link.dataset.page === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  render();
  window.scrollTo(0, 0);
}
window.onhashchange = route;

function selectRun(id) {
  selected = id;
  pinnedGen = null;
  location.hash = "overview";
  window.scrollTo(0, 0);
  refresh();
}
$("#pick").onchange = (e) => {
  selected = Number(e.target.value);
  pinnedGen = null;
  refresh();
};
$("#filter select").onchange = table;

function table() {
  const short = page === "overview";
  $("#history h2").textContent = short ? "Recent runs" : "Run history";
  show("#all", short);
  show("#filter", !short);
  const filter = $("#filter select").value.toLowerCase();
  const rows = short ? runs.slice(0, 5) : runs.filter((r) => !filter || r.status === filter);
  $("#history tbody").innerHTML =
    rows
      .map(
        (r) => `<tr data-run="${r.id}">
    <td><button>${label(r.id)}</button></td><td>${statusBadge(r.status)}</td>
    <td>${r.seed}</td><td>${r.completed} / ${r.target}</td>
    <td>${r.rate == null ? "N/A" : pct(r.rate)}</td>
    <td>${fmt(r.completed * config.trials * config.population)}</td>
    <td>${duration(Number(r.elapsed))}</td><td>${stamp.format(r.started * 1000)}</td>
    <td>${icon("chevron-right")}</td></tr>`,
      )
      .join("") || '<tr><td colspan="9">No matching runs</td></tr>';
}
$("#history tbody").onclick = (event) => {
  const row = event.target.closest("[data-run]");
  if (row) selectRun(Number(row.dataset.run));
};

function render() {
  if (!config) return;
  const live = page === "live";
  const native = page === "simulator" || live;
  show("#new", !native);
  show(".heading .actions", !native);
  show("#simMode", !live && native && simulator.data?.act);
  show("#liveSource", live && simulator.data?.ppo);
  show("#benchmarkPanel", native && !live);
  show("#startBench", native && !live);
  show("#livePanel", live);
  show("#benchMenu", false);
  show("#download", false);
  show("#runMenu", !native && current && page !== "runs");
  show("#history", !native && runs.length && page !== "model");
  show("#model", page === "model");
  show("#overview", current?.completed && page === "overview");
  show(
    "#empty",
    !native && page !== "model" && (!runs.length || (page === "overview" && !current?.completed)),
  );
  if (live) return livePlay.render(simulator.data?.act);
  if (native) return simulator.render();
  $("#empty").textContent = !runs.length
    ? "No synthetic runs yet"
    : current?.status === "running"
      ? "Evaluating the initial population..."
      : "No generations recorded";
  $("#context").innerHTML =
    icon("flask-conical") +
    "Synthetic pair task <span>&middot;</span> Genetic algorithm" +
    (page !== "runs" && current ? statusBadge(current.status) : "");
  if (page !== "model") table();
  if (page === "model") model();
  if (!current?.completed || page !== "overview") return;
  show("#tip", false);
  const metrics = series();
  stats(metrics);
  chart(metrics);
  population();
}

function model() {
  const c = current?.config || config;
  const block = (name, values) =>
    `<article class="frame"><h2>${name}</h2>` +
    Object.entries(values)
      .map(([key, value]) => `<div class="row">${key}<b>${value}</b></div>`)
      .join("") +
    "</article>";
  $("#model").innerHTML =
    block("Neural network", {
      Inputs: fmt(c.inputs),
      "Hidden units": fmt(c.hidden),
      Outputs: fmt(c.outputs),
      "Parameters per network": fmt(c.parameters),
      Population: fmt(c.population),
    }) +
    block("Genetic algorithm", {
      "Parent pool": fmt(c.parents),
      Elites: fmt(c.elites),
      "Mutation rate": pct(c.mutation_rate),
      "Mutation strength": fmt(c.mutation_strength),
      "Trials per network": fmt(c.trials),
    });
  if (!current) return;
  const held = (key) =>
    current.after
      ? pct(current.before[key]) + " &rarr; " + pct(current.after[key])
      : current.status === "running"
        ? "Pending"
        : "Unavailable";
  $("#model").innerHTML += block("Fixed evaluation &middot; Before &rarr; after", {
    "Both choices match": held("joint"),
    "Opening match": held("opening"),
    "Experiment seed": current.seed,
    Generations: current.completed,
  });
}

function series() {
  return current.history.map((row) => ({
    mean: average(row.hits) / row.trials,
    best: Math.max(...row.hits) / row.trials,
    trials: row.generation * row.trials * row.hits.length,
    opening: row.opening,
  }));
}

function spark(values, index) {
  if (index === 0) {
    return `<div class="mini progress" aria-hidden="true"><div style="width:${pct(current.completed / current.target)}"></div></div>`;
  }
  const min = Math.min(...values),
    span = Math.max(...values) - min || 1;
  const points = values.map((v, i) => [
    (i * 100) / Math.max(values.length - 1, 1),
    38 - (34 * (v - min)) / span,
  ]);
  const d = "M" + points.join(" L");
  return `<svg class="mini" aria-hidden="true" viewBox="0 0 100 45" preserveAspectRatio="none">
    <defs><linearGradient id="mini${index}" x2="0" y2="1">
    <stop stop-color="currentColor" stop-opacity=".24"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/>
    </linearGradient></defs>
    <path fill="url(#mini${index})" d="${d} V45 H0 Z"/>
    <path d="${d}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>`;
}

// Keep summary values raw even when the chart uses a rolling mean.
function stats(metrics) {
  const last = metrics.at(-1);
  const diff = (key) => {
    const change = (last[key] - metrics[0][key]) * 100;
    return `<strong class="${change < 0 ? "neg" : ""}">${change >= 0 ? "+" : ""}${change.toFixed(1)} pp</strong> vs gen 1`;
  };
  const items = [
    [
      "layers",
      "Generation",
      current.completed + " <small>/ " + current.target + "</small>",
      fmt(current.config.population) + " networks",
      "trials",
    ],
    ["target", "Success rate", pct(last.mean), diff("mean"), "mean"],
    ["trending-up", "Best network", pct(last.best), diff("best"), "best"],
    [
      "activity",
      "Training trials",
      fmt(last.trials),
      fmt(last.trials / current.completed) + " per generation",
      "trials",
    ],
  ];
  $("#stats").innerHTML = items
    .map(
      ([symbol, name, value, note, key], i) =>
        `<article><div class="stat-label">${icon(symbol)}${name}</div><div class="value">${value}</div>
      <div class="note">${note}</div>${spark(
        metrics.map((m) => m[key]),
        i,
      )}</article>`,
    )
    .join("");
}

function tooltip(event, html) {
  const tip = $("#tip");
  tip.innerHTML = html;
  tip.hidden = false;
  tip.style.left = Math.min(innerWidth - tip.offsetWidth - 8, event.clientX + 14) + "px";
  tip.style.top = Math.max(8, Math.min(innerHeight - tip.offsetHeight - 8, event.clientY - 48)) + "px";
}

function chart(data = series()) {
  const plot = $("#plot"),
    w = plot.clientWidth,
    h = plot.clientHeight;
  if (!w || !h) return;
  const total = data.length,
    last = total - 1,
    windowSize = Number($("#smooth").value);
  const x = (i) => 45 + ((w - 62) * i) / Math.max(1, last);
  const y = (v) => 10 + (1 - v) * (h - 38);
  const keys = ["mean", "best"].filter((key) => $("#" + key).ariaPressed === "true");
  const color = (key) => (key === "best" ? "var(--violet)" : "var(--accent)");
  function rolling(i, key) {
    return average(data.slice(Math.max(0, i + 1 - windowSize), i + 1).map((d) => d[key]));
  }
  let html = "";
  for (let v = 0; v <= 100; v += 20) {
    const top = y(v / 100);
    html += `<text x="35" y="${top + 4}" text-anchor="end">${v}%</text>
      <path d="M45,${top} H${w - 17}" stroke="var(--grid)" stroke-dasharray="4 4"/>`;
  }
  const step = [1, 2, 5, 10, 20, 25, 50, 100].find(
    (n) => n >= total / Math.max(2, Math.floor((w - 62) / 54)),
  );
  for (let n = 1; n <= total; n++) {
    if (n !== 1 && n !== total && (n % step || n <= step / 2 + 1 || total - n < step / 2)) continue;
    html += `<text x="${x(n - 1)}" y="${h - 5}" text-anchor="middle">${n}</text>`;
  }
  for (const key of keys) {
    const line = data.map((_, i) => [x(i), y(rolling(i, key))]);
    const d = "M" + line.join(" L");
    const c = color(key);
    html += `<defs><linearGradient id="fill${key}" x2="0" y2="1">
      <stop stop-color="${c}" stop-opacity=".16"/><stop offset="1" stop-color="${c}" stop-opacity="0"/>
      </linearGradient></defs>
      <path d="${d} V${y(0)} H45 Z" fill="url(#fill${key})"/>
      <path d="${d}" stroke="${c}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
      <circle cx="${x(last)}" cy="${line[last][1]}" r="4" fill="${c}" stroke="var(--panel)" stroke-width="1.5"/>`;
  }
  plot.innerHTML = `<svg width="${w}" height="${h}">${html}<g id="cursor"></g></svg>`;
  const index = (event) =>
    Math.min(
      last,
      Math.max(0, Math.round(((event.clientX - plot.getBoundingClientRect().left - 45) * last) / (w - 62))),
    );
  plot.onpointermove = (event) => {
    const i = index(event);
    $("#cursor").innerHTML =
      `<path d="M${x(i)} 10 V${y(0)}" stroke="var(--sub)" stroke-dasharray="3 4"/>` +
      keys.map((k) => `<circle cx="${x(i)}" cy="${y(rolling(i, k))}" r="4" fill="${color(k)}"/>`).join("");
    tooltip(
      event,
      "<b>Generation " +
        (i + 1) +
        "</b>" +
        keys.map((k) => `<br><i class="${k}"></i>${$("#" + k).textContent}: ${pct(rolling(i, k))}`).join(""),
    );
  };
  plot.onpointerleave = () => {
    show("#tip", false);
    $("#cursor").replaceChildren();
  };
  plot.onclick = (event) => {
    pinnedGen = index(event) + 1;
    population();
  };
}
new ResizeObserver(() => {
  if (current?.completed && page === "overview") chart();
}).observe($("#plot"));
$("#smooth").onchange = () => chart();
$(".legend").onclick = (event) => {
  const b = event.target.closest("button");
  if (!b) return;
  b.ariaPressed = String(b.ariaPressed !== "true");
  if (!$(".legend [aria-pressed=true]")) $("#" + (b.id === "best" ? "mean" : "best")).ariaPressed = "true";
  chart();
};

function population() {
  const row = current.history[(pinnedGen ?? current.completed) - 1];
  const menu = $("#generation");
  menu.innerHTML =
    (current.status === "running" ? '<option value="">Latest</option>' : "") +
    current.history
      .map((r) => `<option value="${r.generation}">Gen ${r.generation}</option>`)
      .reverse()
      .join("");
  menu.value = current.status === "running" && !pinnedGen ? "" : row.generation;
  const rates = row.hits.map((n) => n / row.trials);
  const lo = Math.min(...rates),
    hi = Math.max(...rates);
  const shade = (v) =>
    `color-mix(in srgb, var(--action) ${lo === hi ? 65 : 14 + (86 * (v - lo)) / (hi - lo)}%, #202c2c)`;
  $("#grid").innerHTML = rates
    .map(
      (v, i) => `<button aria-label="Network ${i + 1}: ${pct(v)}" style="background:${shade(v)}"></button>`,
    )
    .join("");
  $("#scale").innerHTML =
    `<span>${Math.round(lo * 100)}%</span>` +
    Array.from({ length: 9 }, (_, i) => `<i style="background:${shade(lo + (i * (hi - lo)) / 8)}"></i>`).join(
      "",
    ) +
    `<span>${Math.round(hi * 100)}%</span>`;
  Array.from($("#grid").children).forEach((button, i) => {
    const description = "Network #" + (i + 1);
    button.onpointermove = (event) =>
      tooltip(
        event,
        `<b>${description}</b><br>${row.hits[i]} / ${row.trials} matches &middot; ${pct(rates[i])}`,
      );
    button.onpointerleave = () => show("#tip", false);
    button.onclick = () => {
      show("#tip", false);
      $("#netTitle").textContent = description;
      $("#results").innerHTML = `<p>${label(current.id)} &middot; Generation ${row.generation}</p>
        <div class="value">${pct(rates[i])}</div><p>${row.hits[i]} of ${row.trials} trials matched both choices</p>
        <div class="trials">${Array.from(
          row.outcomes[i],
          (hit, n) =>
            `<span class="${hit === "1" ? "hit" : ""}" aria-label="Trial ${n + 1}: ${hit === "1" ? "match" : "miss"}">${n + 1}${icon(hit === "1" ? "check" : "x")}</span>`,
        ).join("")}</div>`;
      $("#detail").showModal();
    };
  });
}
$("#generation").onchange = (e) => {
  pinnedGen = Number(e.target.value) || null;
  population();
};

function estimate() {
  const n = $("#length").valueAsNumber;
  $("#estimate").textContent = $("#length").validity.valid
    ? fmt(config.population) + " networks, " + fmt(n * config.trials * config.population) + " training trials"
    : "";
}
$("#length").oninput = estimate;
$("#random").onclick = () => ($("#seed").value = crypto.getRandomValues(new Uint32Array(1))[0]);
$("#new").onclick = () => {
  $("#error").textContent = "";
  if (runs.length) $("#random").click();
  else $("#seed").value = 42;
  estimate();
  $("#launch").showModal();
};
document.querySelectorAll(".close").forEach((b) => (b.onclick = () => b.closest("dialog").close()));
$("form").onsubmit = async (event) => {
  event.preventDefault();
  const submit = $("form .primary");
  submit.disabled = true;
  try {
    const response = await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed: $("#seed").valueAsNumber, generations: $("#length").valueAsNumber }),
    });
    if (!response.ok) {
      $("#error").textContent =
        response.status === 409
          ? "Another experiment is running."
          : response.status === 507
            ? "History is full or storage is unavailable."
            : "Could not start the experiment.";
      return;
    }
    const { id } = await response.json();
    $("#launch").close();
    selectRun(id);
  } catch {
    $("#error").textContent = "Connection lost. Check run history before retrying.";
  } finally {
    submit.disabled = false;
  }
};

async function get(url) {
  const response = await fetch(url, { signal: AbortSignal.timeout(5000) });
  if (!response.ok) throw new Error("Could not read training data");
  return response.json();
}
async function refresh() {
  clearTimeout(timer);
  const request = ++revision;
  try {
    const snapshot = await get("/api/runs");
    const benchmark = snapshot.simulator ? await get(simulator.url()) : null;
    const list = snapshot.runs;
    const item = list.find((r) => r.id === selected) || list[0];
    const changed =
      item?.id !== current?.id || item?.completed !== current?.completed || item?.status !== current?.status;
    const detail = !item ? null : changed ? await get("/api/runs/" + item.id) : current;
    if (request !== revision) return;
    const first = !config;
    const idsChanged = runs[0]?.id !== list[0]?.id;
    runs = list;
    config = snapshot.config;
    if (simulator.data?.act?.run_id !== benchmark?.act?.run_id) {
      const pinned = actView.generation;
      actView.reset();
      if (pinned) return refresh();
    }
    if (simulator.generation && simulator.data?.training?.run_id !== benchmark?.training?.run_id) {
      simulator.generation = "";
      simulator.trial = null;
      return refresh();
    }
    simulator.data = benchmark;
    const ppoRunning = benchmark?.ppo?.status === "running";
    if (first && benchmark?.ppo && (ppoRunning || !benchmark.busy)) simulator.mode = "ppo";
    show('[data-page="simulator"]', !!benchmark);
    show('[data-page="live"]', !!benchmark?.act?.live_play);
    if (detail?.id !== current?.id) pinnedGen = null;
    current = detail;
    if (idsChanged || first)
      $("#pick").innerHTML = runs.map((r) => `<option value="${r.id}">${label(r.id)}</option>`).join("");
    if (item) $("#pick").value = item.id;
    const active = list.some((r) => r.status === "running");
    $("#new").disabled = active || !!benchmark?.busy;
    $("#new").title = $("#new").disabled ? "Run in progress" : "";
    $("#connection").textContent =
      benchmark?.act?.assessing || (ppoRunning && ["assessment", "campaign_assessment"].includes(benchmark.ppo.phase)) ? "Assessing"
      : active || ppoRunning || benchmark?.training?.status === "running" || benchmark?.act?.status === "running"
        ? "Training"
        : benchmark?.busy ? "Simulating" : "Connected";
    $("#connection").className = "online";
    show("#problem", false);
    if (first) route();
    else if (changed || page === "simulator" || page === "live") render();
    else if (page !== "model" && runs.length) table();
  } catch (error) {
    if (request !== revision) return;
    $("#connection").textContent = "Disconnected";
    $("#connection").className = "off";
    $("#new").disabled = true;
    $("#startBench").disabled = true;
    $("#startTraining").disabled = true;
    $("#startAct").disabled = true;
    $("#startPpo").disabled = true;
    $("#newPpo").disabled = true;
    $("#warmPpo").disabled = true;
    $("#testChampion").disabled = true;
    $("#newAct").disabled = true;
    $("#liveLaunch").disabled = true;
    $("#problem").textContent = "Update unavailable. Retrying automatically.";
    show("#problem", true);
    console.error(error);
  } finally {
    if (request === revision)
      timer = setTimeout(refresh, runs[0]?.status === "running" ? 500 : simulator.data?.busy ? 1000 : 3000);
  }
}
route();
refresh();
