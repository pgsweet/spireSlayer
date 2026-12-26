const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(require.resolve("../src/web/benchmark.js"), "utf8");
const progress = vm.runInNewContext(source + "\ntrialProgress", { document: { addEventListener() {} } });

function actFixture() {
  const element = () => ({
    dataset: {},
    style: { setProperty(key, value) { this[key] = value; } },
    setAttribute(key, value) { this[key] = String(value); },
    append(...children) { this.children = children; },
    replaceChildren(...children) { this.children = children; },
  });
  const elements = new Map();
  const $ = (selector) => {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  };
  $("#actHistory").rows = [];
  $("#actSort").value = "rank";
  const view = vm.runInNewContext(source + "\n({ actView, actScore, actTrends, campaignProgress, simulator, assessments, decisionMetrics, speciesChart, speciesBands, speciesColor })", {
    document: { addEventListener() {}, createElement: element, querySelectorAll: () => [] },
    $, show(selector, visible) { $(selector).hidden = !visible; },
    pct: (n) => (100 * n).toFixed(1) + "%",
    fmt: (n) => Number(n).toLocaleString("en-US"),
    title: (s) => s[0].toUpperCase() + s.slice(1),
    spark: (values) => values.join(","),
    Option: function(text, value) { this.text = text; this.value = value; },
  });
  const renderOptions = view.actView.networkOptions;
  view.actView.networkOptions = (rows, selected, count) => {
    view.rows = Array.from(rows);
    renderOptions(rows, selected, count);
  };
  view.actView.inspect = () => {};
  return { $, view };
}

test("Earlier campaigns keep clears-first ranking and leave pending networks last", () => {
  const { view, $ } = actFixture();
  const cases = [
    { network: 1, seed: "A", points: 9, fitness: 500 },
    { network: 1, seed: "B", points: 0, fitness: 0 },
    { network: 2, seed: "A", points: 1, fitness: 300 },
    { network: 2, seed: "B", points: 1, fitness: 201 },
    { network: 3, seed: "A", outcome: "boss_clear", points: 0, fitness: 400 },
    { network: 3, seed: "B", points: 0, fitness: 0 },
    { network: 4, seed: "A", points: 0, fitness: 0 },
  ];
  const t = { networks: 5, seeds: ["A", "B"], history: [], detail: { generation: 1, cases } };
  view.actView.population(t);
  assert.deepEqual(view.rows.map((r) => r.id), [3, 2, 1, 4, 0]);
  assert.equal(view.rows[1].fitness, 250.5);
  assert.equal(view.rows[1].points, 2);
  assert.equal(view.rows.at(-1).fitness, null);
  $("#actSort").value = "id";
  view.actView.population(t);
  assert.deepEqual(view.rows.map((r) => r.id), [0, 1, 2, 3, 4]);
});

test("Selective runs rank completed means first and break ties by clears", () => {
  const { view, $ } = actFixture();
  const cases = [
    { network: 0, seed: "A", points: 8, fitness: 400, clears: 1 },
    { network: 0, seed: "B", points: 2, fitness: 0, clears: 1 },
    { network: 1, seed: "A", points: 2, fitness: 500 },
    { network: 1, seed: "B", points: 2, fitness: 0 },
    { network: 2, seed: "A", points: 2, fitness: 250, clears: 1 },
    { network: 2, seed: "B", points: 2, fitness: 250 },
    { network: 3, seed: "A", points: 1, fitness: 900 },
  ];
  view.actView.population({ networks: 4, selective: true, seeds: ["A", "B"], history: [],
    detail: { generation: 1, cases } });
  assert.deepEqual(view.rows.map((r) => r.id), [2, 1, 0, 3]);
  assert.equal(view.rows[3].fitness, null);
  assert.match($("#actNetworkPick").children[0].text, /25.0 fitness\/map/);
  assert.match($("#actNetworkPick").children[3].text, /1 \/ 2 trials/);
  assert.match($("#actRank").textContent, /Mean fitness, then clears/);
});

test("Fixed and adaptive charts and history compare champion and population scores per map", () => {
  const { view, $ } = actFixture();
  const history = [
    { generation: 100, points: 12, fitness: 1200, avg_fitness: 930, max_fitness: 1300, cases: Array(2) },
    { generation: 101, points: 20, fitness: 2100, avg_fitness: 1600, max_fitness: 2500, cases: Array(5) },
  ];
  view.actTrends(history);
  assert.equal($("#actMeanLabel").textContent, "Mean fitness per map");
  assert.equal($("#actMeanSpark").innerHTML, "46.5,32");
  assert.equal($("#actMaxSpark").innerHTML, "65,50");
  assert.equal($("#actMaxPeak").textContent, "Peak 65.0 · Gen 100");
  for (const column of ["fitness", "points", "avg_fitness"]) {
    view.actView.sortBy(column);
    assert.equal(view.actView.champions(history)[0].generation, 100);
  }
  assert.equal(history[0].fitness, 1200);
});

test("New campaign options are independent, estimate scheduled trials and never change a resume", () => {
  const { view: { simulator }, $ } = actFixture();
  const schedule = [[100, 2], [300, 5], [600, 10], [1000, 20]];
  simulator.data = { act: { generation: 99, run_id: 14, interval: 25, networks: 25, limit: 1000,
    adaptive: true, embeddings: false, reward_curriculum: false, schedule,
    fresh_schedule: [[100, 2], [250, 3], [400, 5], [1000, 10]] } };
  $("#trainingLaunch").showModal = () => {};
  const input = $("#trainingGenerations");
  input.validity = { valid: true };
  Object.defineProperty(input, "valueAsNumber", { get: () => Number(input.value) });
  simulator.openLaunch(true, "act");
  assert.equal($("#campaignSettings").hidden, false);
  assert.equal($("#actAdaptive").checked, true);
  assert.equal($("#actEmbeddings").checked, true);
  assert.equal($("#actCurriculum").checked, true);
  assert.equal($("#actSize").value, "50");
  assert.match($("#trainingPreview").textContent, /120,000 training trials · 20 Act 1 assessments/);
  assert.match($("#trainingPreview").textContent, /10,000 qualification trials/);
  assert.deepEqual({ ...simulator.trainingOptions() },
    { kind: "act", fresh: true, generations: 500, adaptive: true, embeddings: true, reward_curriculum: true, population_size: 50 });
  $("#actCurriculum").checked = false;
  assert.equal(simulator.trainingOptions().reward_curriculum, false);
  $("#actCurriculum").checked = true;
  $("#actAdaptive").checked = false;
  $("#actSize").value = "25";
  $("#actSize").onchange();
  assert.equal(simulator.trainingOptions().population_size, 25);
  assert.match($("#seedSchedule").textContent, /2 maps per generation/);
  assert.match($("#trainingPreview").textContent, /25,000 training trials · 20 Act 1 assessments/);
  assert.equal($("#add400").hidden, true);
  $("#actAdaptive").checked = true;
  $("#actAdaptive").onchange();
  assert.match($("#seedSchedule").textContent, /3 maps in generations 101–250/);
  assert.match($("#trainingPreview").textContent, /60,000 training trials/);
  input.value = 1000;
  input.oninput();
  assert.match($("#trainingPreview").textContent, /185,000 training trials/);
  assert.match($("#trainingPreview").textContent, /40 .*assessments/);
  $("#actAdaptive").checked = false;
  $("#actAdaptive").onchange();
  assert.match($("#trainingPreview").textContent, /50,000 training trials/);
  assert.deepEqual({ ...simulator.trainingOptions() },
    { kind: "act", fresh: true, generations: 1000, adaptive: false, embeddings: true, reward_curriculum: true, population_size: 25 });
  $("#actEmbeddings").checked = false;
  $("#actEmbeddings").onchange();
  assert.equal($("#actCurriculum").disabled, true);
  assert.equal(simulator.trainingOptions().reward_curriculum, false);
  $("#actAdaptive").checked = true;
  $("#actSize").value = "100";
  $("#actSize").onchange();
  assert.match($("#trainingPreview").textContent, /740,000 training trials/);
  assert.equal(simulator.trainingOptions().population_size, 100);
  simulator.openLaunch(true, "act");
  assert.deepEqual({ ...simulator.trainingOptions() },
    { kind: "act", fresh: true, generations: 500, adaptive: true, embeddings: true, reward_curriculum: true, population_size: 50 });
  assert.equal($("#actCurriculum").disabled, false);
  delete simulator.data.act.reward_curriculum;
  simulator.openLaunch(true, "act");
  assert.equal($("#curriculumSetting").hidden, true);
  assert.equal("reward_curriculum" in simulator.trainingOptions(), false);
  simulator.openLaunch(false, "act");
  assert.equal($("#add400").hidden, false);
  assert.equal($("#campaignSettings").hidden, true);
  assert.match($("#trainingPreview").textContent, /550 training trials/);
  assert.deepEqual({ ...simulator.trainingOptions() }, { kind: "act", fresh: false, generations: 5 });
  simulator.data.act.generation = 100;
  simulator.openLaunch(false, "act");
  assert.match($("#trainingPreview").textContent, /625 training trials · 1 Act 1 assessment\./);
  simulator.data.act.measurements = [{ generation: 100 }];
  simulator.data.act.population_size = 100;
  simulator.data.act.species_enabled = true;
  simulator.openLaunch(false, "act");
  assert.match($("#trainingPreview").textContent, /0 Act 1 assessments/);
  assert.match($("#trainingPreview").textContent, /2,500 training trials/);
  assert.match($("#trainingSummary").textContent, /100 networks/);
  assert.deepEqual({ ...simulator.trainingOptions() }, { kind: "act", fresh: false, generations: 5 });
  simulator.data.act.schedule = undefined;
  simulator.openLaunch(true, "act");
  assert.equal($("#campaignSettings").hidden, true);
  assert.deepEqual({ ...simulator.trainingOptions() }, { kind: "act", fresh: true, generations: 5 });
});

test("Hybrid practice requires the curriculum, has its own trial budget and stays fixed on resume", () => {
  const { view: { simulator }, $ } = actFixture();
  const act = { generation: 50, run_id: 7, interval: 25, networks: 25, limit: 1000,
    adaptive: false, embeddings: true, reward_curriculum: true, hybrid: false,
    schedule: [[100, 2], [250, 3], [400, 5], [1000, 10]] };
  simulator.data = { act };
  $("#trainingLaunch").showModal = () => {};
  const input = $("#trainingGenerations");
  input.validity = { valid: true };
  Object.defineProperty(input, "valueAsNumber", { get: () => Number(input.value) });
  const preview = () => $("#trainingPreview").textContent;
  simulator.openLaunch(true, "act");
  assert.equal($("#hybridSetting").hidden, false);
  assert.equal($("#actHybrid").checked, false);
  assert.equal($("#actHybrid").disabled, false);
  assert.equal(simulator.trainingOptions().hybrid, false);
  assert.doesNotMatch(preview(), /practice trials/);
  $("#actHybrid").checked = true;
  $("#actHybrid").onchange();
  assert.equal(simulator.trainingOptions().hybrid, true);
  assert.match(preview(), /50,000 practice trials/);
  assert.match(preview(), /120,000 scored trials/);
  assert.match(preview(), /20 Act 1 assessments/);
  assert.match(preview(), /10,000 qualification trials/);
  $("#actSize").value = "100";
  $("#actSize").onchange();
  assert.match(preview(), /100,000 practice trials/);
  input.value = 3;
  input.oninput();
  assert.match(preview(), /600 practice trials/);
  for (const selector of ["#actHybrid", "#actCurriculum", "#actEmbeddings"]) {
    $(selector).checked = false;
    $(selector).onchange();
    assert.equal($("#actHybrid").disabled, selector !== "#actHybrid");
    assert.equal(simulator.trainingOptions().hybrid, false);
    assert.doesNotMatch(preview(), /practice/);
    $(selector).checked = true;
    $(selector).onchange();
    assert.equal(simulator.trainingOptions().hybrid, true);
  }
  simulator.openLaunch(false, "act");
  assert.doesNotMatch(preview(), /practice/);
  act.hybrid = true;
  simulator.openLaunch(false, "act");
  assert.match($("#trainingSummary").textContent, /Hybrid learning/);
  assert.match(preview(), /250 practice trials/);
  assert.match(preview(), /250 scored trials/);
  assert.deepEqual({ ...simulator.trainingOptions() }, { kind: "act", fresh: false, generations: 5 });
  delete act.hybrid;
  simulator.openLaunch(true, "act");
  assert.equal($("#hybridSetting").hidden, true);
  assert.equal($("#hybridNote").hidden, true);
  assert.equal("hybrid" in simulator.trainingOptions(), false);
  assert.doesNotMatch(preview(), /practice/);
});

test("Practice and scoring use separate progress counts even when their sizes differ", () => {
  const { view, $ } = actFixture();
  const t = { run_id: 7, generation: 104, target: 120, status: "running", hybrid: true, networks: 25,
    pool_size: 20, upcoming: ["A", "B", "C"], total: 75, done: 0, retry: 0,
    practice: { generation: 105, done: 24, total: 50, retry: 1 } };
  view.campaignProgress(t);
  assert.match($("#actStage").textContent, /Practice.*105.*Retry 1/);
  assert.match($("#actCount").textContent, /24 \/ 50 practice trials/);
  assert.equal($("#actProgress").max, 50);
  assert.equal($("#actProgress").value, 24);
  view.campaignProgress({ ...t, practice: null, done: 5 });
  assert.doesNotMatch($("#actStage").textContent, /Practice|Retry/);
  assert.match($("#actCount").textContent, /5 \/ 75 scored trials/);
  assert.equal($("#actProgress").max, 75);
  assert.equal($("#actProgress").value, 5);
  view.campaignProgress({ ...t, practice: null, assessing: 100 });
  assert.match($("#actCount").textContent, /Frozen champion/);
  assert.equal($("#actProgress").hidden, true);
});

test("Large populations preserve species membership by slot while ranking trials", () => {
  const { view } = actFixture();
  const members = Array.from({ length: 100 }, (_, i) => i < 60 ? 1 : 17);
  const cases = [{ network: 99, seed: "A", points: 3, fitness: 320 }];
  view.actView.population({ population_size: 100, seeds: ["A"], history: [],
    detail: { generation: 1, complete: false, members, cases } });
  assert.equal(view.rows.length, 100);
  assert.equal(view.rows[0].id, 99);
  assert.equal(view.rows[0].species, 17);
  assert.equal(view.rows[1].species, 1);
});

function speciesHistory() {
  const group = (id, size, parent = null) => ({
    id, size, born: parent ? 2 : 1, parent, fitness: 21.74, clears: 0, temperature: 1.25,
  });
  return [
    { generation: 1, species: [group(1, 10), group(2, 15)], species_id: 1 },
    { generation: 2, species: [group(1, 5), group(2, 7), group(3, 13, 2)], species_id: 3 },
    { generation: 3, species: [group(1, 15), group(3, 10, 2)], species_id: 3 },
  ];
}

test("Species areas retain identity and join exactly at splits and extinctions", () => {
  const { view: { speciesBands, speciesColor } } = actFixture();
  const history = speciesHistory();
  const paths = (rows) => Array.from(speciesBands(rows, 25), (band) => band.path);
  assert.deepEqual(paths(history.slice(0, 1)), ["M0,15 1,15 1,25 0,25Z", "M0,0 1,0 1,15 0,15Z"]);
  assert.deepEqual(paths(history), [
    "M0,15 1,20 2,10 2,25 1,25 0,25Z",
    "M0,0 1,13 2,10 2,10 1,20 0,15Z",
    "M0,0 1,0 2,0 2,10 1,13 0,0Z",
  ]);
  assert.deepEqual(paths(history), paths(history.map((h) => ({ ...h, species: h.species.slice().reverse() }))));
  assert.equal(new Set(Array.from({ length: 100 }, (_, i) => speciesColor(i + 1))).size, 100);
});

test("Species inspection previews, pins, follows committed generations and resets for a different campaign", () => {
  const { view: { speciesChart, actView, speciesColor }, $ } = actFixture();
  const history = speciesHistory();
  const run = { species_enabled: true, population_size: 25, history };
  const plot = $("#speciesPlot");
  plot.getBoundingClientRect = () => ({ left: 10, width: 100 });
  speciesChart.bind();
  speciesChart.render({ ...run, history: [] });
  assert.equal($("#actSpecies").hidden, true);
  speciesChart.render({ ...run, history: history.slice(0, 2) });
  assert.equal($("#actSpecies").hidden, false);
  assert.equal($("#speciesComparison").hidden, true);
  assert.equal(plot["aria-valuenow"], "2");
  const top = $("#speciesRows").children[0];
  assert.equal(top.style["--swatch"], speciesColor(3));
  assert.equal(top.children[0].children[0].textContent, "S2 → Gen 2");
  assert.deepEqual(top.children.map((node) => node.textContent), ["S3", 13, "21.7", 0, "1.25×"]);
  plot.onpointermove({ pointerType: "mouse", clientX: 9 });
  assert.equal(plot["aria-valuenow"], "1");
  plot.onpointerleave();
  assert.equal(plot["aria-valuenow"], "2");
  plot.onpointerdown({ pointerType: "touch", button: 0, clientX: 10 });
  speciesChart.render(run);
  assert.equal(plot["aria-valuenow"], "1");
  const press = (key) => plot.onkeydown({ key, preventDefault() {} });
  press("ArrowLeft");
  assert.equal(plot["aria-valuenow"], "1");
  press("ArrowRight");
  assert.equal(plot["aria-valuenow"], "2");
  $("#speciesLatest").onclick();
  assert.equal(plot["aria-valuenow"], "3");
  assert.equal($("#speciesLatest").disabled, true);
  assert.match($("#speciesSummary").textContent, /2 species · Champion in S3/);
  press("Home");
  actView.reset();
  speciesChart.render({ ...run, species_enabled: false });
  assert.equal($("#actSpecies").hidden, true);
  plot.onpointerleave();
  speciesChart.render(run);
  assert.equal(plot["aria-valuenow"], "3");
});

test("Species profiles compare real opportunities, pool counts and follow lineage across generations", () => {
  const { view: { speciesChart, actView }, $ } = actFixture();
  const history = speciesHistory();
  for (const h of history) {
    for (const s of h.species) {
      const trials = s.size * 2;
      s.profile = { trials, elite_offered: 0, elite_taken: 0, relic_offered: 0, relic_taken: 0,
        shop_offered: 0, shop_bought: 0, deck_cards: 16 * trials, floors: 12 * trials, steps: 240 * trials,
        bosses: 2, wins: 0 };
    }
  }
  const [a, b, c] = history[1].species;
  Object.assign(a.profile, { elite_taken: 1, elite_offered: 1 });
  Object.assign(b.profile, { elite_taken: 0, elite_offered: 9, relic_taken: 0, relic_offered: 1 });
  Object.assign(c.profile, { elite_taken: 2, elite_offered: 4, floors: 260, bosses: 3, wins: 1 });
  const run = { history, species_enabled: true, population_size: 25 };
  const values = (selector) => $(selector).children.map((row) => row.children.map((node) => node.textContent));
  speciesChart.bind();
  speciesChart.render(run);
  speciesChart.pin(1);
  assert.equal($("#speciesComparison").hidden, false);
  assert.match($("#speciesName").textContent, /S3/);
  assert.match($("#speciesOrigin").textContent, /S2/);
  assert.match($("#speciesDifference").textContent, /optional elite.*2 of 4.*1 of 10/i);
  assert.match($("#speciesSamples").textContent, /26 trials.*24 trials/);
  assert.deepEqual(values("#speciesChoices")[0], ["Optional elites chosen", "2/4 · 50.0%", "1/10 · 10.0%"]);
  assert.deepEqual(values("#speciesChoices")[1], ["Relic rewards taken", "—", "0/1 · 0.0%"]);
  assert.deepEqual(values("#speciesOutcomes")[0], ["Act 1 boss reached", "3/26 · 11.5%", "4/24 · 16.7%"]);
  $("#speciesAgainst").value = "2";
  $("#speciesAgainst").onchange();
  assert.deepEqual(values("#speciesChoices")[0], ["Optional elites chosen", "2/4 · 50.0%", "0/9 · 0.0%"]);
  const button = $("#speciesRows").children[2].children[0].children[0];
  button.onclick();
  assert.equal(button["aria-pressed"], "true");
  assert.match($("#speciesName").textContent, /S1/);
  assert.match($("#speciesDifference").textContent, /1 of 1.*0 of 9/);
  assert.deepEqual(values("#speciesChoices")[0], ["Optional elites chosen", "1/1 · 100.0%", "0/9 · 0.0%"]);
  speciesChart.show(2);
  assert.match($("#speciesName").textContent, /S1/);
  assert.equal($("#speciesAgainst").value, "");
  assert.doesNotMatch($("#speciesDifference").textContent, /optional elite|NaN|Infinity/i);
  speciesChart.show(1);
  assert.equal($("#speciesAgainst").value, "2");
  actView.reset();
  speciesChart.render({ ...run, history: [{ ...history[0], species: [history[0].species[0]] }] });
  assert.equal($("#speciesAgainstLabel").hidden, true);
  assert.match($("#speciesDifference").textContent, /only species/i);
  assert.equal(values("#speciesChoices")[0].length, 2);
  actView.reset();
  speciesChart.render(run);
  assert.match($("#speciesName").textContent, /S3/);
  assert.equal($("#speciesAgainst").value, "");
});

test("Assessment failures and zero outcomes remain distinct and clear across runs", () => {
  const { $, view } = actFixture();
  const t = { run_id: 1, interval: 25, measurements: [
    { generation: 25, network: 0, trials: 1250, valid: 50, invalid: 0, wins: 0, bosses: 0,
      floor: 2.84, kills: 1.5, win_hp: null },
    { generation: 50, network: 5, trials: 2500, valid: 0, invalid: 50, wins: 0, bosses: 0,
      floor: null, kills: null, win_hp: null },
  ] };
  view.assessments(t);
  const [latest, first] = $("#assessmentScores").children;
  assert.equal($("#assessmentBudget").hidden, true);
  view.assessments({ ...t, hybrid: true });
  assert.equal($("#assessmentBudget").hidden, false);
  assert.equal(latest.children[0].textContent, "50");
  assert.equal(latest.children[4].textContent, "—");
  assert.equal(first.children[4].textContent, "0.0%");
  view.assessments({ ...t, run_id: 2, measurements: [], measurement_error: "Unavailable" });
  assert.equal($("#assessmentBudget").hidden, true);
  assert.equal($("#assessmentScores").children.length, 0);
  assert.equal($("#assessmentError").textContent, "Unavailable");
});

test("Elite choices exclude forced paths, survival includes them and missing offers have no rate", () => {
  const { $, view } = actFixture();
  const metrics = {
    trials: 50, elite_offered: 8, elite_taken: 2, elite_forced: 1, elite_wins: 2,
    relic_taken: 0, relic_offered: 4, relic_skipped: 4, shop_bought: 0, shop_offered: 0,
    floors: [{ act: 1, row: 7, trials: 20, mean_relics: 2.1 }],
    relics: [{ model_id: "BURNING_BLOOD", acts: 50, clears: 2 }],
  };
  view.decisionMetrics({ metrics, detail: { generation: 12 } });
  assert.deepEqual($("#decisionStats").children.map((el) => el.children[1].textContent),
    ["2 / 8 · 25.0%", 1, "2 / 3 · 66.7%", "0 / 4 · 0.0%", 4, "—"]);
  assert.deepEqual($("#floorMetrics").children[0].children.map((el) => el.textContent), ["1", "7", "20", "2.10"]);
  assert.deepEqual($("#relicMetrics").children[0].children.map((el) => el.textContent),
    ["Burning Blood", "50", "2", "4.0%"]);
  view.decisionMetrics({ metrics: null });
  assert.equal($("#actMetrics").hidden, true);
});

test("Boss diagnostics preserve zero values and distinguish unavailable measurements", () => {
  const { view, $ } = actFixture();
  const metrics = { floors: [], relics: [], trials: 50, bosses: [
    { act: 1, boss: "TEST_BOSS", attempts: 2, wins: 1, damage: 80, damage_samples: 2, hp: 50,
      deck: 15, relics: 3, energy: 0, cards: [{ model_id: "BASH", count: 2 }] },
    { act: 2, boss: "OTHER_BOSS", attempts: 1, wins: 0, relics: 4 },
  ] };
  view.decisionMetrics({ metrics, detail: { generation: 100 } });
  assert.deepEqual($("#bossRows").children[0].children.map((el) => el.textContent),
    ["1", "Test", "1 / 2", "50.0%", "50.0", "80.0%", "15.0", "3.0", "0.00", "2"]);
  assert.deepEqual($("#bossRows").children[1].children.map((el) => el.textContent),
    ["2", "Other", "0 / 1", "0.0%", "—", "—", "—", "4.0", "—", "—"]);
  assert.match($("#bossDecks").children[0].textContent, /Bash ×2/);
  view.decisionMetrics({ metrics: { ...metrics, bosses: [] }, detail: { generation: 101 } });
  assert.equal($("#bossRows").children.length, 0);
  assert.match($("#bossSummary").textContent, /No boss encounters/);
  view.decisionMetrics({ metrics: null });
  assert.equal($("#bossMetrics").hidden, true);
});

test("Population trends use per-map group means and independent qualification denominators", () => {
  const { view, $ } = actFixture();
  const history = [2, 3].map((maps, i) => ({
    generation: 100 + i, cases: Array(maps), bottom_fitness: 0, avg_fitness: 500 * maps,
    top_fitness: 700 * maps, max_fitness: (900 + 100 * i) * maps,
    qualification: { maps: 20, fitness: 12000 },
  }));
  $("#fitnessWindow").value = "10";
  view.actTrends(history);
  assert.equal($("#populationTrends").hidden, false);
  assert.equal($("#fitnessBest").textContent, "95.0");
  assert.equal($("#fitnessTop").textContent, "70.0");
  assert.equal($("#fitnessMean").textContent, "50.0");
  assert.equal($("#fitnessLow").textContent, "0.0");
  assert.equal($("#fitnessQualified").textContent, "60.0");
  assert.match($("#fitnessPeaks").textContent, /Best 100.0 \(Gen 101\)/);
  assert.doesNotMatch($("#fitnessLines").innerHTML, /NaN|undefined/);
  $("#fitnessWindow").value = "1";
  $("#fitnessWindow").onchange();
  assert.equal($("#fitnessBest").textContent, "100.0");
  $("#fitnessPlot").onkeydown({ key: "ArrowLeft", preventDefault() {} });
  assert.equal($("#fitnessBest").textContent, "90.0");
  view.actTrends([]);
  assert.equal($("#populationTrends").hidden, true);
});

test("Inspecting a generation with fewer maps selects an available trial", () => {
  const { view: { actView } } = actFixture();
  const cases = [{ network: 0, seed: "A", points: 3, fitness: 0 }];
  let selection;
  actView.cell = 19;
  actView.inspect = (seeds, network, active) => { selection = active; };
  actView.population({ networks: 1, seeds: ["A", "B"], history: [], detail: { generation: 1, cases } });
  assert.equal(selection, 0);
});

test("Legacy champions still rank by kills", () => {
  const { view, $ } = actFixture();
  const cases = [{ network: 0, seed: "A", points: 1 }, { network: 1, seed: "A", points: 4 }];
  const history = [{ generation: 1, cases: [cases[1]] }, { generation: 2, fitness: 30, avg_fitness: 0 },
    { generation: 3, fitness: 600, avg_fitness: 312.5 }];
  view.actView.generation = 1;
  view.actView.population({ networks: 2, seeds: ["A"], history, detail: { generation: 1, cases } });
  assert.deepEqual(view.rows.map((r) => r.id), [1, 0]);
  assert.equal(view.rows[0].fitness, null);
  assert.match($("#actRank").textContent, /kills/);
});

test("Champion sorts use numbers, break ties newest first and keep missing scores last", () => {
  const { view: { actView } } = actFixture();
  const history = [
    { generation: 1, points: 11 },
    { generation: 2, points: 3, fitness: 900, avg_fitness: 201.25 },
    { generation: 3, points: 10, fitness: 1000, avg_fitness: 0 },
    { generation: 4, points: 3, fitness: 900, avg_fitness: 201.75 },
  ];
  const order = () => Array.from(actView.champions(history), (h) => h.generation);
  assert.deepEqual(order(), [4, 3, 2, 1]);
  actView.sortBy("fitness");
  assert.deepEqual(order(), [3, 4, 2, 1]);
  actView.sortBy("fitness");
  assert.deepEqual(order(), [4, 2, 3, 1]);
  actView.sortBy("points");
  assert.deepEqual(order(), [1, 3, 4, 2]);
  actView.sortBy("avg_fitness");
  assert.deepEqual(order(), [4, 2, 3, 1]);
  actView.sortBy("avg_fitness");
  assert.deepEqual(order(), [3, 2, 4, 1]);
  history.push({ generation: 5, points: 1, fitness: 808, avg_fitness: 100 });
  assert.deepEqual(order(), [3, 5, 2, 4, 1]);
  assert.deepEqual(history.map((h) => h.generation), [1, 2, 3, 4, 5]);
  actView.sortBy("generation");
  assert.deepEqual(order(), [5, 4, 3, 2, 1]);
});

test("Fitness charts use complete population statistics, not champion rank or historical records", () => {
  const { view, $ } = actFixture();
  const history = [
    { generation: 1, points: 8 },
    { generation: 2, fitness: 900, avg_fitness: 312.5, max_fitness: 1000 },
    { generation: 3, fitness: 0, avg_fitness: 0, max_fitness: 0 },
  ];
  view.actTrends(history);
  assert.equal($("#actTrends").hidden, false);
  assert.equal($("#actMeanSpark").innerHTML, "31.25,0");
  assert.equal($("#actMaxSpark").innerHTML, "100,0");
  assert.equal($("#actMaxPeak").textContent, "Peak 100.0 · Gen 2");
  view.actTrends(history.slice(0, 2));
  assert.equal($("#actTrends").hidden, true);
});

test("Trial scores distinguish missing fitness from zero and convert both tenths fields", () => {
  const { view } = actFixture();
  assert.equal(view.actScore({ points: 3 }), "3 kills");
  assert.equal(view.actScore({ points: 0, fitness: 0, elites: 0, damage_bonus: 0 }),
    "0.0 fitness · 0 kills · 0 elite wins · +0.0 damage bonus");
  assert.equal(view.actScore({ points: 1, fitness: 425, elites: 1, damage_bonus: 45 }),
    "42.5 fitness · 1 kill · 1 elite win · +4.5 damage bonus");
});

test("Population stats follow committed generations, including a new run at the same generation", () => {
  const { view, $ } = actFixture();
  const champion = {
    generation: 2, network: 0, cases: [], fitness: 875, avg_fitness: 621.2, max_row: 8, avg_row: 4.25,
    survival: 0.82, diversity: 0.5, temperature: 1.25, stagnation: 0, origin: "mutation",
  };
  const t = { networks: 1, seeds: ["A"], generation: 2, history: [{ generation: 1, cases: [] }, champion],
    detail: { generation: 3, complete: false, cases: [] } };
  view.actView.population(t);
  const stats = () => $("#actStats").children.map((el) => el.children[1].textContent);
  assert.equal($("#actStats").hidden, false);
  assert.deepEqual(stats(), ["mutation", "87.5 / 62.12", "8 / 4.25", "82.0%", "50.0%", "1.25×", 0]);
  view.actView.reset();
  const practice = { seed: "SPIRETRAIN07", draws: [1, 2], updated: 0, trials: 2, retry: 1 };
  view.actView.population({ ...t, history: [{ ...champion, practice }] });
  assert.deepEqual(stats().slice(-4), ["SPIRETRAIN07", 2, 1, 0]);
  view.actView.reset();
  view.actView.population({ ...t, history: [{ ...champion, origin: "crossover" }] });
  assert.equal(stats()[0], "crossover");
  assert.equal(stats().length, 7);
  view.actView.generation = 1;
  view.actView.population(t);
  assert.equal($("#actStats").hidden, true);
});

test("Act 1 preset adds 400 without submitting and respects remaining capacity", () => {
  const { view: { simulator }, $ } = actFixture();
  $("#trainingLaunch").showModal = () => {};
  const input = $("#trainingGenerations");
  input.validity = { valid: true };
  Object.defineProperty(input, "valueAsNumber", { get: () => Number(input.value) });
  simulator.data = { act: { run_id: 7, generation: 399, limit: 1000 } };
  simulator.openLaunch(false, "act");
  assert.equal($("#add400").disabled, false);
  $("#add400").onclick();
  assert.equal(input.valueAsNumber, 400);
  assert.equal($("#trainingTarget").textContent, "Target: 799");
  simulator.data.act.generation = 601;
  simulator.openLaunch(false, "act");
  assert.equal($("#add400").disabled, true);
  simulator.openLaunch(true, "act");
  assert.equal($("#continuationOptions").hidden, false);
  assert.equal($("#add400").disabled, false);
  $("#add400").onclick();
  assert.equal($("#trainingTarget").textContent, "Target: 400");
});

test("Legacy Continue explains the saved offspring and scoring change only when resuming", () => {
  const { view: { simulator }, $ } = actFixture();
  $("#trainingGenerations").validity = { valid: true };
  $("#trainingLaunch").showModal = () => {};
  simulator.data = { act: { legacy: true, run_id: 1, generation: 2, limit: 100 } };
  simulator.openLaunch(false, "act");
  assert.match($("#trainingSummary").textContent, /saved offspring.*new fitness/);
  assert.equal($("#trainingGenerations").max, 98);
  simulator.openLaunch(true, "act");
  assert.match($("#trainingSummary").textContent, /fresh population/);
  simulator.data.act.legacy = false;
  simulator.openLaunch(false, "act");
  assert.doesNotMatch($("#trainingSummary").textContent, /new fitness/);
});

test("Campaign progress reserves 100 for Act 3 victory", () => {
  const route = Array.from({ length: 16 }, (_, i) => ({ row: i + 1 }));
  const acts = [{ route }, { route }, { route }];
  assert.equal(progress({ outcome: "victory", acts, route }), 100);
  const loss = progress({ outcome: "death", acts, route });
  assert.ok(loss > 95 && loss < 100);
  assert.ok(progress({ outcome: "death", acts: acts.slice(0, 2), route }) < loss);
  const longer = { route: [...route, { row: 17 }] };
  for (const stages of [[acts[0], longer, acts[2]], [acts[0], longer, longer]]) {
    const depth = stages.reduce((n, a) => n + a.route.length, 0);
    const extended = progress({ outcome: "death", acts: stages });
    assert.ok(extended > loss && extended < 100);
    assert.equal(progress({ outcome: "death", depth, act_count: 3 }), extended);
  }
});

test("two-room outcomes use progress, never enemy points or remaining HP", () => {
  assert.equal(progress(null), null);
  assert.equal(progress({ first_won: false, second_won: null, enemy_points: 3 }), 0);
  const second = progress({ first_won: true, second_won: false });
  const won = progress({ first_won: true, second_won: true });
  assert.ok(0 < second && second < won && won < 100);
  assert.equal(progress({ first_won: true, second_won: true, hp: [80, 80], enemy_points: 4 }), won);
});

test("Act 1 progress increases by rooms cleared, with the endpoint reserved for the boss result", () => {
  const death = (row) => progress({ outcome: "death", route: Array.from({ length: row }, (_, i) => ({ row: i + 1 })) });
  assert.equal(death(1), 0);
  assert.equal(death(3), progress({ first_won: true, second_won: true }));
  for (let i = 2; i <= 16; i++) assert.ok(death(i) > death(i - 1));
  assert.ok(death(16) < 100);
  assert.equal(progress({ outcome: "boss_clear" }), 100);
  assert.equal(progress({ outcome: "death", route: [] }), null);
  assert.equal(progress({ outcome: "timeout" }), null);
});
