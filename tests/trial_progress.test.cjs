const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(require.resolve("../src/web/benchmark.js"), "utf8");
const progress = vm.runInNewContext(source + "\ntrialProgress", { document: { addEventListener() {} } });

function actFixture() {
  const element = () => ({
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
  const view = vm.runInNewContext(source + "\n({ actView, actScore, actTrends, simulator, assessments, decisionMetrics })", {
    document: { addEventListener() {}, createElement: element, querySelectorAll: () => [] },
    $, show(selector, visible) { $(selector).hidden = !visible; },
    pct: (n) => (100 * n).toFixed(1) + "%",
    fmt: (n) => Number(n).toLocaleString("en-US"),
    title: (s) => s[0].toUpperCase() + s.slice(1),
    spark: (values) => values.join(","),
  });
  view.actView.networkOptions = (rows) => { view.rows = Array.from(rows); };
  view.actView.inspect = () => {};
  return { $, view };
}

test("Act 1 ranks clears before summed fitness, not kills, and leaves pending networks last", () => {
  const { view, $ } = actFixture();
  const cases = [
    { network: 1, seed: "A", points: 9, fitness: 500 },
    { network: 2, seed: "A", points: 1, fitness: 300 },
    { network: 2, seed: "B", points: 1, fitness: 201 },
    { network: 3, seed: "A", outcome: "boss_clear", points: 0, fitness: 400 },
    { network: 4, seed: "A", points: 0, fitness: 0 },
  ];
  const t = { networks: 5, seeds: ["A", "B"], history: [], detail: { generation: 1, cases } };
  view.actView.population(t);
  assert.deepEqual(view.rows.map((r) => r.id), [3, 2, 1, 4, 0]);
  assert.equal(view.rows[1].fitness, 501);
  assert.equal(view.rows[1].points, 2);
  assert.equal(view.rows.at(-1).fitness, null);
  $("#actSort").value = "id";
  view.actView.population(t);
  assert.deepEqual(view.rows.map((r) => r.id), [0, 1, 2, 3, 4]);
});

test("Adaptive charts and history compare champion and population scores per map", () => {
  const { view, $ } = actFixture();
  const history = [
    { generation: 100, points: 12, fitness: 1200, avg_fitness: 930, max_fitness: 1300, cases: Array(2) },
    { generation: 101, points: 20, fitness: 2100, avg_fitness: 1600, max_fitness: 2500, cases: Array(5) },
  ];
  view.actTrends(history, true);
  assert.equal($("#actMeanSpark").innerHTML, "46.5,32");
  assert.equal($("#actMaxSpark").innerHTML, "65,50");
  assert.equal($("#actMaxPeak").textContent, "Peak 65.0 · Gen 100");
  for (const column of ["fitness", "points", "avg_fitness"]) {
    view.actView.sortBy(column);
    assert.equal(view.actView.champions(history, true)[0].generation, 100);
    assert.equal(view.actView.champions(history, false)[0].generation, 101);
  }
  assert.equal(history[0].fitness, 1200);
});

test("New campaign options are independent, estimate scheduled trials and never change a resume", () => {
  const { view: { simulator }, $ } = actFixture();
  const schedule = [[100, 2], [300, 5], [600, 10], [1000, 20]];
  simulator.data = { act: { generation: 99, run_id: 14, interval: 25, networks: 25, limit: 1000,
    adaptive: true, embeddings: false, schedule } };
  $("#trainingLaunch").showModal = () => {};
  const input = $("#trainingGenerations");
  input.validity = { valid: true };
  Object.defineProperty(input, "valueAsNumber", { get: () => Number(input.value) });
  simulator.openLaunch(true, "act");
  assert.equal($("#campaignSettings").hidden, false);
  assert.equal($("#actAdaptive").checked, false);
  assert.equal($("#actEmbeddings").checked, true);
  assert.deepEqual({ ...simulator.trainingOptions() },
    { kind: "act", fresh: true, generations: 500, adaptive: false, embeddings: true });
  assert.match($("#seedSchedule").textContent, /2 maps per generation/);
  assert.match($("#trainingPreview").textContent, /25,000 training trials · 20 Act 1 assessments/);
  assert.equal($("#add400").hidden, true);
  $("#actAdaptive").checked = true;
  $("#actAdaptive").onchange();
  assert.match($("#seedSchedule").textContent, /5 maps in generations 101–300/);
  assert.match($("#trainingPreview").textContent, /80,000 training trials/);
  input.value = 1000;
  input.oninput();
  assert.match($("#trainingPreview").textContent, /305,000 training trials/);
  assert.match($("#trainingPreview").textContent, /40 .*assessments/);
  $("#actAdaptive").checked = false;
  $("#actAdaptive").onchange();
  assert.match($("#trainingPreview").textContent, /50,000 training trials/);
  assert.deepEqual({ ...simulator.trainingOptions() },
    { kind: "act", fresh: true, generations: 1000, adaptive: false, embeddings: true });
  $("#actEmbeddings").checked = false;
  $("#actAdaptive").checked = true;
  simulator.openLaunch(true, "act");
  assert.deepEqual({ ...simulator.trainingOptions() },
    { kind: "act", fresh: true, generations: 500, adaptive: false, embeddings: true });
  simulator.openLaunch(false, "act");
  assert.equal($("#add400").hidden, false);
  assert.equal($("#campaignSettings").hidden, true);
  assert.match($("#trainingPreview").textContent, /550 training trials/);
  assert.deepEqual({ ...simulator.trainingOptions() }, { kind: "act", fresh: false, generations: 5 });
  simulator.data.act.generation = 100;
  simulator.openLaunch(false, "act");
  assert.match($("#trainingPreview").textContent, /625 training trials · 1 Act 1 assessment\./);
  simulator.data.act.measurements = [{ generation: 100 }];
  simulator.openLaunch(false, "act");
  assert.match($("#trainingPreview").textContent, /0 Act 1 assessments/);
  simulator.data.act.schedule = undefined;
  simulator.openLaunch(true, "act");
  assert.equal($("#campaignSettings").hidden, true);
  assert.deepEqual({ ...simulator.trainingOptions() }, { kind: "act", fresh: true, generations: 5 });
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
  assert.equal(latest.children[0].textContent, "50");
  assert.equal(latest.children[4].textContent, "—");
  assert.equal(first.children[4].textContent, "0.0%");
  view.assessments({ ...t, run_id: 2, measurements: [], measurement_error: "Unavailable" });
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
  const cases = [{ network: 0, points: 1 }, { network: 1, points: 4 }];
  const history = [{ generation: 1, cases }, { generation: 2, fitness: 30, avg_fitness: 0 },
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
  view.actView.population({ ...t, history: [{ ...champion, origin: "crossover" }] });
  assert.equal(stats()[0], "crossover");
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
