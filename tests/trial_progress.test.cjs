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
  const view = vm.runInNewContext(source + "\n({ actView, actScore, actTrends, simulator })", {
    document: { addEventListener() {}, createElement: element, querySelectorAll: () => [] },
    $, show(selector, visible) { $(selector).hidden = !visible; },
    pct: (n) => (100 * n).toFixed(1) + "%",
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
