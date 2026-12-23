const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(require.resolve("../src/web/benchmark.js"), "utf8");

function fixture(status = 202) {
  const elements = new Map(), requests = [];
  const element = () => ({
    children: [],
    dataset: {},
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    querySelector(name) {
      assert.equal(name, "button");
      return this.children[1].children[0];
    },
  });
  const $ = (selector) => {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  };
  $("#problem").hidden = true;
  const { livePlay, simulator, campaignPanel } = vm.runInNewContext(
    source + "\n({ livePlay, simulator, campaignPanel })", {
      document: { addEventListener() {}, createElement: element },
      $, show(selector, visible) { $(selector).hidden = !visible; },
      fmt: String, refresh() {},
      async fetch(path, options) {
        requests.push([path, options.method, JSON.parse(options.body)]);
        return { status, ok: status === 202 };
      },
    },
  );
  const act = {
    run_id: 45, history: [
      { generation: 211, network: 40, fitness: 3200, cases: Array(2), clears: 0, weights_saved: false },
      { generation: 417, network: 35, fitness: 7600, cases: Array(2), clears: 1, species_id: 25 },
      { generation: 497, network: 13, fitness: 8300, cases: Array(5), clears: 1 },
    ],
    live_play: { local: true, best_generation: 417, top_generations: [417, 497] },
  };
  simulator.data = { act, busy: false };
  return { $, livePlay, act, simulator, campaignPanel, requests };
}

test("Live Play selects the run leader, preserves pins and refuses a dropped champion", async () => {
  const { $, livePlay, act, requests } = fixture();
  livePlay.render(act);
  assert.equal($("#liveGeneration").value, 417);
  assert.equal($("#liveModel").textContent, "Model #35");
  assert.equal($("#liveRank").textContent, "Best in run");
  assert.equal($("#liveLaunch").disabled, false);
  assert.equal($("#liveRanks").children.length, 2);
  assert.equal($("#liveRanks").children[0].children[4].textContent, "380.0");
  assert.equal($("#liveRanks").children[1].children[4].textContent, "166.0");
  const stats = () => $("#liveStats").children.map((cell) => cell.textContent);
  assert.equal(stats()[stats().indexOf("Mean fitness per map") + 1], "380.0");
  livePlay.select(497);
  livePlay.render(act);
  assert.equal($("#liveGeneration").value, 497);
  assert.equal(stats()[stats().indexOf("Mean fitness per map") + 1], "166.0");
  act.live_play.top_generations = [417];
  livePlay.render(act);
  assert.equal($("#liveGeneration").value, "");
  assert.equal($("#liveLaunch").disabled, true);
  assert.match($("#liveStatus").textContent, /left the top ten/);
  await livePlay.launch();
  assert.deepEqual(requests, []);
  act.run_id++;
  livePlay.render(act);
  assert.equal($("#liveGeneration").value, 417);
  assert.equal($("#liveLaunch").disabled, false);
});

test("Selective Live Play shows qualification averages separately from training", () => {
  const { $, livePlay, act } = fixture();
  act.selective = true;
  act.history[1].qualification = { fitness: 45000, clears: 2, maps: 20 };
  act.history[2].qualification = { fitness: 42000, clears: 4, maps: 20 };
  livePlay.render(act);
  assert.match($("#liveBoardNote").textContent, /20 qualification maps/);
  const row = $("#liveRanks").children[0];
  assert.equal(row.children[3].textContent, "0.10");
  assert.equal(row.children[4].textContent, "225.0");
  const stats = $("#liveStats").children.map((cell) => cell.textContent);
  assert.equal(stats[stats.indexOf("Qualification fitness/map") + 1], "225.0");
  assert.equal(stats[stats.indexOf("Training fitness/map") + 1], "380.0");
});

test("Live Play sends only the selected IDs once and waits for a fresh poll after rejection", async () => {
  const { $, livePlay, act, requests, simulator } = fixture(409);
  livePlay.select(417);
  await Promise.all([livePlay.launch(), livePlay.launch()]);
  assert.deepEqual(requests, [["/api/live/play", "POST", { run_id: 45, generation: 417, network: 35 }]]);
  livePlay.render(act);
  assert.equal($("#liveLaunch").disabled, true);
  simulator.data = { act, busy: false };
  livePlay.render(act);
  assert.match($("#liveStatus").textContent, /unavailable/);
  assert.equal($("#liveLaunch").disabled, false);
});

test("An alternative model stays selected through launch and the game-open poll", async () => {
  const { $, livePlay, act, requests, simulator } = fixture();
  livePlay.render(act);
  livePlay.select(497);
  await livePlay.launch();
  assert.deepEqual(requests, [["/api/live/play", "POST", { run_id: 45, generation: 497, network: 13 }]]);
  simulator.data = { act, busy: false };
  act.live_play.game_open = true;
  livePlay.render(act);
  assert.equal($("#liveGeneration").value, 497);
  assert.equal($("#liveLaunch").disabled, true);
  assert.match($("#liveStatus").textContent, /open game/);
  act.live_play.error = "Companion stopped.";
  livePlay.render(act);
  assert.equal($("#liveStatus").textContent, "Companion stopped.");
});

test("Remote, offline, busy, open, launching and empty states never launch", async () => {
  for (const state of [{ local: false }, { game_open: true }, { launching: true }, { top_generations: [] },
    { busy: true }, { offline: true }]) {
    const { $, livePlay, act, simulator, requests } = fixture();
    simulator.data.busy = state.busy;
    $("#problem").hidden = !state.offline;
    Object.assign(act.live_play, state);
    livePlay.render(act);
    assert.equal($("#liveLaunch").disabled, true);
    await livePlay.launch();
    assert.deepEqual(requests, []);
  }
});

test("Pruned champions keep history but lose the frozen test controls", () => {
  const { $, campaignPanel, act } = fixture();
  campaignPanel(act, act.history[0]);
  assert.equal($("#testChampion").disabled, true);
  assert.equal($("#campaign .actions").hidden, true);
  campaignPanel(act, act.history[1]);
  assert.equal($("#testChampion").disabled, false);
  assert.equal($("#campaign .actions").hidden, false);
});
