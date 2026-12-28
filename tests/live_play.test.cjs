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
      return this.children.find((cell) => cell.children.length).children[0];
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

function savedPpo() {
  return {
    run_id: 91, update: 50, action: true, interval: 25, games_per_update: 40, blocked: false,
    history: Array.from({ length: 50 }, (_, i) => ({ update: i + 1, games: 40, action: true })),
    assessments: [
      { update: 25, valid: 50, wins: 38, bosses: 45, floor: 15.4, kills: 17, invalid: 0 },
      { update: 50, valid: 49, wins: 23, bosses: 43, floor: 15, kills: 16, invalid: 1 },
    ],
  };
}

test("Live Play defaults to the latest PPO actor even when an older actor won more", async () => {
  const { $, livePlay, act, simulator, requests } = fixture();
  simulator.data.ppo = savedPpo();
  livePlay.render(act);
  assert.equal($("#livePpo").ariaPressed, "true");
  assert.equal($("#liveModel").textContent, "PPO update 50");
  assert.equal($("#liveGeneration").value, 50);
  assert.deepEqual($("#liveGeneration").children.map((option) => option.value), [50, 25]);
  assert.equal($("#liveRank").textContent, "Latest");
  assert.match($("#liveBoardNote").textContent, /Act 1/);
  assert.ok($("#liveStats").children.some((node) => node.textContent === "23 / 49"));
  assert.equal($("#liveRanks").children[0].querySelector("button").ariaPressed, "true");
  await Promise.all([livePlay.launch(), livePlay.launch()]);
  assert.deepEqual(requests, [["/api/live/play", "POST", { run_id: 91, update: 50 }]]);
});

test("Live Play distinguishes V10 and V8 actors without changing the checkpoint request", async () => {
  for (const objective of ["v10", "slow", "v9"]) {
    const { $, livePlay, act, simulator, requests } = fixture();
    simulator.data.ppo = { ...savedPpo(), [objective]: true };
    livePlay.render(act);
    const actor = objective === "v10" ? "V10" : "V8";
    assert.equal($("#livePpo").textContent, "PPO " + actor);
    assert.ok($("#liveBoardTitle").textContent.includes(actor));
    livePlay.select(25);
    await livePlay.launch();
    assert.deepEqual(requests, [["/api/live/play", "POST", { run_id: 91, update: 25 }]]);
  }
});

test("PPO snapshots stay selected across polls, including with no campaign champions", async () => {
  const { $, livePlay, act, simulator, requests } = fixture();
  act.live_play.top_generations = [];
  simulator.data.ppo = savedPpo();
  livePlay.render(act);
  livePlay.select(25);
  simulator.data.ppo.update = 51;
  simulator.data.ppo.history.push({ update: 51, games: 40, action: true });
  livePlay.render(act);
  assert.equal($("#liveGeneration").value, 25);
  assert.deepEqual($("#liveGeneration").children.map((option) => option.value), [51, 50, 25]);
  assert.equal($("#liveModels").hidden, false);
  await livePlay.launch();
  assert.deepEqual(requests, [["/api/live/play", "POST", { run_id: 91, update: 25 }]]);
});

test("Live Play only offers saved V8 updates, including across the first upgrade", async () => {
  const { $, livePlay, act, simulator, requests } = fixture();
  const learner = simulator.data.ppo = savedPpo();
  learner.action = false;
  for (const row of learner.history) delete row.action;
  livePlay.render(act);
  assert.equal($("#livePpo").ariaPressed, "true");
  assert.match($("#liveEmpty").textContent, /V8/);
  assert.equal($("#liveLaunch").disabled, true);
  learner.action = true;
  livePlay.render(act);
  assert.equal($("#liveLaunch").disabled, true);
  learner.history.push({ update: 51, games: 40, action: true });
  learner.update++;
  livePlay.render(act);
  assert.deepEqual($("#liveGeneration").children.map((o) => o.value), [51]);
  assert.equal($("#liveGeneration").value, 51);
  livePlay.select(50);
  await livePlay.launch();
  assert.deepEqual(requests, []);
});

test("The source switch keeps PPO updates separate from campaign generations", async () => {
  const { $, livePlay, act, simulator, requests } = fixture();
  simulator.data.ppo = savedPpo();
  livePlay.render(act);
  livePlay.switchSource("campaign");
  assert.equal($("#liveModel").textContent, "Model #35");
  assert.equal($("#liveBoardTitle").textContent, "Top champions");
  assert.equal($("#liveCampaign").ariaPressed, "true");
  await livePlay.launch();
  assert.deepEqual(requests, [["/api/live/play", "POST", { run_id: 45, generation: 417, network: 35 }]]);
  simulator.data = { ...simulator.data };
  livePlay.switchSource("ppo");
  assert.equal($("#liveGeneration").value, 50);
});

test("An unassessed latest PPO actor can launch but an expired selection cannot", async () => {
  const { $, livePlay, act, simulator, requests } = fixture();
  const ppo = simulator.data.ppo = savedPpo();
  ppo.update = 51;
  ppo.history.push({ update: 51, games: 40, action: true });
  livePlay.render(act);
  assert.equal($("#liveGeneration").value, 51);
  assert.equal($("#liveLaunch").disabled, false);
  assert.ok(!$("#liveStats").children.some((node) => node.textContent === "23 / 49"));
  ppo.update = 52;
  ppo.history.push({ update: 52, games: 40, action: true });
  await livePlay.launch();
  livePlay.render(act);
  assert.equal($("#liveLaunch").disabled, true);
  assert.equal($("#liveGeneration").value, "");
  livePlay.select(52);
  await livePlay.launch();
  assert.deepEqual(requests, [["/api/live/play", "POST", { run_id: 91, update: 52 }]]);
});

test("PPO respects stale run, blocked, remote, offline, busy and open-game guards", async () => {
  for (const state of ["stale", "blocked", "remote", "offline", "busy", "game_open", "launching"]) {
    const { $, livePlay, act, simulator, requests } = fixture();
    const ppo = simulator.data.ppo = savedPpo();
    livePlay.render(act);
    if (state === "stale") ppo.run_id++;
    else if (state === "blocked") ppo.blocked = true;
    else if (state === "remote") act.live_play.local = false;
    else if (state === "offline") $("#problem").hidden = false;
    else if (state === "busy") simulator.data.busy = true;
    else act.live_play[state] = true;
    if (state !== "stale") livePlay.render(act);
    await livePlay.launch();
    assert.deepEqual(requests, [], state);
  }
});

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
