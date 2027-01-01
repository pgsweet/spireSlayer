const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(require.resolve("../src/web/benchmark.js"), "utf8");

function fixture(state = {}, response = { ok: true }, get) {
  const element = () => ({
    dataset: {}, style: {}, classList: { toggle() {} },
    setAttribute(key, value) { this[key] = String(value); },
    removeAttribute(key) { delete this[key]; },
    append(...children) { this.children = children; },
    replaceChildren(...children) { this.children = children; },
    showModal() { this.open = true; },
    close() { this.open = false; },
    get valueAsNumber() { return Number(this.value); },
    get validity() { return { valid: Number.isInteger(this.valueAsNumber) && this.value > 0 && this.value <= this.max }; },
  });
  const elements = new Map();
  const $ = (selector) => {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  };
  $("#problem").hidden = true;
  let ready;
  const requests = [];
  const { simulator, actView } = vm.runInNewContext(source + "\n({ simulator, actView })", {
    document: {
      addEventListener(event, callback) { if (event === "DOMContentLoaded") ready = callback; },
      createElement: element, querySelectorAll: () => [],
    },
    $, get, show(selector, visible) { $(selector).hidden = !visible; },
    pct: (n) => (100 * n).toFixed(1) + "%",
    fmt: (n) => Number(n).toLocaleString("en-US"),
    title: (s) => s[0].toUpperCase() + s.slice(1),
    icon: () => "", refresh() {}, MutationObserver: class { observe() {} },
    async fetch(url, { method, body }) { requests.push([method, url, JSON.parse(body)]); return response; },
  });
  ready();
  simulator.data = {
    busy: false, act: { run_id: 1, generation: 3, limit: 1000 },
    ppo: { run_id: 0, update: 0, target: 0, limit: 2500, interval: 25, games_per_update: 40,
      extended: false, relic_bonus: false, campaign_interval: 100, campaign_assessments: [],
      attention: false, context: false, combat: false, action: false,
      status: "ready", cancelling: false, blocked: false, history: [], assessments: [], ...state },
  };
  actView.render = () => {};
  $("#ppoMode").onclick();
  const submit = () => $("#trainingLaunch form").onsubmit({ preventDefault() {} });
  return { $, simulator, requests, submit };
}

test("PPO starts from a dedicated dialog and posts only PPO options", async () => {
  const { $, simulator, requests, submit } = fixture();
  assert.equal($("#ppoTraining").hidden, false);
  assert.equal($("#actTraining").hidden, true);
  assert.equal($("#twoFights").hidden, true);
  assert.equal($("#ppoMode").ariaPressed, "true");
  assert.equal($("#ppoResults").hidden, true);
  simulator.selected = 4;
  simulator.generation = "7";
  assert.equal(simulator.url(), "/api/benchmarks");
  $("#startPpo").onclick();
  assert.equal($("#trainingUnit").textContent, "Updates");
  assert.equal($("#campaignSettings").hidden, true);
  assert.equal($("#ppoSettings").hidden, false);
  assert.match($("#trainingLaunchTitle").textContent, /New V8/);
  assert.equal($("#trainingGenerations").valueAsNumber, 100);
  assert.match($("#trainingPreview").textContent, /4,000 .*200 /);
  await submit();
  assert.deepEqual(requests, [["POST", "/api/ppo-training", { update: 0, run_id: 0, fresh: true, updates: 100,
    extended: true, relic_bonus: false, action: true }]]);
  assert.equal($("#startPpo").disabled, true);
  assert.equal($("#trainingLaunch").open, false);
});

function extendedRun(extra = {}) {
  const update = extra.update ?? 500;
  return { update, run_id: 9, status: "completed", extended: true, relic_bonus: false, campaign_interval: 100,
    attention: true, context: true, combat: true, action: true,
    history: [{ update, fitness: 200, games: 40, floor: 12, bosses: 33, clears: 28, act3: 3, victories: 1,
      action: extra.action ?? true, combat: extra.combat ?? true,
      decisions: 6000, steps: 9000, retries: 0, entropy: 0.6, kl: 0.001, policy_loss: -0.02, value_loss: 0.1,
      extended: true, relic_bonus: false, pickups: 80, curriculum: 8, relic_offered: 97, relic_skipped: 5 }],
    assessments: [{ update, valid: 50, invalid: 0, wins: 35, bosses: 45, floor: 15, kills: 18 }],
    campaign_assessments: [], ...extra };
}

test("The V8 launcher keeps older model choices out and offers V9 as an unchecked experiment", () => {
  const html = readFileSync(require.resolve("../src/web/index.html"), "utf8");
  const settings = html.match(/<fieldset id="ppoSettings"[\s\S]*?<\/fieldset>/)[0];
  assert.doesNotMatch(settings, /ppo(Attention|Context|Combat|Action)|V[4-7]/);
  assert.deepEqual([...settings.matchAll(/<input.*?id="(.*?)"/g)].map((m) => m[1]),
    ["ppoV9", "ppoExtended", "ppoRelicBonus"]);
  assert.match(settings, /<input type="checkbox" id="ppoV9" \/>Experimental V9 training/);
});

test("Warm start copies only the policy into a new mixed run", async () => {
  const { $, requests, submit } = fixture(extendedRun({ mixed: false, turn: false, relic_bonus: true }));
  assert.equal($("#warmPpo").hidden, false);
  assert.equal($("#warmPpo").disabled, false);
  assert.match($("#ppoLaunchNote").textContent, /Warm start.*Continue.*original/i);
  $("#warmPpo").onclick();
  assert.match($("#trainingLaunchTitle").textContent, /Warm start/);
  assert.match($("#trainingSummary").textContent, /500.*optimizer.*first save/i);
  assert.equal($("#trainingGenerations").max, 2500);
  assert.equal($("#ppoEnvironment").value, "mixed");
  assert.equal($("#ppoEnvironment").disabled, true);
  assert.equal($("#ppoExtended").disabled, true);
  assert.equal($("#ppoRelicBonus").disabled, true);
  assert.equal($("#ppoRelicBonus").checked, false);
  assert.match($("#ppoEnvironmentNote").textContent, /20 Overgrowth.*20 Underdocks/);
  assert.match($("#trainingPreview").textContent, /4,000 training games.*100 full campaign/);
  await submit();
  assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: true, updates: 100,
    extended: true, relic_bonus: false, action: true, attention: true, mixed: true, warm: true });
  assert.equal($("#warmPpo").disabled, true);
});

test("Fresh V8 defaults to returning players with a separate original environment option", async () => {
  for (const original of [false, true]) {
    const { $, requests, submit } = fixture({ mixed: false });
    assert.equal($("#warmPpo").hidden, true);
    $("#startPpo").onclick();
    assert.equal($("#ppoEnvironment").disabled, false);
    assert.equal($("#ppoEnvironment").value, "mixed");
    if (original) {
      $("#ppoEnvironment").value = "original";
      $("#ppoEnvironment").onchange();
      assert.equal($("#ppoExtended").disabled, false);
      assert.equal($("#ppoRelicBonus").disabled, false);
      assert.match($("#ppoEnvironmentNote").textContent, /introductory/);
    }
    await submit();
    assert.deepEqual(requests[0][2], { update: 0, run_id: 0, fresh: true, updates: 100,
      extended: true, relic_bonus: false, action: true, ...(original ? {} : { mixed: true, attention: true }) });
  }
});

test("Continue locks the saved environment and never posts warm or mixed flags", async () => {
  for (const mixed of [true, false]) {
    const { $, requests, submit } = fixture(extendedRun({ mixed }));
    $("#startPpo").onclick();
    assert.equal($("#ppoEnvironment").disabled, true);
    assert.equal($("#ppoEnvironment").value, mixed ? "mixed" : "original");
    assert.equal($("#ppoExtended").disabled, mixed);
    assert.equal($("#ppoRelicBonus").disabled, mixed);
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: false, updates: 100,
      extended: true, relic_bonus: false });
  }
});

test("Warm start is limited to idle expanded original V8 and stale previews cannot post", async () => {
  for (const state of [{ mixed: true }, { action: false }, { extended: false }, { mixed: undefined },
    { blocked: true }, { status: "running" }]) {
    const { $ } = fixture(extendedRun({ mixed: false, ...state }));
    assert.equal($("#warmPpo").hidden, true);
    $("#warmPpo").onclick();
    assert.ok(!$("#trainingLaunch").open);
  }
  const { $, simulator, submit, requests } = fixture(extendedRun({ mixed: false }));
  simulator.data.busy = true;
  simulator.render();
  assert.equal($("#warmPpo").disabled, true);
  simulator.data.busy = false;
  simulator.render();
  $("#warmPpo").onclick();
  simulator.data.ppo = { ...simulator.data.ppo, mixed: undefined };
  await submit();
  assert.equal(requests.length, 0);
  assert.match($("#trainingNotice").textContent, /checkpoint changed/);
});

test("V9 is optional for new mixed runs and the original environment still starts V8", async () => {
  for (const original of [false, true]) {
    const { $, requests, submit } = fixture({ mixed: false, v9: false });
    $("#startPpo").onclick();
    assert.match($("#trainingLaunchTitle").textContent, /New V8/);
    assert.equal($("#ppoV9Label").hidden, false);
    $("#ppoV9").checked = true;
    $("#ppoV9").onchange();
    assert.match($("#trainingLaunchTitle").textContent, /New V9/);
    assert.match($("#trainingSummary").textContent, /V8.*Live Play/);
    assert.match($("#ppoEnvironmentNote").textContent, /chosen action.*exploration.*drift/i);
    assert.equal($("#ppoFromLabel").hidden, true);
    if (original) {
      $("#ppoEnvironment").value = "original";
      $("#ppoEnvironment").onchange();
      assert.equal($("#ppoV9Label").hidden, true);
      assert.match($("#trainingLaunchTitle").textContent, /New V8/);
      assert.doesNotMatch($("#trainingSummary").textContent, /V9/);
    }
    await submit();
    assert.deepEqual(requests[0][2], { update: 0, run_id: 0, fresh: true, updates: 100,
      extended: true, relic_bonus: false, action: true, ...(original ? {} : { mixed: true, attention: true, v9: true }) });
  }
});

function retainedRun(extra = {}) {
  const t = extendedRun({ mixed: true, v9: false, update: 101, ...extra });
  const row = t.history[0], assessment = t.assessments[0];
  t.history = [25, 50, 75, 100, 101].map((update) => ({ ...row, update, action: update !== 25 }));
  t.assessments = [25, 50, 100].map((update) => ({ ...assessment, update }));
  return t;
}

test("V9 warm start offers only the latest and retained compatible checkpoints from the active run", async () => {
  for (const state of [{ mixed: false }, { mixed: true }, { mixed: true, v9: true }]) {
    for (const from of [101, 50]) {
      const { $, requests, submit } = fixture(retainedRun(state));
      assert.equal($("#warmPpo").hidden, false);
      assert.match($("#ppoLaunchNote").textContent, /Warm start.*V9/);
      $("#warmPpo").onclick();
      assert.equal($("#ppoV9").checked, !!state.v9);
      $("#ppoV9").checked = true;
      $("#ppoV9").onchange();
      assert.match($("#trainingLaunchTitle").textContent, /Warm start V9/);
      assert.equal($("#ppoFromLabel").hidden, false);
      assert.equal($("#ppoEnvironment").disabled, true);
      const select = $("#ppoFrom");
      assert.equal(Number(select.value), 101);
      assert.deepEqual(select.children.map((item) => Number(item.value)), [101, 100, 50]);
      assert.match(select.children[0].textContent, /Latest/);
      if (from !== 101) {
        select.value = String(from);
        select.onchange();
        assert.match($("#trainingSummary").textContent, /update 50.*optimizer.*first save/i);
      }
      await submit();
      assert.deepEqual(requests[0][2], { update: 101, run_id: 9, fresh: true, updates: 100,
        extended: true, relic_bonus: false, action: true, attention: true, mixed: true, warm: true, v9: true,
        ...(from === 101 ? {} : { from_update: from }) });
    }
  }
});

test("A mixed V8 run at its update limit can warm start V9 with a fresh budget", async () => {
  const { $, requests, submit } = fixture(extendedRun({ mixed: true, v9: false, update: 2500 }));
  assert.equal($("#warmPpo").disabled, false);
  $("#warmPpo").onclick();
  $("#ppoV9").checked = true;
  $("#ppoV9").onchange();
  assert.equal($("#trainingGenerations").max, 2500);
  assert.equal(Number($("#ppoFrom").value), 2500);
  assert.match($("#trainingSummary").textContent, /update 2,500.*start at update 1/);
  await submit();
  assert.equal(requests[0][2].v9, true);
  assert.equal(requests[0][2].warm, true);
  assert.equal(requests[0][2].from_update, undefined);
});

test("An earlier mixed checkpoint also supports a V8 control without opting into V9", async () => {
  const { $, requests, submit } = fixture(retainedRun());
  $("#warmPpo").onclick();
  $("#ppoFrom").value = "50";
  $("#ppoFrom").onchange();
  assert.match($("#trainingLaunchTitle").textContent, /Warm start V8/);
  assert.match($("#trainingSummary").textContent, /update 50/);
  await submit();
  assert.equal(requests[0][2].v9, false);
  assert.equal(requests[0][2].from_update, 50);
});

test("Continue retains V8 or V9 and drops any earlier warm selection", async () => {
  for (const v9 of [false, true]) {
    const { $, requests, submit } = fixture(retainedRun({ v9 }));
    if (v9) {
      assert.match($("#ppoConfig").textContent, /V9 training.*V8.*Live Play/);
      assert.match($("#ppoScope").textContent, /V9/);
    }
    $("#warmPpo").onclick();
    $("#ppoFrom").value = "50";
    $("#trainingLaunch").close();
    $("#startPpo").onclick();
    assert.equal($("#ppoFromLabel").hidden, true);
    assert.equal($("#ppoV9Label").hidden, true);
    assert.match($("#trainingLaunchTitle").textContent, v9 ? /Continue V9/ : /Continue V8/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 101, run_id: 9, fresh: false, updates: 100,
      extended: true, relic_bonus: false });
  }
});

test("V9 source selection and capability changes cannot bypass busy or stale launch checks", async () => {
  for (const change of ["busy", "unknown", "removed", "stale"]) {
    const { $, simulator, requests, submit } = fixture(retainedRun());
    $("#warmPpo").onclick();
    $("#ppoFrom").value = change === "unknown" ? "75" : "50";
    if (change === "busy") simulator.data.busy = true;
    if (change === "removed") simulator.data.ppo.history = simulator.data.ppo.history.filter((h) => h.update !== 50);
    if (change === "stale") simulator.data.ppo = { ...simulator.data.ppo, v9: undefined };
    await submit();
    assert.equal(requests.length, 0);
    assert.equal($("#confirmTraining").disabled, true);
  }
});

function mixedRun(extra = {}) {
  return extendedRun({ mixed: true, v9: false, v10: false, slow: false, learning_rate: 0.0001,
    replay_targets_per_update: 8, ...extra });
}

test("A new mixed learner defaults to V8 and only offers V10 with returning players", async () => {
  const html = readFileSync(require.resolve("../src/web/index.html"), "utf8");
  const choices = html.match(/<select id="ppoObjective"[\s\S]*?<\/select>/)[0];
  assert.deepEqual([...choices.matchAll(/<option value="(.*?)"/g)].map((m) => m[1]),
    ["v8", "slow", "v9", "v10", "weighted", "focused", "tactical", "coverage", "forecast", "boss_replay", "balanced_replay"]);
  assert.match(choices, /<option value="boss_replay" disabled hidden>V10 · Boss replay<\/option>/);
  assert.match(choices, /<option value="forecast" disabled hidden>V10 · Forecast replay<\/option>/);
  assert.match(choices, /<option value="tactical" disabled hidden>V10 · Tactical replay<\/option>/);
  assert.match(choices, /<option value="coverage" disabled hidden>V10 · Coverage replay<\/option>/);
  for (const original of [false, true]) {
    const { $, requests, submit } = fixture(mixedRun({ v10: true }));
    $("#newPpo").onclick();
    assert.equal($("#ppoObjective").value, "v8");
    assert.equal($("#ppoObjectiveLabel").hidden, false);
    assert.equal($("#ppoObjective").disabled, false);
    assert.equal($("#ppoObjective option[value=weighted]").hidden, true);
    assert.equal($("#ppoObjective option[value=focused]").hidden, true);
    assert.equal($("#ppoObjective option[value=tactical]").hidden, true);
    assert.equal($("#ppoObjective option[value=coverage]").hidden, true);
    assert.equal($("#ppoObjective option[value=forecast]").hidden, true);
    assert.equal($("#ppoObjective option[value=boss_replay]").hidden, true);
    assert.equal($("#ppoV9Label").hidden, true);
    $("#ppoObjective").value = "v10";
    $("#ppoObjective").onchange();
    assert.match($("#trainingLaunchTitle").textContent, /New V10/);
    assert.match($("#ppoObjectiveNote").textContent, /0\.00003.*numeric.*replay/i);
    assert.match($("#trainingPreview").textContent, /4,000 training games.*up to 800 targeted replays.*200 Act 1/);
    assert.doesNotMatch($("#ppoEnvironmentNote").textContent, /no targeted/i);
    if (original) {
      $("#ppoEnvironment").value = "original";
      $("#ppoEnvironment").onchange();
      assert.equal($("#ppoObjectiveLabel").hidden, true);
      assert.equal($("#ppoObjectiveNote").hidden, true);
      assert.match($("#trainingLaunchTitle").textContent, /New V8/);
      assert.doesNotMatch($("#trainingPreview").textContent, /replay/);
    }
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: true, updates: 100,
      extended: true, relic_bonus: false, action: true, ...(original ? {} : { mixed: true, attention: true, v10: true }) });
  }
});

test("Warm start preserves the selected V8 update and sends exactly one training objective", async () => {
  for (const [mode, version, rate, flag] of [
    ["v8", "V8", "0.0001", { v9: false }], ["slow", "V8", "0.00003", { slow: true }],
    ["v9", "V9", "0.00006", { v9: true }], ["v10", "V10", "0.00003", { v10: true }],
    ["weighted", "V10", "0.00003", { weighted: true }],
    ["focused", "V10", "0.00003", { focused: true }],
    ["tactical", "V10", "0.00003", { tactical: true }],
    ["coverage", "V10", "0.00003", { coverage: true }],
    ["forecast", "V10", "0.00003", { forecast: true }],
  ]) {
    const run = mixedRun({ update: 2500, weighted: false, focused: false, tactical: false,
      tactical_targets_per_update: 12, coverage: false, coverage_targets_per_update: 12, generalization_interval: 100,
      forecast: false, forecast_targets_per_update: 12 });
    run.history.unshift({ ...run.history[0], update: 500 });
    run.assessments.unshift({ ...run.assessments[0], update: 500 });
    const { $, requests, submit } = fixture(run);
    assert.match($("#ppoLaunchNote").textContent, /Warm start.*V10/);
    $("#warmPpo").onclick();
    assert.equal($("#ppoObjective").value, "v8");
    $("#ppoFrom").value = "500";
    $("#ppoFrom").onchange();
    $("#ppoObjective").value = mode;
    $("#ppoObjective").onchange();
    assert.equal($("#trainingLaunchTitle").textContent, "Warm start " + version);
    assert.match($("#trainingSummary").textContent, /update 500.*optimizer.*first save/);
    assert.ok($("#ppoObjectiveNote").textContent.includes(rate));
    assert.equal($("#trainingPreview").textContent.includes("targeted replays"), version === "V10");
    assert.equal($("#trainingPreview").textContent.includes("100 rotating map tests"), version === "V10");
    await submit();
    assert.deepEqual(requests[0][2], { update: 2500, run_id: 9, fresh: true, updates: 100, attention: true,
      extended: true, relic_bonus: false, action: true, mixed: true, warm: true, from_update: 500, ...flag });
  }
});

test("V10 warm starts stay on V10 and a changed learner blocks submission", async () => {
  for (const change of [null, { slow: undefined }, { v10: false }, { learning_rate: 0.0001 }, { replay_targets_per_update: 4 }]) {
    const { $, simulator, requests, submit } = fixture(mixedRun({ v10: true, learning_rate: 0.00003 }));
    $("#warmPpo").onclick();
    assert.equal($("#ppoObjective").value, "v10");
    assert.equal($("#ppoObjective").disabled, true);
    if (change) simulator.data.ppo = { ...simulator.data.ppo, ...change };
    await submit();
    if (change) {
      assert.equal(requests.length, 0);
      assert.match($("#trainingNotice").textContent, /checkpoint changed/);
    } else assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: true, updates: 100, attention: true,
      extended: true, relic_bonus: false, action: true, mixed: true, warm: true, v10: true });
  }
});

test("V10 warm starts default to the saved objective and only offer both V10 choices", async () => {
  for (const weighted of [false, true]) {
    const run = mixedRun({ v10: true, weighted, update: 100, learning_rate: 0.00003 });
    const { $, requests, submit } = fixture(run);
    assert.match($("#ppoLaunchNote").textContent, /V10.*Weighted replay/);
    $("#warmPpo").onclick();
    assert.equal(Number($("#ppoFrom").value), 100);
    assert.equal($("#ppoObjective").disabled, false);
    assert.equal($("#ppoObjective").value, weighted ? "weighted" : "v10");
    for (const mode of ["v8", "slow", "v9", "v10", "weighted"]) {
      const option = $("#ppoObjective option[value=" + mode + "]");
      const hidden = !["v10", "weighted"].includes(mode);
      assert.equal(option.hidden, hidden);
      assert.equal(option.disabled, hidden);
    }
    const selected = weighted ? "v10" : "weighted";
    $("#ppoObjective").value = selected;
    $("#ppoObjective").onchange();
    assert.equal($("#trainingGenerations").valueAsNumber, 100);
    assert.match($("#trainingPreview").textContent, /up to 800 targeted replays/);
    if (!weighted) assert.match($("#ppoObjectiveNote").textContent, /0\.00003.*unexpected wins/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 100, run_id: 9, fresh: true, updates: 100, attention: true,
      extended: true, relic_bonus: false, action: true, mixed: true, warm: true, [selected]: true });
  }
});

test("Weighted replay launch rejects incompatible, unavailable and stale modes", async () => {
  for (const change of ["downgrade", "removed", "stale", "unsupported"]) {
    const run = mixedRun({ v10: true, weighted: change === "unsupported" ? undefined : false, update: 100 });
    const { $, simulator, requests, submit } = fixture(run);
    $("#warmPpo").onclick();
    $("#ppoObjective").value = change === "downgrade" ? "slow" : "weighted";
    $("#ppoObjective").onchange();
    if (change === "removed" || change === "stale")
      simulator.data.ppo = { ...simulator.data.ppo, weighted: change === "stale" ? true : undefined };
    await submit();
    assert.equal(requests.length, 0);
    assert.equal($("#confirmTraining").disabled, true);
  }
});

test("Changing launch type clears incompatible options and starts fresh weighted replay only by request", async () => {
  const { $, requests, submit } = fixture(mixedRun({ update: 100, v10: true, weighted: true }));
  $("#warmPpo").onclick();
  $("#trainingLaunch").close();
  $("#newPpo").onclick();
  assert.equal($("#ppoObjective").value, "v8");
  for (const mode of ["v8", "slow", "v9", "v10", "weighted"]) {
    assert.equal($("#ppoObjective option[value=" + mode + "]").disabled, false);
  }
  $("#ppoObjective").value = "weighted";
  $("#ppoObjective").onchange();
  await submit();
  assert.deepEqual(requests[0][2], { update: 100, run_id: 9, fresh: true, updates: 100, attention: true,
    extended: true, relic_bonus: false, action: true, mixed: true, weighted: true });
});

test("Focused replay uses only the selected flag on fresh and warm mixed runs", async () => {
  for (const warm of [true, false]) {
    const { $, requests, submit } = fixture(mixedRun({ v10: true, weighted: true, focused: false,
      generalization_interval: 100, generalization: [] }));
    $(warm ? "#warmPpo" : "#newPpo").onclick();
    assert.equal($("#ppoObjective").value, warm ? "weighted" : "v8");
    assert.equal($("#ppoObjective option[value=focused]").hidden, false);
    assert.equal($("#ppoObjective option[value=v8]").hidden, warm);
    $("#ppoObjective").value = "focused";
    $("#ppoObjective").onchange();
    $("#trainingGenerations").value = 245;
    $("#trainingGenerations").oninput();
    assert.match($("#ppoObjectiveNote").textContent, /0\.00003.*verified.*numeric attention/i);
    assert.match($("#trainingPreview").textContent, /1,960 targeted replays.*450 Act 1.*200 full campaign.*200 rotating map/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: true, updates: 245, attention: true,
      extended: true, relic_bonus: false, action: true, mixed: true, ...(warm ? { warm: true } : {}), focused: true });
  }
});

test("Focused replay rejects an unsupported option and stale controls", async () => {
  for (const change of [null, { focused: true }, { focused: undefined }, { generalization_interval: 200 }]) {
    const { $, simulator, requests, submit } = fixture(mixedRun({ v10: true, weighted: false,
      focused: change ? false : undefined, generalization_interval: 100 }));
    $("#warmPpo").onclick();
    $("#ppoObjective").value = "focused";
    $("#ppoObjective").onchange();
    if (change) simulator.data.ppo = { ...simulator.data.ppo, ...change };
    await submit();
    assert.equal(requests.length, 0);
    assert.equal($("#confirmTraining").disabled, true);
  }
});

test("Tactical replay is opt-in and previews its own budget for both launch types", async () => {
  for (const warm of [true, false]) {
    const { $, requests, submit } = fixture(mixedRun({ update: 2000, v10: true, focused: true, tactical: false,
      tactical_targets_per_update: 12, generalization_interval: 100 }));
    $(warm ? "#warmPpo" : "#newPpo").onclick();
    assert.equal($("#ppoObjective").value, warm ? "focused" : "v8");
    assert.equal($("#ppoObjective option[value=tactical]").hidden, false);
    assert.equal($("#ppoObjective option[value=tactical]").disabled, false);
    assert.equal($("#ppoObjective option[value=v8]").hidden, warm);
    $("#ppoObjective").value = "focused";
    $("#ppoObjective").onchange();
    assert.match($("#trainingPreview").textContent, /up to 800 targeted replays/);
    $("#ppoObjective").value = "tactical";
    $("#ppoObjective").onchange();
    assert.match($("#ppoObjectiveNote").textContent, /0\.00003.*combat.*Act 3 boss.*deck/i);
    assert.match($("#trainingPreview").textContent, /4,000 training games.*up to 1,200 targeted replays.*100 rotating map/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 2000, run_id: 9, fresh: true, updates: 100, attention: true,
      extended: true, relic_bonus: false, action: true, mixed: true, ...(warm ? { warm: true } : {}), tactical: true });
  }
});

test("Tactical replay rejects an unsupported option, stale objective or changed budget", async () => {
  for (const change of [null, { tactical: true }, { tactical: undefined }, { tactical_targets_per_update: 10 }]) {
    const { $, simulator, requests, submit } = fixture(mixedRun({ v10: true, focused: true,
      tactical: change ? false : undefined, tactical_targets_per_update: 12 }));
    $("#warmPpo").onclick();
    $("#ppoObjective").value = "tactical";
    $("#ppoObjective").onchange();
    if (change) simulator.data.ppo = { ...simulator.data.ppo, ...change };
    await submit();
    assert.equal(requests.length, 0);
    assert.equal($("#confirmTraining").disabled, true);
  }
});

function coverageRun(extra = {}) {
  return mixedRun({ update: 100, v10: true, tactical: true, coverage: false, coverage_targets_per_update: 12,
    parent_policy: { run_id: 8, update: 2000, actor_sha256: "a".repeat(64) }, ...extra });
}

function overnightRun(extra = {}) {
  return coverageRun({ forecast: false, forecast_targets_per_update: 12,
    campaign_assessments: [{ update: 100, valid: 100, invalid: 0, clears: 70, act3: 30, victories: 1 }], ...extra });
}

test("Overnight preset opens an editable Forecast warm start and waits for confirmation", async () => {
  const html = readFileSync(require.resolve("../src/web/index.html"), "utf8");
  assert.match(html, /id="overnightPpo" aria-haspopup="dialog" hidden disabled/);
  const { $, requests, submit } = fixture(overnightRun());
  assert.equal($("#overnightPpo").hidden, false);
  assert.equal($("#overnightPpo").disabled, false);
  $("#overnightPpo").onclick();
  assert.equal($("#trainingLaunch").open, true);
  assert.equal($("#ppoObjective").value, "forecast");
  assert.equal($("#ppoEnvironment").value, "mixed");
  assert.equal($("#ppoFrom").value, "parent");
  assert.match($("#ppoObjectiveNote").textContent, /0\.00003.*experimental.*turn/i);
  assert.match($("#trainingSummary").textContent, /2,000 of run 8.*optimizer.*first save/);
  assert.equal($("#trainingGenerations").valueAsNumber, 2500);
  assert.equal($("#trainingGenerations").autofocus, false);
  assert.match($("#trainingPreview").textContent, /100,000 training games.*30,000 targeted replays/);
  assert.equal(requests.length, 0);
  $("#trainingGenerations").value = "1500";
  $("#trainingGenerations").oninput();
  assert.match($("#trainingPreview").textContent, /60,000 training games.*18,000 targeted replays/);
  await submit();
  assert.deepEqual(requests[0][2], { update: 100, run_id: 9, fresh: true, updates: 1500, attention: true,
    extended: true, relic_bonus: false, action: true, mixed: true, forecast: true, warm: true, from_parent: true });
});

test("Overnight preset requires a completed supported Tactical run and a stable verified previous policy", async () => {
  const parent = overnightRun().parent_policy;
  for (const state of [{ forecast: undefined }, { tactical: false }, { mixed: false }, { blocked: true },
    { campaign_assessments: [] }, { status: "running" }, { status: "failed" }, { parent_policy: null },
    { parent_policy: { ...parent, actor_sha256: "" } }, { parent_policy: { ...parent, run_id: 9 } }]) {
    const { $, requests } = fixture(overnightRun(state));
    assert.equal($("#overnightPpo").hidden, true);
    $("#overnightPpo").onclick();
    assert.ok(!$("#trainingLaunch").open);
    assert.equal(requests.length, 0);
  }
  for (const change of [{ forecast: true }, { forecast: undefined }, { forecast_targets_per_update: 10 },
    { parent_policy: null }, { parent_policy: { ...parent, actor_sha256: "b".repeat(64) } }, { limit: 500 }]) {
    const { $, simulator, requests, submit } = fixture(overnightRun());
    $("#overnightPpo").onclick();
    assert.equal($("#confirmTraining").disabled, false);
    simulator.data.ppo = { ...simulator.data.ppo, ...change };
    await submit();
    assert.equal($("#confirmTraining").disabled, true);
    assert.equal(requests.length, 0);
  }
});

test("Overnight settings do not leak into a manual warm start or survive switching to an unsupported source", async () => {
  const { $, requests, submit } = fixture(overnightRun({ limit: 1200 }));
  $("#overnightPpo").onclick();
  assert.equal($("#trainingGenerations").valueAsNumber, 1200);
  $("#ppoObjective").value = "tactical";
  $("#ppoObjective").onchange();
  await submit();
  assert.equal(requests.length, 0);
  $("#trainingLaunch").close();
  $("#warmPpo").onclick();
  assert.equal($("#ppoObjective").value, "tactical");
  assert.equal(Number($("#ppoFrom").value), 100);
  assert.equal($("#trainingGenerations").valueAsNumber, 100);
  $("#ppoObjective").value = "forecast";
  $("#ppoObjective").onchange();
  assert.equal($("#ppoFrom").children.at(-1).value, "parent");
  await submit();
  assert.equal(requests[0][2].from_parent, undefined);
  assert.equal(requests[0][2].forecast, true);
});

test("Overnight cannot open or submit while another job is running", async () => {
  const { $, simulator, requests, submit } = fixture(overnightRun());
  simulator.data.busy = true;
  simulator.render();
  assert.equal($("#overnightPpo").disabled, true);
  $("#overnightPpo").onclick();
  assert.ok(!$("#trainingLaunch").open);
  simulator.data.busy = false;
  simulator.render();
  $("#overnightPpo").onclick();
  assert.equal($("#trainingLaunch").open, true);
  simulator.data.busy = true;
  await submit();
  assert.equal($("#confirmTraining").disabled, true);
  assert.equal(requests.length, 0);
});

function forecastRun(extra = {}) {
  return overnightRun({ update: 2500, tactical: false, forecast: true, boss_replay: false,
    boss_replay_targets_per_update: 12, generalization_interval: 100, learning_rate: 0.00003,
    campaign_assessments: [{ update: 2500, valid: 100, invalid: 0, clears: 70, act3: 30, victories: 1 }], ...extra });
}

function bossRun(extra = {}) {
  const t = forecastRun({ run_id: 823134075269537, forecast: false, boss_replay: true,
    balanced_replay: false, balanced_replay_targets_per_update: 12, ...extra });
  t.history.unshift({ ...t.history[0], update: 2400 });
  t.assessments.unshift({ ...t.assessments[0], update: 2400 });
  return t;
}

test("Balanced preset previews the evaluated 2400 actor and only starts on confirmation", async () => {
  const { $, requests, submit } = fixture(bossRun());
  assert.equal($("#overnightPpo").hidden, false);
  assert.match($("#ppoLaunchNote").textContent, /Balanced replay.*2,400/);
  $("#overnightPpo").onclick();
  assert.equal($("#ppoObjective").value, "balanced_replay");
  assert.equal(Number($("#ppoFrom").value), 2400);
  assert.match($("#trainingSummary").textContent, /2,400.*optimizer/);
  assert.match($("#trainingPreview").textContent, /100,000 training games.*30,000 targeted replays.*2,500 rotating/);
  assert.equal(requests.length, 0);
  await submit();
  assert.deepEqual(requests[0][2], { update: 2500, run_id: 823134075269537, fresh: true, updates: 2500,
    attention: true, extended: true, relic_bonus: false, action: true, mixed: true, balanced_replay: true,
    warm: true, from_update: 2400 });
});

test("A pending retained warm start identifies the source while the learner is verified", () => {
  const { $, simulator } = fixture(bossRun({ status: "running", update: 0, target: 2500,
    boss_replay: false, balanced_replay: true, source: { run_id: 8, update: 2400, parent_update: 2500 } }));
  assert.match($("#ppoStage").textContent, /verifying policy 2,400/);
  Object.assign(simulator.data.ppo, { phase: "rollout", done: 2, total: 40 });
  simulator.render();
  assert.match($("#ppoStage").textContent, /Playing campaigns/);
  assert.equal($("#ppoCount").textContent, "2 / 40 games");
});

test("A missing, stale or unrelated source never silently switches the Balanced preset to latest", async () => {
  const stale = bossRun();
  stale.assessments.shift();
  for (const run of [stale, bossRun({ run_id: 99 }), bossRun({ balanced_replay_targets_per_update: 10 }),
    bossRun({ mixed: false }), bossRun({ balanced_replay: undefined }), bossRun({ campaign_assessments: [] })]) {
    const outside = fixture(run);
    assert.equal(outside.$("#overnightPpo").hidden, true);
    const { $, simulator, submit, requests } = fixture(bossRun());
    $("#overnightPpo").onclick();
    simulator.data.ppo = run;
    await submit();
    assert.equal(requests.length, 0);
  }
  const { $, submit, requests } = fixture(bossRun());
  $("#newPpo").onclick();
  assert.equal($("#ppoObjective option[value=balanced_replay]").disabled, true);
  $("#ppoObjective").value = "balanced_replay";
  $("#ppoObjective").onchange();
  await submit();
  assert.equal(requests.length, 0);
});

test("Completed Forecast offers Boss replay overnight from its latest policy without starting it", async () => {
  const { $, requests, submit } = fixture(forecastRun({ parent_policy: null }));
  assert.equal($("#overnightPpo").hidden, false);
  assert.equal($("#overnightPpo").disabled, false);
  assert.match($("#ppoLaunchNote").textContent, /Overnight.*Boss replay.*latest/i);
  $("#overnightPpo").onclick();
  assert.equal($("#trainingLaunch").open, true);
  assert.equal($("#ppoObjective").value, "boss_replay");
  assert.equal($("#ppoObjective option[value=boss_replay]").hidden, false);
  assert.equal($("#ppoEnvironment").value, "mixed");
  assert.equal($("#ppoEnvironment").disabled, true);
  assert.equal(Number($("#ppoFrom").value), 2500);
  assert.match($("#trainingSummary").textContent, /update 2,500\..*optimizer/);
  assert.match($("#ppoObjectiveNote").textContent, /0\.00003.*Forecast.*half.*budget.*Act 3 boss.*later.*fewer card.*rank/i);
  assert.equal($("#trainingGenerations").valueAsNumber, 2500);
  assert.equal($("#trainingGenerations").autofocus, false);
  assert.match($("#trainingPreview").textContent, /100,000 training games.*30,000 targeted replays.*2,500 rotating/);
  assert.equal(requests.length, 0);
  await submit();
  assert.deepEqual(requests[0][2], { update: 2500, run_id: 9, fresh: true, updates: 2500, attention: true,
    extended: true, relic_bonus: false, action: true, mixed: true, boss_replay: true, warm: true });
});

test("Boss replay warm start accepts evaluated policies from this mixed V10 run only", async () => {
  const run = forecastRun();
  run.history.unshift({ ...run.history[0], update: 500 });
  run.assessments.unshift({ ...run.assessments[0], update: 500 });
  const { $, requests, submit } = fixture(run);
  $("#warmPpo").onclick();
  assert.equal($("#ppoObjective").value, "forecast");
  $("#ppoFrom").value = "parent";
  $("#ppoObjective").value = "boss_replay";
  $("#ppoObjective").onchange();
  assert.deepEqual($("#ppoFrom").children.map((o) => o.value), ["", 2500, 500]);
  await submit();
  assert.equal(requests.length, 0);
  for (const source of ["parent", "499"]) {
    $("#ppoFrom").value = source;
    $("#ppoFrom").onchange();
    await submit();
    assert.equal(requests.length, 0);
  }
  $("#ppoFrom").value = "500";
  $("#ppoFrom").onchange();
  await submit();
  assert.deepEqual(requests[0][2], { update: 2500, run_id: 9, fresh: true, updates: 100, attention: true,
    extended: true, relic_bonus: false, action: true, mixed: true, boss_replay: true, warm: true, from_update: 500 });
});

test("Boss replay cannot launch fresh or from unsupported settings, even if selected manually", async () => {
  for (const state of [null, { v10: false, forecast: false }, { mixed: false }, { boss_replay: undefined },
    { boss_replay_targets_per_update: undefined }, { boss_replay_targets_per_update: 10 }]) {
    const { $, requests, submit } = fixture(forecastRun(state));
    $(state ? "#warmPpo" : "#newPpo").onclick();
    assert.equal($("#ppoObjective option[value=boss_replay]").hidden, true);
    assert.equal($("#ppoObjective option[value=boss_replay]").disabled, true);
    $("#ppoObjective").value = "boss_replay";
    $("#ppoObjective").onchange();
    await submit();
    assert.equal(requests.length, 0);
  }
});

test("Boss overnight preset rejects incomplete, stale and unsupported sources", async () => {
  for (const change of [{ update: 2499 }, { campaign_assessments: [] }, { assessments: [] }, { history: [] },
    { mixed: false }, { v10: false }, { blocked: true }, { status: "running" }, { status: "failed" },
    { boss_replay: undefined }, { boss_replay_targets_per_update: 10 }, { forecast: false, boss_replay: true }]) {
    const outside = fixture(forecastRun(change));
    assert.equal(outside.$("#overnightPpo").hidden, true);
    outside.$("#overnightPpo").onclick();
    assert.ok(!outside.$("#trainingLaunch").open);
    const { $, simulator, requests, submit } = fixture(forecastRun());
    $("#overnightPpo").onclick();
    simulator.data.ppo = { ...simulator.data.ppo, ...change };
    await submit();
    assert.equal($("#confirmTraining").disabled, true);
    assert.equal(requests.length, 0);
  }
});

test("Coverage replay previews the selected source and sends only the parent flag on explicit opt-in", async () => {
  for (const choice of ["new", "latest", "parent"]) {
    const { $, requests, submit } = fixture(coverageRun());
    const warm = choice !== "new";
    $(warm ? "#warmPpo" : "#newPpo").onclick();
    const source = $("#ppoFrom");
    assert.equal($("#ppoObjective").value, warm ? "tactical" : "v8");
    if (warm) assert.deepEqual(source.children.map((item) => item.value), [100]);
    assert.equal($("#ppoObjective option[value=coverage]").hidden, false);
    assert.equal($("#ppoObjective option[value=coverage]").disabled, false);
    $("#ppoObjective").value = "coverage";
    $("#ppoObjective").onchange();
    assert.match($("#ppoObjectiveNote").textContent, /0\.00003.*enemy HP.*card.*HP loss.*fight/i);
    assert.match($("#trainingPreview").textContent, /4,000 training games.*up to 1,200 targeted replays/);
    assert.equal($("#ppoFromLabel").hidden, !warm);
    if (warm) {
      assert.equal(Number(source.value), 100);
      assert.deepEqual(source.children.map((item) => item.value), [100, "parent"]);
      assert.match(source.children[1].textContent, /Previous run.*2,000/);
      assert.match($("#trainingSummary").textContent, /update 100\./);
    }
    if (choice === "parent") {
      source.value = "parent";
      source.onchange();
      assert.match($("#trainingSummary").textContent, /update 2,000 of run 8.*optimizer.*first save/);
    }
    assert.equal(requests.length, 0);
    await submit();
    assert.deepEqual(requests[0][2], { update: 100, run_id: 9, fresh: true, updates: 100, attention: true,
      extended: true, relic_bonus: false, action: true, mixed: true, coverage: true,
      ...(warm ? { warm: true } : {}), ...(choice === "parent" ? { from_parent: true } : {}) });
  }
});

test("Coverage replay refuses unavailable or changed source policies and stale settings", async () => {
  const parent = coverageRun().parent_policy;
  for (const change of [{ coverage: true }, { coverage: undefined }, { coverage_targets_per_update: 10 },
    { parent_policy: null }, { parent_policy: { ...parent, run_id: 7 } },
    { parent_policy: { ...parent, update: 1000 } }, { parent_policy: { ...parent, actor_sha256: "b".repeat(64) } }]) {
    const { $, simulator, requests, submit } = fixture(coverageRun());
    $("#warmPpo").onclick();
    $("#ppoObjective").value = "coverage";
    $("#ppoObjective").onchange();
    $("#ppoFrom").value = "parent";
    $("#ppoFrom").onchange();
    assert.equal($("#confirmTraining").disabled, false);
    simulator.data.ppo = { ...simulator.data.ppo, ...change };
    await submit();
    assert.equal($("#confirmTraining").disabled, true);
    assert.equal(requests.length, 0);
  }
  for (const settings of [{ parent_policy: null }, { parent_policy: { ...parent, actor_sha256: "" } },
    { v10: false, tactical: false }, { coverage: undefined }]) {
    const { $, requests, submit } = fixture(coverageRun(settings));
    $("#warmPpo").onclick();
    $("#ppoObjective").value = "coverage";
    $("#ppoObjective").onchange();
    assert.equal($("#ppoFrom").children.some((o) => o.value === "parent"), false);
    $("#ppoFrom").value = "parent";
    $("#ppoFrom").onchange();
    await submit();
    assert.equal(requests.length, 0);
  }
});

test("Leaving Coverage replay requires a new selection if the prior run was chosen", async () => {
  const { $, requests, submit } = fixture(coverageRun());
  $("#warmPpo").onclick();
  $("#ppoObjective").value = "coverage";
  $("#ppoObjective").onchange();
  $("#ppoFrom").value = "parent";
  $("#ppoFrom").onchange();
  assert.equal($("#confirmTraining").disabled, false);
  $("#ppoObjective").value = "tactical";
  $("#ppoObjective").onchange();
  assert.equal($("#ppoFrom").children.some((o) => o.value === "parent"), false);
  await submit();
  assert.equal(requests.length, 0);
  assert.equal($("#confirmTraining").disabled, true);
  $("#ppoFrom").value = "100";
  $("#ppoFrom").onchange();
  await submit();
  assert.equal(requests[0][2].tactical, true);
  assert.equal(requests[0][2].from_parent, undefined);
});

test("Coverage warm starts default to this run and discard the previous source on Continue", async () => {
  const { $, requests, submit } = fixture(coverageRun({ tactical: false, coverage: true }));
  $("#warmPpo").onclick();
  assert.equal($("#ppoObjective").value, "coverage");
  assert.equal(Number($("#ppoFrom").value), 100);
  assert.equal($("#ppoFrom").children.at(-1).value, "parent");
  $("#ppoFrom").value = "parent";
  $("#ppoFrom").onchange();
  $("#trainingLaunch").close();
  $("#startPpo").onclick();
  assert.equal($("#ppoFromLabel").hidden, true);
  assert.match($("#trainingSummary").textContent, /saved policy and optimizer at update 100/);
  await submit();
  assert.deepEqual(requests[0][2], { update: 100, run_id: 9, fresh: false, updates: 100,
    extended: true, relic_bonus: false });
});

test("Continue and stop preserve the V10 and lower-rate V8 objectives without overrides", async () => {
  for (const mode of ["slow", "v10", "weighted", "focused", "tactical", "coverage", "forecast", "boss_replay", "balanced_replay"]) {
    const run = mixedRun({ v10: mode !== "slow", weighted: false, [mode]: true, learning_rate: 0.00003,
      tactical_targets_per_update: 12, coverage_targets_per_update: 12, forecast_targets_per_update: 12,
      boss_replay_targets_per_update: 12, balanced_replay_targets_per_update: 12, source: { update: 500 } });
    const { $, requests, submit } = fixture(run);
    const version = mode === "slow" ? "V8" : "V10";
    assert.equal($("#ppoMode").textContent, "PPO " + version);
    assert.equal($("#ppoScope").textContent, version + " performance");
    assert.match($("#ppoConfig").textContent, /0\.00003.*Warm start from update 500/);
    $("#startPpo").onclick();
    assert.equal($("#ppoObjective").value, mode);
    assert.equal($("#ppoObjective").disabled, true);
    const budget = ["tactical", "coverage", "forecast", "boss_replay", "balanced_replay"].includes(mode) ? "1,200" : "800";
    assert.equal($("#trainingPreview").textContent.includes(`up to ${budget} targeted replays`), version === "V10");
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: false, updates: 100,
      extended: true, relic_bonus: false });
    const running = fixture({ ...run, status: "running", target: 600 });
    await running.$("#startPpo").onclick();
    assert.deepEqual(running.requests, [["POST", "/api/ppo-training/cancel", { update: 500, run_id: 9 }]]);
  }
});

test("V10 reports paired replay coverage in the selected window with full HP as a subset", () => {
  const run = mixedRun({ v10: true, update: 26, learning_rate: 0.00003 });
  run.history = Array.from({ length: 26 }, (_, i) => ({ ...run.history[0], update: i + 1, v10: true,
    pairs: { attempted: 8, reached: 6, verified: 5, rests: 2, full_hp: 1, elites: 1, bosses: 1, late_deck: 1 } }));
  const { $ } = fixture(run);
  assert.equal($("#ppoPairs").hidden, false);
  assert.match($("#ppoPairSummary").textContent, /208.*156.*130/);
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  assert.match($("#ppoPairSummary").textContent, /200.*150.*125/);
  const counts = $("#ppoPairStats").children.map((pair) => pair.children[1].textContent);
  assert.deepEqual(counts, ["50", "25", "25", "25"]);
  assert.match($("#ppoPairNote").textContent, /25.*full HP/);
  assert.equal($("#ppoPairOutcomes").hidden, true);
  run.history = [{ ...run.history[0],
    pairs: { attempted: 8, reached: 0, verified: 0, rests: 0, full_hp: 0, elites: 0, bosses: 0, late_deck: 0 } }];
  assert.match(fixture(run).$("#ppoPairSummary").textContent, /8.*Reached 0.*Verified pairs 0/);
  assert.equal(fixture(mixedRun()).$("#ppoPairs").hidden, true);
});

test("V10 Weighted replay reports better, worse and tied alternative outcomes for the selected window", () => {
  const run = mixedRun({ v10: true, weighted: true, update: 26, learning_rate: 0.00003 });
  run.history = Array.from({ length: 26 }, (_, i) => ({ ...run.history[0], update: i + 1, v10: true, weighted: true,
    pairs: { attempted: 8, reached: 7, verified: 6, rests: 3, full_hp: 1, elites: 1, bosses: 1, late_deck: 1,
      better: 3, worse: 2, tied: 1 } }));
  const { $ } = fixture(run);
  assert.match($("#ppoConfig").textContent, /V10.*Weighted replay/);
  assert.equal($("#ppoPairOutcomes").hidden, false);
  assert.match($("#ppoPairOutcomes").textContent, /78 better.*52 worse.*26 tied/);
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  assert.match($("#ppoPairOutcomes").textContent, /75 better.*50 worse.*25 tied/);
});

test("Tactical replay splits deck choices and identifies combat subsets in the selected window", () => {
  const run = mixedRun({ v10: true, tactical: true, update: 26, learning_rate: 0.00003 });
  run.history = Array.from({ length: 26 }, (_, i) => ({ ...run.history[0], update: i + 1, v10: true, tactical: true,
    abandoned: i === 0 ? 1 : 2,
    pairs: { attempted: 12, reached: 11, verified: 10, rests: 1, full_hp: 1, combat: 3, elites: 1, bosses: 2,
      act3_bosses: 1, turn_flips: 2, early_deck: 2, late_deck: 1, better: 2, worse: 5, tied: 3 } }));
  const { $ } = fixture(run);
  assert.match($("#ppoConfig").textContent, /V10.*Tactical replay/);
  assert.equal($("#ppoPairTitle").textContent, "Tactical replay");
  assert.match($("#ppoPairSummary").textContent, /312.*286.*260/);
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  assert.match($("#ppoPairSummary").textContent, /300.*275.*250/);
  assert.match($("#ppoSample").textContent, /50 confirmed abandonments/);
  assert.match($("#ppoPairOutcomes").textContent, /50 better.*125 worse.*75 tied/);
  const counts = Object.fromEntries($("#ppoPairStats").children.map((pair) => pair.children.map((el) => el.textContent)));
  assert.deepEqual(counts, { "Rest sites": "25", "Regular fights": "75", "Elite fights": "25",
    "Boss fights": "50", "Act 1 deck choices": "50", "Act 2–3 deck choices": "25" });
  assert.match($("#ppoPairNote").textContent, /25.*full HP.*25.*Act 3.*50.*turn/i);
});

for (const name of ["Coverage", "Forecast", "Boss", "Balanced"]) {
  test(`${name} replay shows overlapping HP loss and fight outcomes within the selected window`, () => {
    const mode = name.toLowerCase() + (["Boss", "Balanced"].includes(name) ? "_replay" : "");
    const run = coverageRun({ tactical: false, [mode]: true, update: 26 });
    run.history = Array.from({ length: 26 }, (_, i) => ({ ...run.history[0], update: i + 1, v10: true, [mode]: true,
      pairs: { attempted: 12, reached: 11, verified: 10, rests: 1, full_hp: 1, combat: 3, elites: 1, bosses: 2,
        act3_bosses: 1, turn_flips: 2, hp_swings: 4, fight_flips: 3, early_deck: 1, late_deck: 2,
        better: 2, worse: 5, tied: 3 } }));
    const { $ } = fixture(run);
    assert.match($("#ppoConfig").textContent, new RegExp("V10.*" + name + " replay"));
    assert.equal($("#ppoPairTitle").textContent, name + " replay");
    assert.match($("#ppoPairNote").textContent, /104.*HP loss.*78.*fight.*overlap/i);
    $("#ppoWindow").value = "25";
    $("#ppoWindow").onchange();
    assert.match($("#ppoPairNote").textContent, /25.*full HP.*25.*Act 3.*50.*turn.*100.*HP loss.*75.*fight/i);
    const counts = Object.fromEntries($("#ppoPairStats").children.map((pair) => pair.children.map((el) => el.textContent)));
    assert.equal(counts["Act 2–3 deck choices"], "50");
    assert.equal(counts["Regular fights"], "75");
  });
}

test("Replay trends pool assigned attempts, keep empty windows blank and reject incomplete history", () => {
  const run = bossRun();
  run.history = [0, 1, 2].map((i) => ({ ...run.history[0], update: i + 1, v10: true, boss_replay: true,
    pairs: { attempted: [12, 6, 0][i], verified: [8, 4, 0][i], reached: [8, 4, 0][i],
      act3_bosses: [2, 1, 0][i], late_deck: [1, 3, 0][i], early_deck: 0,
      rests: 0, full_hp: 0, combat: 0, elites: 0, bosses: 0, turn_flips: 0, hp_swings: 0, fight_flips: 0 } }));
  const { $, simulator } = fixture(run);
  for (const [metric, mean] of [["pairs_verified", "66.7%"], ["pairs_act3_bosses", "16.7%"],
    ["pairs_late_deck", "22.2%"]]) {
    $("#ppoMetric").value = metric;
    $("#ppoMetric").onchange();
    assert.equal($("#ppoScore").textContent, "—");
    assert.equal($("#ppoMean").textContent, mean);
    assert.match($("#ppoHelp").textContent, /attempts/);
  }
  delete simulator.data.ppo.history[0].pairs;
  $("#ppoMetric").onchange();
  assert.equal($("#ppoMetric").value, "fitness");
  assert.equal($("#ppoReplayOptions").disabled, true);
});

test("Mixed area breakdown pools training windows separately from valid full campaign results", () => {
  const t = extendedRun({ mixed: true, source: { update: 1976 }, update: 100 });
  const area = (games, clears, invalid = 0) => ({ games, clears, invalid, valid: games - invalid,
    act3: Math.min(1, clears), victories: 0 });
  const row = t.history[0];
  t.history = Array.from({ length: 26 }, (_, i) => ({ ...row, update: 75 + i,
    areas: { overgrowth: area(20, i ? 10 : 0), underdocks: area(20, 1) } }));
  t.campaign_assessments = [{ update: 100, valid: 49, invalid: 51, clears: 20, act3: 1, victories: 0,
    areas: { overgrowth: area(50, 20, 1), underdocks: area(50, 0, 50) } }];
  const { $ } = fixture(t);
  assert.match($("#ppoConfig").textContent, /20 Overgrowth.*20 Underdocks.*1,976/);
  assert.doesNotMatch($("#ppoConfig").textContent, /up to 8/);
  assert.match($("#ppoEvaluationNote").textContent, /original.*Overgrowth/i);
  assert.equal($("#ppoAreaPanel").hidden, false);
  const rowCells = (id) => $(id).children.map((r) => r.children.map((c) => c.textContent));
  assert.deepEqual(rowCells("#ppoTrainingAreas")[0], ["Overgrowth", "520", "48.1%", "25", "0", "0"]);
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  assert.deepEqual(rowCells("#ppoTrainingAreas")[0], ["Overgrowth", "500", "50.0%", "25", "0", "0"]);
  assert.deepEqual(rowCells("#ppoCampaignAreas"), [
    ["Overgrowth", "49", "40.8%", "1", "0", "1"], ["Underdocks", "0", "—", "0", "0", "50"],
  ]);
  assert.equal(fixture(extendedRun({ mixed: false })).$("#ppoAreaPanel").hidden, true);
});

function mixedCheck(update, clears, act3 = 10, invalid = 0) {
  const area = (n, c, late) => ({ games: 50, valid: 50 - n, invalid: n, clears: c, act3: late, victories: 0 });
  return { update, mixed: true, valid: 100 - invalid, invalid, clears, act3, victories: 0, areas: {
    overgrowth: area(Math.floor(invalid / 2), Math.floor(clears / 2), Math.floor(act3 / 2)),
    underdocks: area(Math.ceil(invalid / 2), Math.ceil(clears / 2), Math.ceil(act3 / 2)),
  } };
}

test("V10 results use complete and partial blocks and align separate checks with the right saved updates", () => {
  const t = mixedRun({ update: 201, v10: true, focused: true, generalization_interval: 100,
    campaign_assessments: [mixedCheck(100, 60), mixedCheck(200, 36, 9, 10)],
    generalization: [{ update: 100, clears: 40, act3: 8, victories: 1, boss3: 3, games: 100, valid: 80, invalid: 20 }] });
  t.history = Array.from({ length: 201 }, (_, i) => ({ ...t.history[0], update: i + 1, boss3: 2,
    replacements: i === 99 ? 2 : 0, clears: i < 100 ? 28 : 20, victories: i === 100 ? 1 : 0 }));
  const { $, simulator } = fixture(t);
  const rows = () => $("#ppoBlocks").children.map((r) =>
    r.children.map((c) => c.children?.map((n) => n.textContent).join(" ") ?? c.textContent));
  assert.match($("#ppoConfig").textContent, /V10.*Focused replay/);
  assert.equal($("#ppoBlockPanel").hidden, false);
  assert.equal($("#ppoRotatingHead").hidden, false);
  assert.equal(rows().length, 3);
  assert.match(rows()[0][0], /201.*Partial/);
  assert.match(rows()[0][1], /50.0%.*7.5%.*2 final bosses.*0 wins.*40 games/);
  assert.match(rows()[0][2], /300/);
  assert.match(rows()[1][0], /101–200/);
  assert.match(rows()[1][1], /200 final bosses.*1 win\b.*4,000 games.*0 replaced/);
  assert.match(rows()[1][2], /40.0%.*10.0%.*0 wins.*90 valid.*10 invalid/);
  assert.match(rows()[1][3], /No result/);
  assert.match(rows()[2][1], /70.0%.*7.5%.*2 replaced/);
  assert.match(rows()[2][3], /50.0%.*10.0%.*3 final bosses.*1 win\b.*80 valid.*20 invalid/);
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  assert.equal(rows().length, 3);
  simulator.data.ppo.generalization.push({ update: 200, valid: 0, invalid: 100, victories: 0, clears: 0, act3: 0, boss3: 0 });
  simulator.render();
  assert.match(rows()[1][3], /No valid games.*100 invalid/);
  assert.doesNotMatch(rows()[1][3], /%|0 wins/);
  assert.equal(fixture(mixedRun()).$("#ppoBlockPanel").hidden, true);
  assert.equal(fixture(mixedRun({ v10: true })).$("#ppoRotatingHead").hidden, true);
});

test("Rotating checks use the saved checkpoint for progress, retries and launch preview", () => {
  const t = mixedRun({ update: 200, target: 500, v10: true, focused: true, weighted: false,
    generalization_interval: 100, generalization: [], status: "running", done: 14, total: 100,
    assessments: [], phase: "generalization" });
  const { $, simulator } = fixture(t);
  assert.match($("#ppoStage").textContent, /200 .*500.*Rotating maps/);
  assert.equal($("#ppoProgress").value, 14);
  assert.equal($("#ppoProgress").max, 100);
  simulator.data.ppo = { ...simulator.data.ppo, status: "cancelled", phase: null };
  simulator.render();
  $("#startPpo").onclick();
  assert.match($("#trainingPreview").textContent, /200 full campaign tests.*200 rotating map tests/);
  $("#trainingLaunch").close();
  $("#warmPpo").onclick();
  assert.equal($("#ppoObjective").value, "focused");
  assert.match($("#trainingPreview").textContent, /100 full campaign tests.*100 rotating map tests/);
  $("#trainingGenerations").value = 99;
  $("#trainingGenerations").oninput();
  assert.doesNotMatch($("#trainingPreview").textContent, /rotating map tests/);
  $("#trainingLaunch").close();
  simulator.data.ppo.campaign_assessments.push(mixedCheck(200, 60));
  simulator.render();
  $("#startPpo").onclick();
  assert.match($("#trainingPreview").textContent, /100 full campaign tests.*100 rotating map tests/);
});

function comparison(reports, mixed = true) {
  return fixture(extendedRun({ mixed, update: reports.at(-1).update, campaign_assessments: reports }));
}

test("Compare mixed campaign checkpoints on valid games only, independently of training and launch controls", () => {
  const reports = [mixedCheck(100, 60), mixedCheck(200, 52, 8, 20), mixedCheck(300, 60, 15)];
  const { $, requests } = comparison(reports);
  assert.equal($("#ppoComparison").hidden, false);
  const cells = (i) => $("#ppoCompareRows").children[i].children.map((cell) => cell.textContent);
  assert.deepEqual(cells(0), ["Act 1 clears", "52 / 80 · 65.0%", "60 / 100 · 60.0%", "-5.0"]);
  assert.deepEqual(cells(1), ["Overgrowth", "26 / 40 · 65.0%", "30 / 50 · 60.0%", "-5.0"]);
  assert.deepEqual(cells(3), ["Act 3 reached", "8 / 80 · 10.0%", "15 / 100 · 15.0%", "+5.0"]);
  $("#ppoCompareFrom").value = "100";
  $("#ppoCompareFrom").onchange();
  assert.equal(cells(0)[3], "0.0");
  $("#ppoCompareTo").value = "200";
  $("#ppoCompareTo").onchange();
  assert.deepEqual(cells(0), ["Act 1 clears", "60 / 100 · 60.0%", "52 / 80 · 65.0%", "+5.0"]);
  assert.equal($("#ppoCompareFrom").children.length, 1);
  assert.deepEqual(requests, []);
  assert.deepEqual(reports.map((r) => r.update), [100, 200, 300]);
  assert.equal(comparison(reports, false).$("#ppoComparison").hidden, true);
  assert.equal(comparison(reports.slice(0, 1)).$("#ppoComparison").hidden, true);
});

test("Sustained declines require three consecutive weaker panels robust to every invalid outcome", () => {
  const all = [60, 70, 50, 55, 51, 54].map((n, i) => mixedCheck((i + 1) * 100, n, i < 3 ? 20 : 15));
  const warning = (reports) => comparison(reports).$("#ppoRegression").textContent;
  assert.match(warning(all), /Sustained decline.*Act 1.*Act 3.*400.*600/);
  const change = (latest) => [...all.slice(0, -1), latest];
  // One unknown can close the gap to exactly five points. Two could erase the warning.
  assert.match(warning(change(mixedCheck(600, 54, 15, 1))), /Sustained decline.*Act 1/);
  assert.doesNotMatch(warning(change(mixedCheck(600, 54, 15, 2))), /Sustained decline/);
  assert.doesNotMatch(warning(change(mixedCheck(600, 56, 16))), /Sustained decline/);
  assert.doesNotMatch(warning(change(mixedCheck(700, 30, 3))), /Sustained decline/);
  assert.doesNotMatch(warning(all.slice(0, 5)), /Sustained decline/);
  const uncertain = [mixedCheck(100, 55, 15, 10), ...all.slice(1)];
  assert.doesNotMatch(warning(uncertain), /Sustained decline/);
  const { $, requests } = comparison(all);
  const latestWarning = $("#ppoRegression").textContent;
  $("#ppoCompareTo").value = "200";
  $("#ppoCompareTo").onchange();
  assert.equal($("#ppoRegression").textContent, latestWarning);
  assert.equal($("#ppoRegression").dataset.alert, "true");
  assert.deepEqual(requests, []);
  const empty = comparison(change(mixedCheck(600, 0, 0, 100))).$;
  assert.doesNotMatch(empty("#ppoRegression").textContent, /Sustained decline/);
  for (const row of empty("#ppoCompareRows").children) {
    assert.equal(row.children[2].textContent, "—");
    assert.equal(row.children[3].textContent, "—");
  }
});

test("A new panel follows the latest by default and manual comparisons reset only across runs", () => {
  const { $, simulator } = comparison([mixedCheck(100, 50), mixedCheck(200, 40)]);
  const add = (n) => {
    simulator.data.ppo.campaign_assessments.push(mixedCheck(n, 30));
    simulator.data.ppo.update = n;
    simulator.render();
  };
  add(300);
  assert.equal(Number($("#ppoCompareFrom").value), 200);
  assert.equal(Number($("#ppoCompareTo").value), 300);
  const options = $("#ppoCompareTo").children;
  simulator.data.ppo.update++;
  simulator.render();
  assert.equal($("#ppoCompareTo").children, options);
  $("#ppoCompareTo").value = "200";
  $("#ppoCompareTo").onchange();
  add(400);
  assert.equal(Number($("#ppoCompareTo").value), 200);
  assert.equal(Number($("#ppoCompareFrom").value), 100);
  simulator.data.ppo.run_id++;
  simulator.render();
  assert.equal(Number($("#ppoCompareTo").value), 400);
  assert.equal(Number($("#ppoCompareFrom").value), 300);
});

test("Job timings refresh during an unchanged update and distinguish missing counters from zero", () => {
  const { $, simulator } = fixture(extendedRun({ status: "running", target: 510 }));
  assert.equal($("#ppoTiming").hidden, true);
  const t = simulator.data.ppo;
  t.performance = { elapsed_s: 12, updates: 0, eta_s: null, resources: { samples: 0 } };
  simulator.render();
  assert.equal($("#ppoTiming").hidden, false);
  assert.match($("#ppoTimingSummary").textContent, /12s elapsed/);
  assert.doesNotMatch($("#ppoTimingSummary").textContent, /left|NaN|games/);
  assert.equal($("#ppoTimeBreakdown").hidden, true);
  $("#ppoTiming").open = true;
  Object.assign(t.performance, {
    elapsed_s: 90, updates: 5, eta_s: 3723, mean_s: 10, latest_s: 9.4, p95_s: 13,
    setup_s: 20, evaluation_s: 20, decisions_per_s: 1200, games_per_min: 240,
    phases: { rollout: 6, replay_wait: 0.5, learning: 3, save: 0.023, other: 0.477 },
    resources: { samples: 42, cpu_pct: 0, cpu_peak_pct: 7, gpu_pct: null, gpu_peak_pct: null },
  });
  simulator.render();
  assert.equal($("#ppoTiming").open, true);
  assert.match($("#ppoTimingSummary").textContent, /1m 30s elapsed.*1h 02m.*left.*240 games/);
  assert.equal($("#ppoTimeBreakdown").hidden, false);
  const phases = $("#ppoTimePhases").children;
  assert.equal(phases[0].children[1].children[0].style.width, "60%");
  assert.equal(phases[3].children[2].textContent, "23 ms");
  assert.equal($("#ppoResourceStats").children[0].children[1].textContent, "0.0% / 7.0%");
  assert.equal($("#ppoResourceStats").children[1].children[1].textContent, "—");
  assert.equal($("#ppoWorkerTimes").children[0].children[1].textContent, "—");
  t.performance.eta_partial = true;
  t.performance.evaluation_parts = { act1: 3, campaign: 10, probe: 0.025 };
  t.performance.detail = { simulation: 41, backward: 1.45, worker_pct: 63.5,
    native: 32, serialize: 1, decode: 2, transport: 6, native_play: 4.5, native_end_turn: 6.2 };
  simulator.render();
  assert.match($("#ppoTimingSummary").textContent, /untimed evaluations/);
  assert.equal($("#ppoTimeStats").children[8].children[1].textContent, "25 ms");
  assert.equal($("#ppoWorkerTimes").children[0].children[1].textContent, "41.00 s");
  assert.equal($("#ppoWorkerTimes").children[6].children[1].textContent, "32.00 s");
  assert.equal($("#ppoWorkerTimes").children[9].children[1].textContent, "6.00 s");
  assert.equal($("#ppoWorkerTimes").children[14].children[1].textContent, "4.50 s");
  assert.equal($("#ppoWorkerTimes").children[15].children[1].textContent, "6.20 s");
  const counters = () => Object.fromEntries([...$("#ppoWorkerTimes").children].map(
    row => row.children.map(cell => cell.textContent)));
  assert.equal(counters()["Choices ≥10 ms"], undefined);
  Object.assign(t.performance.detail, { choice_calls: 123.5, slow_choices: 2.5, slow_choice_s: .35,
    turn_calls: 2400, slow_turns: 0, slow_turn_s: 0, pair_base_games: 12, pair_alt_games: 6.25,
    pair_base_simulation: 18, pair_alt_simulation: 7 });
  simulator.render();
  assert.equal(counters()["Choices ≥10 ms"], "2.5 of 123.5");
  assert.equal(counters()["Time in slow choices"], "350 ms");
  assert.equal(counters()["Turn ends ≥10 ms"], "0.0 of 2400.0");
  assert.equal(counters()["Replay alternatives"], "6.3 of 12.0");
  assert.equal(counters()["Alternative simulation"], "7.00 s");
  assert.equal($("#ppoLearningTimes").children[2].children[1].textContent, "1.45 s");
  assert.equal($("#ppoWorkerStats").children[0].children[1].textContent, "63.5%");
  const timing = () => $("#ppoTimeStats").children.find((row) => row.children[0].textContent === "Rotating map checks");
  assert.equal(timing(), undefined);
  t.performance.evaluation_parts.generalization = 5.8;
  simulator.render();
  assert.equal(timing()?.children[1].textContent, "5.80 s");
  t.cancelling = true;
  simulator.render();
  assert.doesNotMatch($("#ppoTimingSummary").textContent, /left/);
  t.status = "completed";
  t.cancelling = false;
  simulator.render();
  assert.doesNotMatch($("#ppoTimingSummary").textContent, /left/);
  t.performance = null;
  simulator.render();
  assert.equal($("#ppoTiming").hidden, true);
});

test("V8 identifies the pending or saved turn predictor without changing the model selection", () => {
  const { $, simulator } = fixture(extendedRun({ action: true, turn: false }));
  assert.match($("#ppoConfig").textContent, /turn prediction upgrade on next save/);
  simulator.data.ppo.turn = true;
  simulator.data.ppo.v8_backend = "cuda";
  simulator.render();
  assert.match($("#ppoConfig").textContent, /V8 action and turn outcomes/);
  assert.match($("#ppoConfig").textContent, /CUDA/);
});

test("A server without V8 support disables training, but preserves stop and final evaluation", async () => {
  for (const update of [0, 500]) {
    const state = update ? extendedRun({ action: undefined }) : { action: undefined };
    const { $, requests, submit } = fixture(state);
    assert.equal($("#startPpo").disabled, true);
    assert.equal($("#newPpo").disabled, true);
    assert.match($("#ppoLaunchNote").textContent, /restart.*V8/i);
    $("#startPpo").onclick();
    $("#newPpo").onclick();
    assert.ok(!$("#trainingLaunch").open);
    await submit();
    assert.deepEqual(requests, []);
  }
  const job = fixture(extendedRun({ status: "running", action: undefined }));
  assert.equal(job.$("#startPpo").disabled, false);
  await job.$("#startPpo").onclick();
  assert.deepEqual(job.requests[0], ["POST", "/api/ppo-training/cancel", { update: 500, run_id: 9 }]);
});

test("Checkpoints before combat attention are viewable and can only start fresh V8 training", async () => {
  for (const [attention, context] of [[false, false], [true, false], [true, true]]) {
    const { $, requests, submit } = fixture(extendedRun({ attention, context, combat: false, action: false }));
    assert.equal($("#ppoResults").hidden, false);
    assert.equal($("#startPpo").hidden, true);
    assert.equal($("#newPpo").hidden, false);
    assert.equal($("#newPpo").disabled, false);
    assert.match($("#ppoLaunchNote").textContent, /new V8 run/i);
    $("#startPpo").onclick();
    assert.ok(!$("#trainingLaunch").open);
    $("#newPpo").onclick();
    assert.match($("#trainingSummary").textContent, /Earlier runs stay on disk/);
    assert.match($("#trainingPreview").textContent, /4,000 training games.*100 full campaign/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: true, updates: 100,
      extended: true, relic_bonus: false, action: true });
  }
});

test("Continue upgrades a combat checkpoint once and resumes a V8 checkpoint unchanged", async () => {
  for (const action of [false, true]) {
    const { $, requests, submit } = fixture(extendedRun({ action }));
    assert.equal($("#startPpo").hidden, false);
    assert.equal($("#startPpo").disabled, false);
    assert.match($("#startPpo").innerHTML, action ? /Continue/ : /Upgrade to V8/);
    $("#startPpo").onclick();
    if (action) {
      assert.match($("#trainingSummary").textContent, /Resume.*V8.*500/);
      assert.match($("#ppoConfig").textContent, /V8.*8,000.*8 Act 3/);
    } else {
      assert.match($("#trainingSummary").textContent, /weights.*optimizer.*first save/);
      assert.match($("#confirmTraining").textContent, /Upgrade/);
    }
    assert.match($("#trainingPreview").textContent, /4,000 training games.*200 full campaign/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: false, updates: 100,
      extended: true, relic_bonus: false, ...(action ? {} : { action: true }) });
  }
});

test("Fresh V8 always requests the V8 model and rejects a server capability change", async () => {
  const { $, requests, submit, simulator } = fixture(extendedRun());
  $("#newPpo").onclick();
  assert.match($("#trainingPreview").textContent, /4,000 training games.*100 full campaign/);
  simulator.data.ppo = { ...simulator.data.ppo, action: undefined };
  await submit();
  assert.equal(requests.length, 0);
  assert.match($("#trainingNotice").textContent, /checkpoint changed/);
  $("#trainingLaunch").close();
  simulator.data.ppo = { ...simulator.data.ppo, action: true };
  $("#newPpo").onclick();
  await submit();
  assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: true, updates: 100,
    extended: true, relic_bonus: false, action: true });
});

test("Combat checks compare paired choices across saved assessments, including a V7 baseline", () => {
  const probe = { defend_attack: .8, defend_buff: 0, defend_defend: .75,
    strike_exact: .31, strike_short: .306, two_exact: .5, two_short: .2 };
  const state = extendedRun({ attention: true, context: true, combat: true, action: true, update: 1525 });
  const latest = state.assessments[0];
  const { $, simulator } = fixture({ ...state, assessments: [{ ...latest, update: 1500 }] });
  assert.equal($("#ppoChecks").hidden, false);
  assert.equal($("#ppoCheckScores").hidden, true);
  simulator.data.ppo = { ...simulator.data.ppo, baseline_probe: { update: 1500, probe },
    assessments: [{ ...latest, update: 1500 }, { ...latest, probe: { ...probe, defend_defend: .45 } }] };
  simulator.render();
  assert.equal($("#ppoCheckScores").hidden, false);
  assert.match($("#ppoCheckChanges").textContent, /1500.*-30.0.*0.0/);
  const rows = $("#ppoCheckRows").children;
  assert.equal(rows.length, 2);
  assert.deepEqual(rows[0].children.map((c) => c.textContent),
    ["1525", "80.0%", "0.0%", "45.0%", "31.0%", "30.6%", "+0.40", "50.0%", "20.0%"]);
  assert.equal(rows[1].children[0].textContent, "1500 · Baseline");
  simulator.data.ppo.assessments.push({ ...latest, update: 1550,
    probe: { ...probe, defend_defend: .51, strike_exact: .36 } });
  simulator.render();
  assert.match($("#ppoCheckChanges").textContent, /1525.*\+6.0.*\+5.0/);
});

test("Original PPO reports omit V8 checks and the first fresh result has no invented change", () => {
  assert.equal(fixture(extendedRun({ action: false })).$("#ppoChecks").hidden, true);
  const state = extendedRun({ attention: true, context: true, combat: true, action: true });
  state.assessments[0].probe = { defend_attack: .65, defend_buff: .43, defend_defend: .12,
    strike_exact: 0, strike_short: 0, two_exact: .8, two_short: .7 };
  state.history[0].behavior = { lethal_defend: 0, strike_lethal: 0, no_attack_defend: 3, no_attack: 4,
    full_hp_rest: 0, full_hp_rest_site: 0, gold_take: 2, gold_skip: 1 };
  const { $ } = fixture(state);
  assert.equal($("#ppoCheckChanges").hidden, true);
  assert.equal($("#ppoCheckRows").children.length, 1);
  assert.match($("#ppoBehavior").textContent, /without an attack 3 \/ 4 \(75.0%\)/);
  assert.match($("#ppoBehavior").textContent, /Gold taken \/ skipped 2 \/ 1/);
  assert.doesNotMatch($("#ppoBehavior").textContent, /NaN|Infinity|Cheese/);
});

test("A checkpoint transition during the upgrade requires a new preview", async () => {
  const { $, simulator, requests, submit } = fixture(extendedRun({ action: false }));
  $("#startPpo").onclick();
  simulator.data.ppo = { ...simulator.data.ppo, action: true };
  await submit();
  assert.match($("#trainingNotice").textContent, /checkpoint changed/);
  assert.equal(requests.length, 0);
});

test("PPO shows the latest outcome log loss including zero and omits missing values", () => {
  for (const loss of [0, 0.12345, null, undefined]) {
    const t = extendedRun({ attention: true });
    t.history[0].outcome_loss = loss;
    const { $ } = fixture(t);
    const label = $("#ppoLearning").textContent;
    assert.match(label, /6,000 decisions in update 500/);
    if (loss == null) assert.doesNotMatch(label, /loss/);
    else assert.ok(label.includes("Outcome log loss " + loss.toFixed(4)));
  }
});

test("PPO caps the remaining budget and starts fresh without inheriting pending evaluations or bonuses", () => {
  const { $ } = fixture(extendedRun({ update: 2475, assessments: [], relic_bonus: true }));
  assert.equal($("#ppoHistory").children[0].children[5].textContent, "5 / 97");
  $("#startPpo").onclick();
  assert.equal($("#trainingGenerations").valueAsNumber, 25);
  assert.match($("#trainingPreview").textContent, /1,000 training games.*100 Act 1.*100 full campaign/);
  $("#trainingLaunch").close();
  $("#newPpo").onclick();
  assert.equal($("#ppoRelicBonus").checked, false);
  assert.match($("#trainingPreview").textContent, /4,000 training games.*200 Act 1.*100 full campaign/);
});

test("PPO relic bonus is opt-in and unavailable outside expanded training", async () => {
  for (const enabled of [true, false]) {
    const { $, requests, submit } = fixture({ extended: false, relic_bonus: false,
      campaign_interval: 100, campaign_assessments: [] });
    $("#startPpo").onclick();
    assert.equal($("#ppoExtended").checked, true);
    assert.equal($("#ppoRelicBonus").checked, false);
    $("#ppoRelicBonus").checked = true;
    $("#ppoExtended").checked = enabled;
    $("#ppoExtended").onchange();
    assert.equal($("#ppoRelicBonus").disabled, !enabled);
    assert.match($("#trainingPreview").textContent, enabled ? /100 full campaign/ : /0 full campaign/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 0, run_id: 0, fresh: true, updates: 100,
      extended: enabled, relic_bonus: enabled, action: true });
  }
});

test("PPO restores settings and invalidates a launch if pending evaluation reports appear", async () => {
  const saved = extendedRun({ update: 2400, relic_bonus: true });
  const { $, simulator, requests, submit } = fixture({ ...saved, assessments: [] });
  assert.match($("#ppoStage").textContent, /Campaign evaluation pending/);
  assert.match($("#ppoCampaignEvaluation").textContent, /Pending/);
  $("#startPpo").onclick();
  assert.equal($("#ppoRelicBonus").checked, true);
  assert.equal($("#trainingGenerations").valueAsNumber, 100);
  assert.match($("#trainingPreview").textContent, /250 Act 1.*200 full campaign/);
  simulator.data.ppo = { ...simulator.data.ppo, ...saved, campaign_assessments: [
    { update: 2400, valid: 47, invalid: 3, clears: 35, act3: 5, victories: 2 },
  ] };
  simulator.render();
  assert.equal($("#ppoCampaignScores").hidden, false);
  assert.deepEqual($("#ppoCampaignAssessments").children[0].children.map((c) => c.textContent),
    ["2400", "35", "5", "2 / 47", "3"]);
  assert.match($("#ppoCampaignEvaluation").textContent, /4.3%/);
  assert.equal($("#confirmTraining").disabled, true);
  await submit();
  assert.equal(requests.length, 0);
});

test("Campaign assessment uses the saved update, and stop omits PPO options", async () => {
  const { $, requests } = fixture(extendedRun({ status: "running", phase: "campaign_assessment",
    update: 600, target: 800, done: 8, total: 50, attention: true }));
  assert.match($("#ppoStage").textContent, /600 .*800.*Campaign evaluation/);
  assert.equal($("#ppoProgress").value, 8);
  assert.equal($("#ppoProgress").max, 50);
  await $("#startPpo").onclick();
  assert.deepEqual(requests, [["POST", "/api/ppo-training/cancel", { update: 600, run_id: 9 }]]);
});

test("The last evaluations can resume with the saved settings and no new training", async () => {
  const { $, requests } = fixture(extendedRun({ update: 2500, assessments: [], attention: true }));
  assert.equal($("#startPpo").disabled, false);
  assert.match($("#startPpo").innerHTML, /evaluation/);
  await $("#startPpo").onclick();
  assert.deepEqual(requests[0][2], { update: 2500, run_id: 9, fresh: false, updates: 0,
    extended: true, relic_bonus: false });
});

test("No valid campaigns is distinct from no wins, and a saved 20-map setting stays off", () => {
  const t = extendedRun({ update: 606, extended: false, campaign_assessments: [
    { update: 500, valid: 50, invalid: 0, clears: 12, act3: 3, victories: 0 },
    { update: 600, valid: 0, invalid: 50, clears: 0, act3: 0, victories: 0 },
  ] });
  t.history[0].extended = false;
  const { $ } = fixture(t);
  assert.match($("#ppoCampaignEvaluation").textContent, /No valid games at update 600/);
  assert.equal($("#ppoCampaignAssessments").children[1].children[3].textContent, "0 / 50");
  $("#startPpo").onclick();
  assert.equal($("#ppoExtended").checked, false);
  assert.equal($("#ppoRelicBonus").disabled, true);
  assert.match($("#trainingPreview").textContent, /0 full campaign/);
});

test("PPO continuation counts pending evaluations and rejects a stale checkpoint", async () => {
  const { $, simulator, requests, submit } = fixture(extendedRun({ run_id: 3, update: 25, assessments: [], status: "cancelled" }));
  $("#startPpo").onclick();
  const input = $("#trainingGenerations");
  assert.equal(input.max, 2475);
  input.value = 25;
  input.oninput();
  assert.match($("#trainingPreview").textContent, /1,000 .*100 /);
  simulator.data.ppo = { ...simulator.data.ppo, update: 26 };
  await submit();
  assert.equal(requests.length, 0);
  assert.match($("#trainingNotice").textContent, /checkpoint changed/);
  $("#trainingLaunch").close();
  $("#startPpo").onclick();
  input.value = 24;
  input.oninput();
  assert.match($("#trainingPreview").textContent, /960 .*50 /);
  await submit();
  assert.deepEqual(requests[0][2], { update: 26, run_id: 3, fresh: false, updates: 24, extended: true, relic_bonus: false });
});

test("PPO respects the job slot, update limit and campaign fallback", () => {
  const { $, simulator } = fixture({ update: 2500, run_id: 3, assessments: [{ update: 2500 }] });
  assert.equal($("#startPpo").disabled, true);
  assert.equal($("#newPpo").hidden, false);
  $("#newPpo").onclick();
  assert.equal($("#trainingGenerations").max, 2500);
  assert.match($("#trainingSummary").textContent, /Continue/);
  simulator.data.busy = true;
  simulator.render();
  assert.equal($("#newPpo").disabled, true);
  assert.equal($("#confirmTraining").disabled, true);
  $("#trainingLaunch").close();
  simulator.data.busy = false;
  delete simulator.data.ppo;
  simulator.render();
  assert.equal($("#ppoMode").hidden, true);
  assert.equal($("#actTraining").hidden, false);
  $("#startAct").onclick();
  assert.equal($("#trainingUnit").textContent, "Generations");
  assert.equal($("#trainingGenerations").max, 997);
});

test("Only a missing final evaluation can run with zero additional updates", async () => {
  const { $, requests } = fixture({ update: 2500, run_id: 3, status: "cancelled", assessments: [{ update: 2475 }],
    action: undefined, extended: undefined });
  assert.equal($("#startPpo").disabled, false);
  assert.match($("#startPpo").innerHTML, /evaluation/);
  await $("#startPpo").onclick();
  assert.deepEqual(requests, [["POST", "/api/ppo-training", { update: 2500, run_id: 3, fresh: false, updates: 0 }]]);
});

test("Stop during a frozen evaluation uses the saved update and surfaces conflicts", async () => {
  const { $, requests, simulator } = fixture({ status: "running", phase: "assessment",
    update: 25, target: 100, run_id: 8, done: 12, total: 50 }, { ok: false, status: 409 });
  simulator.data.busy = true;
  simulator.render();
  assert.equal($("#startPpo").disabled, false);
  assert.match($("#ppoStage").textContent, /25 .*100.*Act 1/);
  assert.equal($("#ppoProgress").value, 12);
  assert.equal($("#ppoProgress").max, 50);
  await $("#startPpo").onclick();
  assert.deepEqual(requests, [["POST", "/api/ppo-training/cancel", { update: 25, run_id: 8 }]]);
  assert.equal($("#ppoRequestError").hidden, false);
  assert.match($("#ppoRequestError").textContent, /checkpoint changed/);
});

test("A blocked checkpoint disables launch and makes an already-open dialog inert", async () => {
  const { $, simulator, submit, requests } = fixture();
  $("#startPpo").onclick();
  simulator.data.ppo = { ...simulator.data.ppo, status: "failed", blocked: true, error: "Invalid save" };
  simulator.render();
  assert.equal($("#startPpo").disabled, true);
  assert.equal($("#newPpo").disabled, true);
  assert.equal($("#ppoError").textContent, "Invalid save");
  assert.equal($("#ppoError").hidden, false);
  await submit();
  assert.equal(requests.length, 0);
});

test("Fitness trend uses points, a trailing ten-update mean and a keyboard cursor", () => {
  const history = Array.from({ length: 11 }, (_, i) => ({ update: i + 1, fitness: i * 10, games: 40,
    floor: 5, bosses: 3, clears: 1, act3: 0, victories: 0, decisions: 3000, steps: 5000, retries: 1,
    entropy: 0.65, kl: 0.0012, policy_loss: -0.08, value_loss: 0.2 }));
  const { $, simulator } = fixture({ update: 11, run_id: 1, history, assessments: [
    { update: 10, valid: 48, invalid: 2, wins: 2, bosses: 7, floor: 6, kills: 3.5 },
  ] });
  assert.equal($("#ppoScore").textContent, "100.0");
  assert.equal($("#ppoMean").textContent, "55.0");
  $("#ppoPlot").onkeydown({ key: "Home", preventDefault() {} });
  simulator.render();
  assert.equal($("#ppoScore").textContent, "0.0");
  assert.equal($("#ppoMean").textContent, "0.0");
  assert.doesNotMatch($("#ppoLines").innerHTML, /NaN|undefined/);
  assert.equal($("#ppoAssessments").children[0].children[1].textContent, "2 / 48");
  assert.equal($("#ppoAssessments").children[0].children.at(-1).textContent, "2");
  assert.equal($("#ppoHistory").children[0].children[0].textContent, "11");
  assert.equal(history[0].update, 1);
});

test("Turn outcomes separate last-energy choices, pool counts and exclude missing evidence", () => {
  const run = extendedRun({ action: true, update: 3 });
  const baseline = { no_attack: 2, no_attack_defend: 1, strike_lethal: 3, lethal_defend: 1, lethal_strike: 2 };
  const evidence = { strict: 3, strict_defend: 1, strict_defend_win: 0, strict_other_win: 2,
    surplus: 0, surplus_defend: 0, surplus_defend_win: 0, surplus_other_win: 0,
    quiet: 2, quiet_defend: 1, quiet_defend_win: 1, quiet_other_win: 0 };
  const history = [baseline, { ...baseline, ...evidence },
    { ...baseline, ...evidence, strict_defend_win: 1, strict_other_win: 1 }]
    .map((behavior, i) => ({ ...run.history[0], action: true, update: i + 1, behavior }));
  const { $ } = fixture({ ...run, history });
  assert.equal($("#ppoTurns").hidden, false);
  const values = $("#ppoTurnRows").children.map((r) => r.children.map((c) => c.textContent));
  assert.deepEqual(Array.from(values[0]), ["Last energy", "2 / 6 (33.3%)", "1 / 2 (50.0%)", "3 / 4 (75.0%)"]);
  assert.deepEqual(Array.from(values[1]), ["Other possible finishes", "—", "—", "—"]);
  assert.match($("#ppoTurnNote").textContent, /2 of 3 updates/);
  assert.equal(fixture({ ...run, history: history.slice(0, 1) }).$("#ppoTurns").hidden, true);
});

function quietHistory(behaviors) {
  const run = extendedRun({ update: behaviors.length });
  const history = behaviors.map((behavior, i) => ({
    ...run.history[0], update: i + 1, behavior: { ...behavior, no_attack: behavior.quiet,
      no_attack_defend: behavior.quiet_defend },
  }));
  return fixture({ ...run, history });
}

const quietSample = {
  quiet: 12, quiet_defend: 5, quiet_only: 4, quiet_only_defend: 3, quiet_only_after: 2,
  quiet_attack: 6, quiet_attack_defend: 2, quiet_skill: 4, quiet_skill_defend: 1,
  quiet_power: 1, quiet_power_defend: 0, quiet_unknown: 1, quiet_unknown_defend: 0,
  quiet_finish: 3, quiet_finish_defend: 1, quiet_synergy: 2, quiet_synergy_defend: 2,
  quiet_alone: 1, quiet_first: 1, quiet_middle: 1, quiet_last: 2,
};

test("Quiet Defend separates legal alternatives from order and pools only complete observations", () => {
  const html = readFileSync(require.resolve("../src/web/index.html"), "utf8");
  for (const id of ["ppoQuiet", "ppoQuietCoverage", "ppoQuietSummary", "ppoQuietDetail", "ppoQuietRates", "ppoQuietOrder"])
    assert.ok(html.includes('id="' + id + '"'), id);
  const zero = Object.fromEntries(Object.keys(quietSample).map((key) => [key, 0]));
  const single = { ...zero, quiet: 1, quiet_defend: 1, quiet_only: 1, quiet_only_defend: 1, quiet_alone: 1 };
  const { $ } = quietHistory([{ quiet: 500, quiet_defend: 100 }, { ...quietSample, quiet_power: undefined },
    { ...quietSample, quiet_only_after: null }, quietSample, single]);
  assert.equal($("#ppoQuiet").hidden, false);
  assert.equal($("#ppoQuietDetail").hidden, false);
  assert.match($("#ppoQuietCoverage").textContent, /2 of 5 updates/);
  assert.match($("#ppoQuietSummary").textContent, /4 of 6.*66\.7%.*2 of (?:those )?4/);
  const bars = (id) => Object.fromEntries($(id).children.map((r) =>
    [r.children[0].textContent, r.children.slice(1, 3).map((c) => c.textContent).join(" ")]));
  assert.deepEqual(bars("#ppoQuietRates"), {
    "Another card playable": "2 / 8 25.0%", "Only Defends playable": "4 / 5 80.0%",
    "Attack available": "2 / 6 33.3%", "Other Skill available": "1 / 4 25.0%",
    "Power available": "0 / 1 0.0%", "Unclassified card available": "0 / 1 0.0%",
    "Possible Strike finish": "1 / 3 33.3%", "Possible block synergy": "2 / 2 100.0%",
  });
  assert.deepEqual(bars("#ppoQuietOrder"), {
    "Only card played": "2 / 6 33.3%", "First of several": "1 / 6 16.7%",
    "Between other plays": "1 / 6 16.7%", "Last of several": "2 / 6 33.3%",
  });
});

test("Quiet Defend explains missing history, respects the selected window and handles no plays", () => {
  const old = { quiet: 60, quiet_defend: 20 };
  const { $ } = quietHistory([quietSample, ...Array(25).fill(old)]);
  assert.match($("#ppoQuietCoverage").textContent, /1 of 26 updates/);
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  assert.equal($("#ppoQuietDetail").hidden, true);
  assert.match($("#ppoQuietCoverage").textContent, /did not record/i);
  assert.equal($("#ppoQuietSummary").textContent, "");
  const zero = Object.fromEntries(Object.keys(quietSample).map((key) => [key, 0]));
  const empty = quietHistory([{ ...zero, quiet: 3, quiet_attack: 3 }]).$;
  assert.match(empty("#ppoQuietSummary").textContent, /never chose Defend/);
  assert.equal(empty("#ppoQuietRates").children[0].children[2].textContent, "0.0%");
  assert.equal(empty("#ppoQuietRates").children[1].children[2].textContent, "—");
  assert.equal(empty("#ppoQuietOrder").children[0].children[2].textContent, "—");
  assert.match(quietHistory([zero]).$("#ppoQuietSummary").textContent, /No eligible decisions/);
  assert.equal(fixture(extendedRun()).$("#ppoQuiet").hidden, true);
});

test("Training rates pool opportunities, compare equal windows and isolate the first V8 update", () => {
  const run = extendedRun({ update: 151 });
  const history = Array.from({ length: 151 }, (_, i) => ({
    ...run.history[0], update: i + 1, action: i > 0, fitness: i ? 100 : 999,
    outcome_loss: i / 1000, replacements: i % 2,
    behavior: { no_attack: i === 150 ? 76 : 1, no_attack_defend: i === 150 ? 2 : 0,
      strike_lethal: 0, lethal_defend: 0, lethal_strike: 0, full_hp_rest_site: 1,
      full_hp_rest: 0, gold_take: 1, gold_skip: 3 },
  }));
  const { $, simulator } = fixture({ ...run, history });
  const text = (id) => $(id).children.map((row) => row.children.map((c) => c.textContent).join(" ")).join(" ");
  assert.equal($("#ppoPlot")["aria-valuemin"], "52");
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  assert.match(text("#ppoChoices"), /2 \/ 100 2.0% \+2.0 pp/);
  assert.match(text("#ppoChoices"), /Defend with a possible finish — — —/);
  assert.match(text("#ppoChoices"), /Gold taken 25 \/ 100 25.0%/);
  assert.match(text("#ppoStages"), /25 \/ 1,000 2.5%/);
  assert.match($("#ppoSample").textContent, /127–151.*1,000.*12 replacements/);
  $("#ppoMetric").value = "no_attack_defend";
  $("#ppoMetric").onchange();
  assert.equal($("#ppoScore").textContent, "2.6%");
  assert.equal($("#ppoMean").textContent, "2.4%"); // 2 / (76 + 9), not the mean of 10 percentages
  $("#ppoMetric").value = "lethal_defend";
  $("#ppoMetric").onchange();
  assert.equal($("#ppoScore").textContent, "—");
  assert.equal($("#ppoMean").textContent, "—");
  assert.doesNotMatch($("#ppoLines").innerHTML, /NaN|Infinity|undefined/);
  $("#ppoMetric").value = "gold_take";
  $("#ppoMetric").onchange();
  assert.equal($("#ppoMean").textContent, "25.0%");
  $("#ppoMetric").value = "outcome_loss";
  $("#ppoMetric").onchange();
  assert.equal($("#ppoMean").textContent, "0.1455");
  $("#ppoWindow").value = "all";
  $("#ppoWindow").onchange();
  assert.equal($("#ppoPlot")["aria-valuemin"], "2");
  $("#ppoPlot").onkeydown({ key: "Home", preventDefault() {} });
  assert.equal($("#ppoMean").textContent, "0.0010");
  simulator.data.ppo.history = history.slice(0, 2);
  simulator.data.ppo.update = 2;
  simulator.render();
  assert.equal($("#ppoTrends").hidden, true);
  assert.equal($("#ppoHistory").children.length, 1);
  assert.match($("#ppoSample").textContent, /40 games/);
});

test("Held-out trend keeps invalid panels as gaps, distinguishes zero wins and excludes older models", () => {
  const run = extendedRun({ update: 400 });
  const history = [100, 200, 300, 400].map((update) => ({ ...run.history[0], update, action: update > 100 }));
  const campaign_assessments = history.map(({ update }) => ({
    update, valid: update === 300 ? 0 : 98, invalid: update === 300 ? 100 : 2,
    clears: 0, act3: 0, victories: update <= 200 ? 2 : 0,
  }));
  const { $, simulator } = fixture({ ...run, history, campaign_assessments });
  const wins = () => $("#ppoHeldOut").children.at(-1).children;
  assert.match(wins()[1].innerHTML, /<circle/);
  assert.doesNotMatch(wins()[1].innerHTML, /NaN|Infinity|<line /);
  assert.equal(wins()[2].textContent, "0.0%");
  assert.match(wins()[3].textContent, /0 \/ 98.*2 invalid.*400/);
  simulator.data.ppo.campaign_assessments = campaign_assessments.slice(0, 3);
  simulator.render();
  assert.equal(wins()[2].textContent, "—");
  assert.match(wins()[3].textContent, /100 invalid/);
  simulator.data.ppo.campaign_assessments = campaign_assessments.slice(0, 1);
  simulator.render();
  assert.equal(wins()[2].textContent, "—");
  assert.doesNotMatch(wins()[3].textContent, /2 \/ 98/);
});

test("Test Subject progress counts measured phases only and clears when history lacks evidence", async () => {
  const t = extendedRun({ update: 100 });
  Object.assign(t.history[0], { boss2: 22, boss3: 12 });
  const boss = { act: 3, boss: "TEST_SUBJECT_BOSS", attempts: 12, wins: 2, damage_samples: 0 };
  const phases = { samples: 10, downed_once: 8, revived_once: 7, downed_twice: 4, revived_twice: 4,
    wins: 1, deaths: [3, 3, 3] };
  const report = { first: t.history[0].update, update: 100, run_id: 9, games: 80, cards: [], relics: [] };
  const { $, simulator } = fixture(t, {}, async (url) => ({ ...report, bosses: [
    url.endsWith("/25") ? boss : { ...boss, phases }] }));
  simulator.render();
  await new Promise(setImmediate);
  assert.equal($("#ppoPhases").hidden, false);
  assert.match($("#ppoPhaseSample").textContent, /10 of 12.*8.*4/);
  const bars = $("#ppoPhaseBars").children;
  assert.deepEqual(bars.map((b) => b.children[1].textContent), ["100.0%", "70.0%", "40.0%"]);
  assert.match(bars[2].children[3].textContent, /4 reached.*3 deaths.*1 won/);
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  await new Promise(setImmediate);
  assert.equal($("#ppoPhases").hidden, true);
});

test("Boss and item reports follow the active window, reject stale responses and support search", async () => {
  const t = extendedRun({ update: 100 });
  t.history = [99, 100].map((update) => ({ ...t.history[0], update, boss2: 12, boss3: 2 }));
  t.campaign_assessments = [{ update: 100, valid: 0, invalid: 100, clears: 0, act3: 0, victories: 0 }];
  const pending = [];
  const { $, simulator } = fixture(t, {}, (url) => new Promise((resolve, reject) => pending.push({ url, resolve, reject })));
  const item = { name: "IRON_WAVE", games: 3, gained: 5, wins: 1, act3: 2, held: 2, copies: 4, upgraded: 1 };
  const data = { first: 99, update: 100, run_id: 9, games: 80, cards: [item, { ...item, name: "ANGER", games: 2 }],
    relics: [{ ...item, name: "VAJRA" }], bosses: [
      { act: 2, boss: "KAISER_CRAB_BOSS", attempts: 8, wins: 4, hp: 23, deck: 25, relics: 8, damage: null, damage_samples: 0 },
      { act: 3, boss: "QUEEN_BOSS", attempts: 4, wins: 0, damage: 0, damage_samples: 2 },
    ] };
  const row = (table, i = 0) => $(table).children[i].children.map((el) => el.textContent);
  simulator.render();
  assert.equal(pending.length, 1);
  assert.equal(pending[0].url, "/api/ppo-stats/100");
  $("#ppoWindow").value = "25";
  $("#ppoWindow").onchange();
  assert.equal(pending[1].url, "/api/ppo-stats/25");
  pending[1].resolve(data);
  await new Promise(setImmediate);
  pending[0].resolve({ ...data, games: 0 });
  await new Promise(setImmediate);
  assert.equal($("#ppoReportBody").hidden, false);
  assert.match($("#ppoCoverage").textContent, /99–100.*80 games/);
  assert.deepEqual(row("#ppoBossRows"), ["Act 2 · Kaiser Crab", "4 / 8", "50.0%", "23.0", "25.0", "8.0", "—", "0"]);
  assert.equal(row("#ppoBossRows", 1)[6], "0.0%");
  assert.equal($("#ppoBossActs").children[0].children[1].textContent, "—");
  assert.equal($("#ppoBossActs").children[2].children[1].textContent, "0.0%");
  $("#ppoMetric").value = "boss3";
  $("#ppoMetric").onchange();
  assert.equal($("#ppoMean").textContent, "5.0%");
  assert.deepEqual(row("#ppoItemRows"), ["Iron Wave", "3", "3.8%", "5", "2 (66.7%)", "1 (33.3%)", "2", "4", "1"]);
  $("#ppoItemSort").value = "name";
  $("#ppoItemSort").onchange();
  assert.equal(row("#ppoItemRows")[0], "Anger");
  $("#ppoFindItem").value = "WAVE";
  $("#ppoFindItem").oninput();
  assert.equal($("#ppoItemRows").children.length, 1);
  $("#ppoRelics").onclick();
  assert.equal(row("#ppoItemRows")[0], "Vajra");
  assert.equal($("#ppoItemUpgrades").hidden, true);
  $("#ppoReportSource").value = "evaluation";
  const failed = $("#ppoReportSource").onchange();
  assert.equal(pending[2].url, "/api/ppo-stats/evaluation");
  pending[2].reject(new Error("offline"));
  await failed;
  assert.equal($("#ppoRetryReport").hidden, false);
  const stale = $("#ppoRetryReport").onclick();
  pending[3].resolve({ ...data, run_id: 12 });
  await stale;
  assert.equal($("#ppoReportBody").hidden, true);
  const retry = $("#ppoRetryReport").onclick();
  pending[4].resolve({ ...data, games: 0, invalid: 100 });
  await retry;
  assert.match($("#ppoCoverage").textContent, /0 valid games · 100 invalid/);
  assert.equal($("#ppoReportBody").hidden, true);
  assert.equal($("#ppoRetryReport").hidden, true);
});
