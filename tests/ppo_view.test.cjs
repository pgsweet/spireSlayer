const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(require.resolve("../src/web/benchmark.js"), "utf8");

function fixture(state = {}, response = { ok: true }) {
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
    $, show(selector, visible) { $(selector).hidden = !visible; },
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
  assert.equal($("#ppoSettings").hidden, true);
  assert.equal($("#trainingGenerations").valueAsNumber, 100);
  assert.match($("#trainingPreview").textContent, /4,000 .*200 /);
  await submit();
  assert.deepEqual(requests, [["POST", "/api/ppo-training", { update: 0, run_id: 0, fresh: true, updates: 100 }]]);
  assert.equal($("#startPpo").disabled, true);
  assert.equal($("#trainingLaunch").open, false);
});

function extendedRun(extra = {}) {
  const update = extra.update ?? 500;
  return { update, run_id: 9, status: "completed", extended: true, relic_bonus: false, campaign_interval: 100,
    history: [{ update, fitness: 200, games: 40, floor: 12, bosses: 33, clears: 28, act3: 3, victories: 1,
      decisions: 6000, steps: 9000, retries: 0, entropy: 0.6, kl: 0.001, policy_loss: -0.02, value_loss: 0.1,
      extended: true, relic_bonus: false, pickups: 80, curriculum: 8, relic_offered: 97, relic_skipped: 5 }],
    assessments: [{ update, valid: 50, invalid: 0, wins: 35, bosses: 45, floor: 15, kills: 18 }],
    campaign_assessments: [], ...extra };
}

test("V5 is opt-in for a fresh PPO run and hidden on older servers", async () => {
  for (const [attention, select] of [[undefined, true], [false, false], [false, true], [true, true]]) {
    const { $, requests, submit } = fixture({ extended: false, relic_bonus: false,
      campaign_interval: 100, campaign_assessments: [], attention });
    $("#startPpo").onclick();
    assert.equal($("#ppoAttentionSetting").hidden, attention === undefined);
    assert.equal($("#ppoAttentionNote").hidden, attention === undefined);
    assert.equal($("#ppoAttention").checked, false);
    $("#ppoAttention").checked = select;
    await submit();
    const options = { update: 0, run_id: 0, fresh: true, updates: 100, extended: true, relic_bonus: false };
    if (attention !== undefined && select) options.attention = true;
    assert.deepEqual(requests, [["POST", "/api/ppo-training", options]]);
  }
});

test("A new PPO run resets the model choice and Continue keeps the saved architecture", async () => {
  for (const attention of [false, true]) {
    const { $, requests, submit } = fixture(extendedRun({ attention }));
    assert.match($("#ppoConfig").textContent, attention ? /V5 attention/ : /V4/);
    $("#newPpo").onclick();
    assert.equal($("#ppoAttentionSetting").hidden, false);
    assert.equal($("#ppoAttention").checked, false);
    $("#ppoAttention").checked = true;
    $("#trainingLaunch").close();
    $("#startPpo").onclick();
    assert.equal($("#ppoAttentionSetting").hidden, true);
    assert.equal($("#ppoAttentionNote").hidden, true);
    assert.match($("#trainingSummary").textContent, attention ? /V5 attention/ : /V4/);
    $("#ppoAttention").checked = true;
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: false, updates: 100,
      extended: true, relic_bonus: false });
  }
});

test("Continue offers an explicit upgrade only for V5, and V6 resumes without switching models", async () => {
  for (const [attention, context, upgrade] of [[true, false, true], [false, false, false],
    [true, true, false], [true, undefined, false]]) {
    const { $, requests, submit } = fixture(extendedRun({ attention, context }));
    $("#startPpo").onclick();
    assert.equal($("#ppoContextSetting").hidden, !upgrade);
    assert.equal($("#ppoContext").checked, false);
    if (upgrade) assert.match($("#ppoContextNote").textContent, /first save/);
    if (context) assert.match($("#ppoConfig").textContent, /V6 attention.*16 later-act/);
    $("#ppoContext").checked = true;
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: false, updates: 100,
      extended: true, relic_bonus: false, ...(upgrade ? { context: true } : {}) });
  }
});

test("Only V6 can upgrade to V7, and pending campaign panels keep their old size", async () => {
  for (const [context, combat, offered] of [[false, false, false], [true, false, true],
    [true, true, false], [true, undefined, false]]) {
    const { $, requests, submit } = fixture(extendedRun({ attention: true, context, combat, update: 1000 }));
    $("#startPpo").onclick();
    assert.equal($("#ppoCombatSetting").hidden, !offered);
    assert.equal($("#ppoCombat").checked, false);
    if (offered) {
      assert.match($("#trainingPreview").textContent, /100 full campaign/);
      $("#ppoCombat").checked = true;
      $("#ppoCombat").onchange();
      assert.match($("#trainingPreview").textContent, /150 full campaign/);
    }
    if (combat) assert.match($("#ppoConfig").textContent, /V7 combat attention.*2,000.*8 Act 3/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 1000, run_id: 9, fresh: false, updates: 100,
      extended: true, relic_bonus: false, ...(offered ? { combat: true } : {}) });
  }
});

test("New V7 model selection is exclusive and the dashboard distinguishes counts from estimates", async () => {
  const state = extendedRun({ attention: true, context: true, combat: true });
  state.history[0].behavior = { lethal_defend: 2, strike_lethal: 3, gold_take: 9, gold_skip: 1,
    cheese_search: 1, cheese_gorge: 2, no_attack_defend: 0, no_attack: 4, full_hp_rest: 0, full_hp_rest_site: 0 };
  const { $, requests, submit } = fixture(state);
  assert.match($("#ppoBehavior").textContent, /possible Strike finishes 2 \/ 3.*Gold taken \/ skipped 9 \/ 1/);
  $("#newPpo").onclick();
  $("#ppoContext").checked = true;
  $("#ppoCombat").checked = true;
  $("#ppoCombat").onchange();
  assert.equal($("#ppoContext").checked, false);
  assert.match($("#trainingPreview").textContent, /4,000 training games.*100 full campaign/);
  await submit();
  assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: true, updates: 100,
    extended: true, relic_bonus: false, combat: true });
});

test("New V6 run resets stale model selections and keeps the 40-game budget", async () => {
  const { $, requests, submit } = fixture(extendedRun({ attention: true, context: true }));
  $("#newPpo").onclick();
  assert.equal($("#ppoContextSetting").hidden, false);
  $("#ppoAttention").checked = true;
  $("#ppoContext").checked = true;
  $("#ppoContext").onchange();
  assert.equal($("#ppoAttention").checked, false);
  assert.match($("#trainingPreview").textContent, /4,000 training games/);
  await submit();
  assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: true, updates: 100,
    extended: true, relic_bonus: false, context: true });
});

test("Only V7 can opt in to the one-way V8 upgrade, and V8 resumes unchanged", async () => {
  for (const [combat, action, offered] of [[false, false, false], [true, undefined, false],
    [true, false, true], [true, true, false]]) {
    const { $, requests, submit } = fixture(extendedRun({ attention: true, context: true, combat, action }));
    $("#startPpo").onclick();
    assert.equal($("#ppoActionSetting").hidden, !offered);
    assert.equal($("#ppoAction").checked, false);
    if (offered) {
      assert.equal($("#ppoActionLabel").textContent, "Upgrade to V8");
      assert.match($("#ppoActionNote").textContent, /first save/);
    }
    if (action) assert.match($("#ppoConfig").textContent, /V8.*8,000.*8 Act 3/);
    $("#ppoAction").checked = true;
    await submit();
    assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: false, updates: 100,
      extended: true, relic_bonus: false, ...(offered ? { action: true } : {}) });
  }
});

test("Fresh V8 is exclusive, budgets 100 campaigns and rejects a server capability change", async () => {
  const state = extendedRun({ attention: true, context: true, combat: true, action: false });
  const { $, requests, submit, simulator } = fixture(state);
  $("#newPpo").onclick();
  assert.equal($("#ppoActionSetting").hidden, false);
  $("#ppoCombat").checked = true;
  $("#ppoAction").checked = true;
  $("#ppoAction").onchange();
  assert.equal($("#ppoCombat").checked, false);
  assert.match($("#trainingPreview").textContent, /4,000 training games.*100 full campaign/);
  simulator.data.ppo = { ...simulator.data.ppo, action: true };
  await submit();
  assert.equal(requests.length, 0);
  assert.match($("#trainingNotice").textContent, /checkpoint changed/);
  $("#trainingLaunch").close();
  $("#newPpo").onclick();
  assert.equal($("#ppoAction").checked, false);
  $("#ppoAction").checked = true;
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
  assert.equal(rows[1].children[0].textContent, "1500 · V7");
  simulator.data.ppo.assessments.push({ ...latest, update: 1550,
    probe: { ...probe, defend_defend: .51, strike_exact: .36 } });
  simulator.render();
  assert.match($("#ppoCheckChanges").textContent, /1525.*\+6.0.*\+5.0/);
});

test("Original PPO reports omit V8 checks and the first fresh result has no invented change", () => {
  assert.equal(fixture(extendedRun()).$("#ppoChecks").hidden, true);
  const state = extendedRun({ attention: true, context: true, combat: true, action: true });
  state.assessments[0].probe = { defend_attack: .65, defend_buff: .43, defend_defend: .12,
    strike_exact: 0, strike_short: 0, two_exact: .8, two_short: .7 };
  state.history[0].behavior = { lethal_defend: 0, strike_lethal: 0, no_attack_defend: 3, no_attack: 4,
    full_hp_rest: 0, full_hp_rest_site: 0, gold_take: 2, gold_skip: 1 };
  const { $ } = fixture(state);
  assert.equal($("#ppoCheckChanges").hidden, true);
  assert.equal($("#ppoCheckRows").children.length, 1);
  assert.match($("#ppoBehavior").textContent, /without an attack 3 \/ 4 \(75.0%\)/);
  assert.doesNotMatch($("#ppoBehavior").textContent, /NaN|Infinity|Cheese/);
});

test("A server change while choosing an attention model requires a fresh dialog", async () => {
  const { $, simulator, requests, submit } = fixture(extendedRun({ attention: false }));
  $("#newPpo").onclick();
  $("#ppoAttention").checked = true;
  simulator.data.ppo = extendedRun();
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

test("A legacy PPO checkpoint offers 1,000 more updates and budgets both future evaluations", async () => {
  const saved = extendedRun({ extended: false });
  delete saved.history[0].extended;
  const { $, requests, submit } = fixture(saved);
  assert.equal($("#ppoHistory").children[0].children[5].textContent, "5 / 97");
  $("#startPpo").onclick();
  assert.equal($("#ppoSettings").hidden, false);
  assert.equal($("#ppoExtended").checked, true);
  assert.equal($("#ppoRelicBonus").checked, false);
  assert.equal($("#trainingGenerations").valueAsNumber, 1000);
  assert.equal($("#trainingTarget").textContent, "Target: 1500");
  assert.match($("#trainingPreview").textContent, /40,000 training games.*2,000 Act 1.*500 full campaign/);
  await submit();
  assert.deepEqual(requests[0][2], { update: 500, run_id: 9, fresh: false, updates: 1000,
    extended: true, relic_bonus: false });
});

test("PPO respects the remaining budget and starts a fresh run without inheriting a pending evaluation", () => {
  const legacy = extendedRun({ update: 2475, extended: false });
  delete legacy.history[0].extended;
  const { $ } = fixture(legacy);
  $("#startPpo").onclick();
  assert.equal($("#trainingGenerations").valueAsNumber, 25);
  assert.match($("#trainingPreview").textContent, /1,000 training games.*50 Act 1.*50 full campaign/);
  const fresh = fixture(extendedRun({ update: 2500, assessments: [], relic_bonus: true }));
  fresh.$("#newPpo").onclick();
  assert.equal(fresh.$("#ppoRelicBonus").checked, false);
  assert.match(fresh.$("#trainingPreview").textContent, /4,000 training games.*200 Act 1.*50 full campaign/);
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
    assert.match($("#trainingPreview").textContent, enabled ? /50 full campaign/ : /0 full campaign/);
    await submit();
    assert.deepEqual(requests[0][2], { update: 0, run_id: 0, fresh: true, updates: 100,
      extended: enabled, relic_bonus: enabled });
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
  assert.match($("#trainingPreview").textContent, /250 Act 1.*100 full campaign/);
  simulator.data.ppo = { ...saved, campaign_assessments: [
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
  const { $, simulator, requests, submit } = fixture({ run_id: 3, update: 25, status: "cancelled" });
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
  assert.deepEqual(requests[0][2], { update: 26, run_id: 3, fresh: false, updates: 24 });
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
  const { $, requests } = fixture({ update: 2500, run_id: 3, status: "cancelled", assessments: [{ update: 2475 }] });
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
