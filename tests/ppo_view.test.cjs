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
  assert.equal($("#trainingGenerations").valueAsNumber, 100);
  assert.match($("#trainingPreview").textContent, /4,000 .*200 /);
  await submit();
  assert.deepEqual(requests, [["POST", "/api/ppo-training", { update: 0, run_id: 0, fresh: true, updates: 100 }]]);
  assert.equal($("#startPpo").disabled, true);
  assert.equal($("#trainingLaunch").open, false);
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
