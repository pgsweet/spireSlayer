"use strict";

// This script loads before app.js, which owns routing, connection state and polling.
// The baseline is a checkpoint even if generation one never finished.
const hasCheckpoint = (t) => t.before != null || t.generation > 0;
const holdoutDue = (t) => t.validated_generation < t.generation;
const ppoAssessmentDue = (t) => t.update > 0 && t.update % t.interval === 0 &&
  t.assessments.at(-1)?.update !== t.update;
// A pending evaluation belongs to the saved batch, even if the next batch changes settings.
const ppoCampaignDue = (t) => t.history.at(-1)?.extended && t.update % t.campaign_interval === 0 &&
  t.campaign_assessments.at(-1)?.update !== t.update;
const finalPpoAssessment = (t) => t.update === t.limit && (ppoAssessmentDue(t) || ppoCampaignDue(t));
const ppoObjectives = {
  v8: { version: "V8", rate: 0.0001, note: "Predict HP loss and enemy defeats after each action and turn." },
  slow: { version: "V8", rate: 0.00003, note: "Keep the V8 policy and predictions with smaller learning steps." },
  v9: { version: "V9", rate: 0.00006,
    note: "V9 predicts longer-term outcomes for the chosen action, encourages exploration of legal choices and penalizes policy drift." },
  v10: { version: "V10", rate: 0.00003,
    note: "V10 weighs numeric details like HP for every choice. It replays rest sites and later elite, boss and deck decisions." },
  weighted: { version: "V10", rate: 0.00003,
    note: "Weighted replay gives more credit to unexpected wins in verified comparisons and limits abrupt policy changes." },
  focused: { version: "V10", rate: 0.00003,
    note: "Focused replay uses verified replay outcomes for an extra small adjustment to numeric attention." },
  tactical: { version: "V10", rate: 0.00003,
    note: "Tactical replay compares combat choices, including Act 3 boss fights, and tracks how deck choices affect later outcomes." },
  coverage: { version: "V10", rate: 0.00003,
    note: "Coverage replay samples low enemy HP and later card choices. It learns from verified differences in HP loss and fight length without move labels." },
  forecast: { version: "V10", rate: 0.00003,
    note: "Experimental Forecast replay compares combat outcomes with the model’s predicted chance of winning the fight this turn." },
  boss_replay: { version: "V10", rate: 0.00003,
    note: "Boss replay keeps Forecast’s outcome credit. Half the replay budget targets Act 3 boss decisions on average, including later choices. This leaves fewer card reward comparisons. No moves are ranked in advance." },
  balanced_replay: { version: "V10", rate: 0.00003,
    note: "Balanced replay keeps 12 attempts per update. It compares more Act 2–3 card rewards than Boss replay while keeping extra practice on later Act 3 boss turns. Only observed outcomes determine credit." },
};
const replayModes = ["balanced_replay", "boss_replay", "forecast", "coverage", "tactical", "focused", "weighted"];
const savedObjective = (t) => replayModes.find((key) => t[key] === true) ??
  (t.v10 ? "v10" : t.slow ? "slow" : t.v9 ? "v9" : "v8");
const ppoVersion = (t) => ppoObjectives[savedObjective(t)].version;
const ppoModel = (t) => {
  if (!t.action) return "Earlier checkpoint";
  if (t.balanced_replay) return "V10 numeric attention · Balanced replay";
  if (t.boss_replay) return "V10 numeric attention · Boss replay";
  if (t.forecast) return "V10 numeric attention · Forecast replay";
  if (t.coverage) return "V10 numeric attention · Coverage replay";
  if (t.tactical) return "V10 numeric attention · Tactical replay";
  if (t.focused) return "V10 numeric attention · Focused replay";
  if (t.weighted) return "V10 numeric attention · Weighted replay";
  if (t.v10) return "V10 numeric attention · Targeted replay";
  if (t.slow) return "V8 action and turn outcomes · Lower rate";
  if (t.v9) return "V9 training · V8 policy for Live Play";
  if (t.turn) return "V8 action and turn outcomes";
  return t.turn === false ? "V8 · turn prediction upgrade on next save" : "V8 action outcomes";
};
// The server can still read older checkpoints. Only combat attention can upgrade directly.
const supportsV8 = (t) => typeof t.action === "boolean" && typeof t.extended === "boolean";
const canTrainV8 = (t, fresh) => supportsV8(t) && (fresh || t.action || t.combat === true);
const supportsV9 = (t) => typeof t.v9 === "boolean" && typeof t.mixed === "boolean";
const supportsV10 = (t) => supportsV9(t) && typeof t.v10 === "boolean" && typeof t.slow === "boolean";
const supportsReplay = (t, key) => supportsV10(t) && typeof t[key] === "boolean";
const canWarmStart = (t) => t.update > 0 && (t.mixed === false || supportsV9(t)) && t.action && t.extended &&
  t.status !== "running" && !t.blocked;
const mixedSchedule = "20 Overgrowth and 20 Underdocks games per update, drawn uniformly from 8,000 maps";

function usesMixedTraining({ training, fresh, warm }) {
  if (!fresh) return !!training.mixed;
  return warm || (typeof training.mixed === "boolean" && $("#ppoEnvironment").value === "mixed");
}

function availableObjective(t, warm, key) {
  if (key === "boss_replay" || key === "balanced_replay") return warm && t.mixed === true && t.v10 === true &&
    supportsReplay(t, key) && t[key + "_targets_per_update"] === 12;
  return Object.hasOwn(ppoObjectives, key) && (!replayModes.includes(key) || supportsReplay(t, key)) &&
    (!warm || !t.v10 || ppoObjectives[key].version === "V10");
}

function launchObjective({ training: t, fresh, warm }, mixed) {
  if (!fresh) return savedObjective(t);
  if (!mixed) return "v8";
  if (supportsV10(t)) {
    const key = $("#ppoObjective").value;
    return availableObjective(t, warm, key) ? key : null;
  }
  // A running dashboard can serve newer assets before the server restarts.
  return supportsV9(t) && $("#ppoV9").checked ? "v9" : "v8";
}

// The server resolves this single previous policy. Never post an arbitrary source run or digest.
function previousPolicy(t, objective = $("#ppoObjective").value) {
  const p = t.parent_policy;
  if (!t.mixed || !t.v10 || !["coverage", "forecast"].includes(objective) || !supportsReplay(t, objective)) return null;
  return Number.isSafeInteger(p?.run_id) && p.run_id > 0 && p.run_id !== t.run_id &&
    Number.isSafeInteger(p.update) && p.update > 0 && /^[a-f0-9]{64}$/.test(p.actor_sha256) ? p : null;
}

// The comparison was made on this specific run. A different run can
// still use Balanced replay manually with its own choice of source.
const balancedSource = { run_id: 823134075269537, update: 2400 };

function overnightObjective(t) {
  if (!canWarmStart(t) || t.status !== "completed" || ppoAssessmentDue(t) || ppoCampaignDue(t)) return null;
  if (t.tactical && t.forecast === false && previousPolicy(t, "forecast")) return "forecast";
  const latest = t.history.at(-1);
  if (t.boss_replay === true && t.balanced_replay === false && t.run_id === balancedSource.run_id &&
      t.update === 2500 && t.limit >= t.update && latest?.update === t.update && latest.action === true &&
      availableObjective(t, true, "balanced_replay") &&
      livePpoSnapshots(t).some((s) => s.update === balancedSource.update)) return "balanced_replay";
  if (t.forecast === true && t.boss_replay === false && t.update === 2500 && t.limit >= t.update &&
      t.run_id && latest?.update === t.update && latest.action === true &&
      availableObjective(t, true, "boss_replay")) return "boss_replay";
  return null;
}

function warmStartOptions(t, selected) {
  const options = livePpoSnapshots(t).map(({ update }) => {
    const option = actNode("option", "Update " + fmt(update) + (update === t.update ? " · Latest" : ""));
    option.value = update;
    return option;
  });
  const previous = previousPolicy(t);
  if (previous) {
    const option = actNode("option", "Previous run · " + fmt(previous.update));
    option.value = "parent";
    options.push(option);
  } else if (selected === "parent") selected = "";
  // Changing the objective must never silently substitute a different policy.
  if (!selected) {
    const prompt = actNode("option", "Choose an update");
    prompt.value = "";
    prompt.disabled = true;
    options.unshift(prompt);
  }
  $("#ppoFrom").replaceChildren(...options);
  $("#ppoFrom").value = selected;
}

function validWarmSource(t, training) {
  const value = $("#ppoFrom").value;
  if (value !== "parent") return livePpoSnapshots(t).some((h) => h.update === Number(value));
  const previous = previousPolicy(t);
  return previous && ["run_id", "update", "actor_sha256"].every((key) => previous[key] === training.parent_policy?.[key]);
}

function warmStartSummary(t) {
  const from = supportsV9(t) ? $("#ppoFrom").value : t.update;
  const previous = from === "parent" ? previousPolicy(t) : null;
  const update = previous?.update ?? Number(from);
  if (!update) return "Choose a source checkpoint for this warm start.";
  const run = previous ? " of run " + previous.run_id : "";
  return `Copy the policy from update ${fmt(update)}${run}. Reset the optimizer and value predictions, then start at update 1.`;
}

function ppoLaunchSummary({ training: t, fresh, warm }, mixed, objective) {
  const { version, rate, note } = ppoObjectives[objective];
  const picker = mixed && supportsV10(t);
  const legacy = fresh && mixed && supportsV9(t) && !picker;
  show("#ppoV9Label", legacy);
  $("#ppoV9").disabled = !legacy;
  show("#ppoObjectiveLabel", picker);
  show("#ppoObjectiveNote", picker);
  $("#ppoObjective").disabled = !picker || !fresh || (warm && t.v10 && !replayModes.some((key) => supportsReplay(t, key)));
  $("#ppoObjectiveNote").textContent = `Learning rate ${fresh ? rate : t.learning_rate ?? rate}. ${note}`;
  $("#trainingLaunchTitle").textContent = warm ? "Warm start " + version : fresh ? "New " + version + " run"
    : t.action ? "Continue " + version + " training" : "Upgrade to V8";
  let summary = warm ? warmStartSummary(t)
    : fresh && (picker || objective === "v9")
    ? "Start with new policy weights."
    : fresh
    ? "Start a V8 policy with new weights. It learns to predict HP loss and enemy defeats after each combat action."
    : !t.action
    ? `Keep the weights and optimizer history from update ${fmt(t.update)}. After the first save, this run can only continue in V8.`
    : `Resume ${version} training with the saved policy and optimizer at update ${fmt(t.update)}.`;
  if (objective === "v9") summary += " V9 training keeps the V8 policy format for Live Play.";
  if (fresh && t.update) summary += " After the first save, Continue opens this new run. Earlier runs stay on disk.";
  $("#trainingSummary").textContent = summary;
  $("#ppoEnvironmentNote").textContent = (mixed
    ? `One prior run with varied rewards. ${mixedSchedule}. No relic bonus.`
    : "Zero prior runs. Overgrowth only, with repeated introductory card rewards.") +
    (!picker && objective === "v9" ? " " + note : "");
}

function ppoControls(t) {
  const final = finalPpoAssessment(t);
  const saved = t.update > 0;
  const limit = t.update >= t.limit;
  trainingControls("Ppo", t, saved, limit, final);
  $("#newPpoLabel").textContent = supportsV9(t) ? "New run" : "New V8 run";
  const start = $("#startPpo");
  const warm = canWarmStart(t);
  show("#warmPpo", warm);
  $("#warmPpo").disabled = !warm || $("#newPpo").disabled;
  const overnight = overnightObjective(t);
  show("#overnightPpo", !!overnight);
  $("#overnightPpo").disabled = !overnight || $("#newPpo").disabled;
  const note = $("#ppoLaunchNote");
  let message = "";
  show("#startPpo", true);
  if (t.status !== "running" && !t.blocked) {
    if (!supportsV8(t)) {
      $("#newPpo").disabled = true;
      if (!final) start.disabled = true;
      message = "Restart the dashboard server to enable V8 training.";
    } else if (warm && supportsV10(t)) {
      message = t.v10 && replayModes.some((key) => key !== "weighted" && supportsReplay(t, key))
        ? "Warm start copies a V10 policy into the replay mode you choose."
        : t.v10 && supportsReplay(t, "weighted") ? "Warm start copies a V10 policy into Targeted replay or Weighted replay."
        : t.v10 ? "Warm start copies a V10 policy into a new V10 learner."
        : "Warm start copies a saved policy into V8, V9 or V10 training.";
      if (!limit) message += " Continue keeps the current training settings.";
      if (overnight === "forecast") message += " Overnight preset opens Forecast replay with the previous run’s policy.";
      if (overnight === "boss_replay") message += " Overnight preset opens Boss replay with this run’s latest policy.";
      if (overnight === "balanced_replay")
        message += " Overnight preset opens Balanced replay from update " + fmt(balancedSource.update) + ".";
    } else if (warm && supportsV9(t)) {
      message = "Warm start copies a saved policy into V8 or experimental V9 training.";
      if (!limit) message += " Continue keeps the current training settings.";
    } else if (warm) {
      message = "Warm start is recommended for varied rewards in both areas.";
      if (!limit) message += " Continue keeps the original player history.";
    } else if (saved && !limit) {
      if (!canTrainV8(t, false)) {
        show("#startPpo", false);
        message = "This checkpoint cannot upgrade directly. Start a new V8 run to keep training.";
      } else if (!t.action) start.innerHTML = icon("play") + "Upgrade to V8";
    }
  }
  if (!message && t.mixed === undefined && t.status !== "running" && !t.blocked)
    message = "Restart the dashboard server to enable returning-player training.";
  note.textContent = message;
  show("#ppoLaunchNote", !!message);
}

function ppoBudget(t, start, target, extended, objective) {
  const count = (interval) => Math.floor(target / interval) - Math.floor(start / interval);
  const games = fmt((target - start) * t.games_per_update);
  const v10 = ppoObjectives[objective].version === "V10";
  const targets = ["balanced_replay", "boss_replay", "forecast", "coverage", "tactical"].includes(objective)
    ? t[objective + "_targets_per_update"] : t.replay_targets_per_update;
  const replays = v10 && targets ? ` · up to ${fmt((target - start) * targets)} targeted replays` : "";
  const act1 = count(t.interval) + (start && ppoAssessmentDue(t) ? 1 : 0);
  const panels = (start && ppoCampaignDue(t) ? 1 : 0) + (extended ? count(t.campaign_interval) : 0);
  const campaigns = panels * 100;
  const rotating = v10 && t.generalization_interval
    ? count(t.generalization_interval) + (start && ppoCampaignDue(t) && start % t.generalization_interval === 0 ? 1 : 0) : 0;
  return `${games} training games${replays} · ${fmt(act1 * 50)} Act 1 tests · ${fmt(campaigns)} full campaign tests` +
    (rotating ? ` · ${fmt(rotating * 100)} rotating map tests.` : ".");
}

function ppoSettings(t, extended, bonus) {
  return typeof t.extended === "boolean" ? { extended, relic_bonus: extended && bonus } : {};
}

const itemName = (id) => id.replace(/_IRONCLAD$/, "").replace(/^NEOWS_/, "NEOW'S_")
  .toLowerCase().split("_").filter(Boolean).map(title).join(" ") || id;
// A nonlinear scale keeps the two-room milestones distinct on the full Act 1 ramp.
const progressStops = [
  [0, "#f46469"], [20, "#fa904d"], [40, "#f4bd50"],
  [65, "#efdc62"], [90, "#bedc65"], [100, "#52ce85"],
];

function trialProgress(r) {
  if (!r) return null;
  if (r.outcome === "victory") return 100;
  if (r.act_count || r.acts) {
    // Preserve the existing scale but reserve 100% for a win on longer maps too.
    const depth = r.act_count ? r.depth : r.acts.reduce((n, a) => n + a.route.length, 0);
    return Math.min(99, 100 * (depth - 1) / 48);
  }
  if (r.outcome === "boss_clear") return 100;
  if (r.outcome === "death") {
    const row = r.route?.at(-1)?.row;
    if (!Number.isInteger(row) || row < 1 || row > 16) return null;
    // Entering the boss room is not the same as defeating it.
    return row <= 3 ? (row - 1) * 20 : 40 + (row - 3) * 50 / 13;
  }
  if (r.first_won === false) return 0;
  if (r.first_won === true && typeof r.second_won === "boolean") return r.second_won ? 40 : 20;
  return null;
}

function progressColor(value) {
  const i = progressStops.findIndex(([stop]) => stop >= value);
  const [end, color] = progressStops[i];
  if (value === end) return color;
  const [start, previous] = progressStops[i - 1];
  return `color-mix(in srgb, ${previous}, ${color} ${100 * (value - start) / (end - start)}%)`;
}

function outcome(r) {
  const act = r?.acts?.length ?? r?.act_count;
  if (act) return r.outcome === "victory" ? "Act 3 boss defeated"
    : "Lost in Act " + act + " · Row " + r.route.at(-1).row;
  const value = trialProgress(r);
  if (value == null) return "Pending";
  if (value === 100) return "Act 1 boss defeated";
  if (r.outcome === "death") return "Lost on row " + r.route.at(-1).row;
  return r.second_won ? "Won both fights" : r.first_won ? "Lost fight 2" : "Lost fight 1";
}

function trialStyle(r) {
  const value = trialProgress(r);
  return value == null ? "" : `style="--progress-color:${progressColor(value)}"`;
}

// Display only. The policy never sees these descriptions or trial results.
function itemEffect(id, upgrades = 0) {
  const plus = upgrades === 1;
  const effects = {
    STRIKE_IRONCLAD: plus ? "Deals 9 damage." : "Deals 6 damage.",
    DEFEND_IRONCLAD: plus ? "Adds 8 Block." : "Adds 5 Block.",
    BASH: plus ? "Deals 10 damage and applies 3 Vulnerable." : "Deals 8 damage and applies 2 Vulnerable.",
    SETUP_STRIKE: plus ? "9 damage and 4 Strength this turn." : "7 damage and 3 Strength this turn.",
    BLOOD_WALL: plus ? "Trades 2 HP for 20 Block." : "Trades 2 HP for 16 Block.",
    TREMBLE: plus ? "Applies 4 Vulnerable." : "Applies 3 Vulnerable.",
    BURNING_BLOOD: "Restores 6 HP after combat.",
    BRAND: plus ? "Lose 1 HP and exhaust a card for 2 Strength." : "Lose 1 HP and exhaust a card for 1 Strength.",
    BREAKTHROUGH: plus ? "1 HP for 13 damage to all enemies." : "1 HP for 9 damage to all enemies.",
    INFLAME: plus ? "Adds 3 Strength." : "Adds 2 Strength.",
    ANGER: "Attacks and creates another copy in the discard pile.",
    CINDER: "Attacks and exhausts a random card.",
    POOR_SLEEP: "Unplayable curse that stays in hand.",
    CLUMSY: "Unplayable curse with Ethereal.",
    GUILTY: "Unplayable curse that leaves the deck after five combats.",
    FASTEN: "Increases the Block granted by Defend cards.",
    NEOWS_FURY: "Attacks and retrieves cards from the discard pile. Exhausts.",
    NEOWS_TORMENT: "Adds Neow's Fury to the deck.",
    NEOWS_SACRIFICE: "Grants Ambergris and adds the Guilty curse.",
    ARCANE_SCROLL: "Grants a random rare card.",
    DISMANTLE: "Attacks twice against a Vulnerable enemy.",
    DARK_SHACKLES: plus ? "Reduces Strength by 15 for one turn." : "Reduces Strength by 9 for one turn.",
    TAUNT: "Grants Block and inflicts Vulnerable.",
    IRON_WAVE: "Blocks and deals damage.",
    STOMP: "Hits all enemies. Costs less for each attack played this turn.",
    HAVOC: "Plays the top card, then exhausts it.",
    SHRUG_IT_OFF: "Grants Block and draws a card.",
    THUNDERCLAP: "Damages all enemies and applies Vulnerable.",
    BODY_SLAM: "Converts the current Block value into attack damage.",
    HAPPY_FLOWER: "Provides an extra energy every third turn.",
    GORGET: "Begins combat with 4 Plating.",
    PETRIFIED_TOAD: "Provides a Potion-Shaped Rock at combat start.",
    CLOAK_CLASP: "Adds 1 Block per remaining hand card at turn end.",
    PEAR: "Increases maximum HP by 10.",
    CHOSEN_CHEESE: "Adds 1 maximum HP after combat.",
  };
  return upgrades <= 1 && Object.hasOwn(effects, id) ? effects[id] : "Effect unavailable";
}

function inventory(t, trial) {
  if (!trial) return "<p>Awaiting trial results</p>";
  const plus = trial.card_upgrades > 0;
  const entry = (id, count, reward = false) =>
    `<div class="item${reward ? " reward" : ""}"><b>${count > 1 ? count + " &times; " : ""}${itemName(id)}${reward && plus ? "+" : ""}</b>
    <span>${itemEffect(id, reward ? trial.card_upgrades : 0)}</span></div>`;
  const cards = Object.entries(t.starter.cards);
  const size = cards.reduce((n, [, count]) => n + count, 0) + Number(!!trial.card_taken);
  return `<div class="row"><strong>${trial.seed} · Draw ${trial.draw_seed}</strong><span>${outcome(trial)}</span></div>
    <h3>Deck · ${size} cards</h3>
    ${trial.card_taken ? entry(trial.card_taken, 1, true) : ""}
    ${cards.map(([id, count]) => entry(id, count)).join("")}
    <h3>Relics</h3>${t.starter.relics.map((id) => entry(id, 1)).join("")}`;
}

const simulator = {
  data: null,
  mode: "act",
  selected: null,
  network: 0,
  trainingNetwork: 0,
  trial: null,
  generation: "",
  sending: false,
  submitted: null,
  get locked() {
    return this.sending || this.data === this.submitted || !$("#problem").hidden;
  },
  beginRequest() {
    this.sending = true;
    $("#liveLaunch").disabled = true;
    $("#testChampion").disabled = true;
    $("#startAct").disabled = true;
    $("#newAct").disabled = true;
    $("#startPpo").disabled = true;
    $("#newPpo").disabled = true;
    $("#warmPpo").disabled = true;
    $("#overnightPpo").disabled = true;
    $("#startTraining").disabled = true;
    $("#newTraining").disabled = true;
    $("#startBench").disabled = true;
  },
  finishRequest() {
    // A poll may have rendered during the POST. Wait for a newer snapshot.
    this.submitted = this.data;
    this.sending = false;
    refresh();
  },
  url() {
    if (this.mode === "ppo") return "/api/benchmarks";
    if (this.mode === "act" && this.data?.act)
      return "/api/benchmarks" + (actView.generation ? "?act_generation=" + actView.generation : "");
    return "/api/benchmarks" + (this.selected ? "/" + this.selected : "") +
      (this.generation ? "?generation=" + this.generation : "");
  },
  openLaunch(fresh, kind = "training", { warm = false, overnight = false } = {}) {
    const t = this.data[kind];
    const act = kind === "act";
    const ppo = kind === "ppo";
    if (ppo && !canTrainV8(t, fresh)) return;
    if (warm && (!ppo || !fresh || !canWarmStart(t) || this.locked || this.data.busy)) return;
    const preset = overnight && warm ? overnightObjective(t) : null;
    if (overnight && !preset) return;
    const upgrade = ppo && !fresh && !t.action;
    const replacing = fresh && (ppo ? t.update > 0 : act ? t.run_id !== 0 : hasCheckpoint(t));
    const start = fresh ? 0 : ppo ? t.update : t.generation;
    const max = t.limit - start;
    this.launch = { training: t, fresh, kind, warm, overnight };
    $("#trainingUnit").textContent = ppo ? "Updates" : "Generations";
    if (!ppo) $("#trainingLaunchTitle").textContent = act
      ? fresh ? "New campaign" : "Continue campaign"
      : fresh ? "New simulator run" : "Continue training";
    const summary = $("#trainingSummary");
    if (ppo) {
      for (const key of Object.keys(ppoObjectives)) {
        const option = $("#ppoObjective option[value=" + key + "]");
        if (option) option.disabled = option.hidden = fresh ? !availableObjective(t, warm, key) : key !== savedObjective(t);
      }
      $("#ppoObjective").value = preset ?? (fresh && !warm ? "v8" : savedObjective(t));
      const choose = warm && supportsV9(t);
      show("#ppoFromLabel", choose);
      $("#ppoFrom").disabled = !choose;
      if (choose) warmStartOptions(t, preset === "forecast" ? "parent"
        : preset === "balanced_replay" ? balancedSource.update : t.update);
    } else if (act && replacing)
      summary.textContent = "Start with a fresh population? The first save replaces your generation " + t.generation + " checkpoint.";
    else if (replacing)
      summary.textContent =
        "Start with a fresh population? The generation " + t.generation +
        " checkpoint will be archived when the new baseline is saved.";
    else if (fresh) summary.textContent = "Start with a fresh population.";
    else if (act && t.legacy) summary.textContent = legacyContinuation;
    else summary.textContent = "Add generations to the checkpoint at generation " + t.generation + ".";
    const settings = act && fresh && !!t.schedule;
    show("#ppoSettings", ppo);
    if (ppo) {
      const environment = $("#ppoEnvironment");
      show("#ppoEnvironmentLabel", typeof t.mixed === "boolean");
      environment.disabled = !fresh || warm;
      environment.value = (fresh ? typeof t.mixed === "boolean" : t.mixed) ? "mixed" : "original";
      $("#ppoV9").checked = !!t.v9;
      $("#ppoExtended").checked = fresh || t.extended;
      $("#ppoRelicBonus").checked = !fresh && t.relic_bonus;
    }
    show("#campaignSettings", settings);
    if (settings) {
      $("#actSize").value = "50";
      $("#actAdaptive").checked = true;
      $("#actEmbeddings").checked = true;
      // The dashboard serves static files from disk even before its next restart.
      const supportsCurriculum = typeof t.reward_curriculum === "boolean";
      show("#curriculumSetting", supportsCurriculum);
      show("#curriculumNote", supportsCurriculum);
      $("#actCurriculum").checked = supportsCurriculum;
      const supportsHybrid = supportsCurriculum && typeof t.hybrid === "boolean";
      show("#hybridSetting", supportsHybrid);
      show("#hybridNote", supportsHybrid);
      $("#actHybrid").checked = false;
    }
    if (act && !fresh && t.schedule) summary.textContent += " " + campaignConfig(t) + ".";
    if (act && !fresh && t.upcoming?.length)
      summary.textContent += t.upcoming.length > 2 ? ` Next generation uses ${t.upcoming.length} maps.`
        : " Next maps: " + t.upcoming.join(" and ") + ".";
    $("#trainingRange").textContent = "(1 to " + max + ")";
    const input = $("#trainingGenerations");
    input.max = max;
    // Keep the phone keyboard closed when reviewing the prefilled run.
    input.autofocus = !overnight;
    input.value = Math.min(overnight ? 2500 : ppo ? 100 : settings ? 500 : 5, max);
    show("#continuationOptions", act || ppo);
    show("#add400", act && !settings);
    $("#add400").disabled = max < 400;
    input.oninput = () => {
      const target = start + input.valueAsNumber;
      $("#trainingTarget").textContent = input.validity.valid ? "Target: " + target : "";
      const preview = (ppo || (act && t.schedule)) && input.validity.valid;
      show("#trainingPreview", preview);
      if (ppo) {
        const mixed = usesMixedTraining(this.launch);
        show("#ppoOriginalSettings", !mixed);
        $("#ppoExtended").disabled = mixed;
        if (mixed) $("#ppoExtended").checked = true;
        const extended = $("#ppoExtended").checked;
        $("#ppoRelicBonus").disabled = mixed || !extended;
        if (mixed || !extended) $("#ppoRelicBonus").checked = false;
        const objective = launchObjective(this.launch, mixed);
        if (!objective) return this.updateLaunch();
        ppoLaunchSummary(this.launch, mixed, objective);
        if (preview) $("#trainingPreview").textContent = ppoBudget(t, start, target, extended, objective);
        return;
      }
      const options = settings ? this.trainingOptions() : t;
      const adaptive = options.adaptive;
      const schedule = fresh ? t.fresh_schedule ?? t.schedule : t.schedule;
      if (settings) {
        $("#actCurriculum").disabled = !options.embeddings;
        $("#actHybrid").disabled = !options.reward_curriculum;
        $("#seedSchedule").textContent = adaptive
          ? schedule.map(([end, count], i) =>
            `${count} maps in generations ${i ? schedule[i - 1][0] + 1 : 1}–${end}`).join(", ") + "."
          : "2 maps per generation. Every network plays the same two maps, which rotate each generation.";
      }
      if (!preview) return;
      const size = campaignSize(options);
      const trials = campaignTrials(schedule, size, adaptive, start, target);
      const due = start > 0 && start % t.interval === 0 && !t.measurements?.some((s) => s.generation === start);
      const checks = Math.floor(target / t.interval) - Math.floor(start / t.interval) + Number(due);
      const budget = options.hybrid
        ? `${fmt((target - start) * size * 2)} practice trials · ${fmt(trials)} scored trials`
        : `${fmt(trials)} training trials`;
      $("#trainingPreview").textContent = `${budget} · ${checks} Act 1 assessment${checks === 1 ? "" : "s"}. ` +
        (fresh || t.selective ? `${fmt((target - start) * 20)} qualification trials. ` : "") +
        `Every ${t.interval} generations, the frozen champion plays 50 unseen maps.`;
    };
    $("#actAdaptive").onchange = input.oninput;
    $("#actEmbeddings").onchange = input.oninput;
    $("#actCurriculum").onchange = input.oninput;
    $("#actHybrid").onchange = input.oninput;
    $("#ppoExtended").onchange = input.oninput;
    $("#ppoEnvironment").onchange = input.oninput;
    $("#ppoObjective").onchange = () => {
      if (warm && supportsV9(t)) warmStartOptions(t, $("#ppoFrom").value);
      input.oninput();
      this.updateLaunch();
    };
    $("#ppoV9").onchange = input.oninput;
    $("#ppoFrom").onchange = () => { input.oninput(); this.updateLaunch(); };
    $("#actSize").onchange = input.oninput;
    $("#add400").onclick = () => {
      input.value = 400;
      input.oninput();
    };
    input.oninput();
    $("#confirmTraining").textContent = warm ? "Start new run from policy" : upgrade ? "Upgrade and train"
      : replacing ? "Start new run" : fresh ? "Start training" : "Continue training";
    $("#trainingLaunch").showModal();
    this.updateLaunch();
  },
  trainingOptions() {
    const { training, fresh, kind, warm } = this.launch;
    if (kind === "ppo") {
      const mixed = usesMixedTraining(this.launch);
      const options = { fresh, kind, updates: $("#trainingGenerations").valueAsNumber,
        ...ppoSettings(training, mixed || $("#ppoExtended").checked, !mixed && $("#ppoRelicBonus").checked) };
      if (fresh && mixed) Object.assign(options, { mixed: true, attention: true });
      if (fresh && mixed && supportsV9(training)) {
        const objective = launchObjective(this.launch, mixed);
        if (objective !== "v8") options[objective] = true;
        else if (warm) options.v9 = false;
        if (warm && $("#ppoFrom").value === "parent") options.from_parent = true;
        else if (warm && Number($("#ppoFrom").value) !== training.update) options.from_update = Number($("#ppoFrom").value);
      }
      if (warm) options.warm = true;
      // Every new objective requires the action model. Older policies can migrate once.
      if (fresh || !training.action) options.action = true;
      return options;
    }
    const options = { fresh, kind, generations: $("#trainingGenerations").valueAsNumber };
    if (kind === "act" && fresh && training.schedule) {
      options.population_size = Number($("#actSize").value);
      options.adaptive = $("#actAdaptive").checked;
      options.embeddings = $("#actEmbeddings").checked;
      if (typeof training.reward_curriculum === "boolean")
        options.reward_curriculum = options.embeddings && $("#actCurriculum").checked;
      if (typeof training.hybrid === "boolean" && typeof options.reward_curriculum === "boolean")
        options.hybrid = options.reward_curriculum && $("#actHybrid").checked;
    }
    return options;
  },
  updateLaunch() {
    if (!$("#trainingLaunch").open) return;
    const { training, fresh, kind, warm } = this.launch;
    const t = this.data?.[kind];
    let notice = "";
    if (!$("#problem").hidden) notice = "Disconnected. Waiting for an update.";
    else if (warm && supportsV9(training) && !$("#ppoFrom").value) notice = "Choose a source checkpoint.";
    else if (
      !t ||
      (kind === "ppo" && (t.blocked || !canTrainV8(t, fresh) || t.extended !== training.extended ||
        t.relic_bonus !== training.relic_bonus || t.attention !== training.attention || t.context !== training.context ||
        t.combat !== training.combat || t.action !== training.action || t.mixed !== training.mixed || t.v9 !== training.v9 ||
        t.v10 !== training.v10 || t.weighted !== training.weighted || t.focused !== training.focused ||
        t.tactical !== training.tactical || t.tactical_targets_per_update !== training.tactical_targets_per_update ||
        t.coverage !== training.coverage || t.coverage_targets_per_update !== training.coverage_targets_per_update ||
        t.forecast !== training.forecast || t.forecast_targets_per_update !== training.forecast_targets_per_update ||
        t.boss_replay !== training.boss_replay || t.boss_replay_targets_per_update !== training.boss_replay_targets_per_update ||
        t.balanced_replay !== training.balanced_replay || t.balanced_replay_targets_per_update !== training.balanced_replay_targets_per_update ||
        t.limit !== training.limit || (this.launch.overnight && !overnightObjective(t)) ||
        t.slow !== training.slow || t.generalization_interval !== training.generalization_interval ||
        t.learning_rate !== training.learning_rate ||
        t.replay_targets_per_update !== training.replay_targets_per_update ||
        (warm && supportsV9(t) && !validWarmSource(t, training)) ||
        t.assessments.length !== training.assessments.length ||
        t.campaign_assessments?.length !== training.campaign_assessments?.length)) ||
      t.run_id !== training.run_id ||
      (kind === "ppo" ? t.update !== training.update : t.generation !== training.generation) ||
      (kind === "training" && (hasCheckpoint(t) !== hasCheckpoint(training) || (!fresh && holdoutDue(t))))
    )
      notice = "The checkpoint changed. Close this dialog and review the current run.";
    else if (this.data.busy || t.status === "running") notice = "Another job is running.";
    else if (kind === "ppo" && !launchObjective(this.launch, usesMixedTraining(this.launch)))
      notice = "Choose a training objective available for this checkpoint.";
    if ($("#trainingNotice").textContent !== notice) $("#trainingNotice").textContent = notice;
    show("#trainingNotice", !!notice);
    $("#confirmTraining").disabled = this.locked || !!notice;
  },
  renderTraining(t) {
    show("#nativeTraining", !!t);
    if (!t) return;
    const running = t.status === "running";
    const stopping = running && t.cancelling;
    const checkpoint = hasCheckpoint(t);
    const validationDue = holdoutDue(t);
    const limit = t.generation >= t.limit && !validationDue;
    const blocked = this.locked || this.data.busy;
    show("#newTraining", checkpoint && !running);
    $("#newTraining").disabled = blocked || running;
    const button = $("#startTraining");
    button.disabled = running ? this.locked || stopping : blocked || limit;
    button.classList.toggle("stop", running);
    if (!running && !validationDue && !limit) button.setAttribute("aria-haspopup", "dialog");
    else button.removeAttribute("aria-haspopup");
    if (running) button.innerHTML = icon("square") + (stopping ? "Stopping" : "Stop");
    else if (limit) button.textContent = "Limit reached";
    else if (validationDue) button.innerHTML = icon("play") + "Run holdout";
    else button.innerHTML = icon("play") + (checkpoint ? "Continue" : "Start training");
    const status = stopping ? "stopping" : t.status;
    if ($("#trainingStatus").dataset.status !== status) {
      $("#trainingStatus").dataset.status = status;
      $("#trainingStatus").innerHTML = statusBadge(status);
    }

    const phase = { baseline: "Baseline holdout", training: "Training", validation: "Latest holdout" };
    const generation = "Generation " + (t.phase === "training" ? t.generation + 1 : t.generation);
    $("#trainingStage").textContent = running
      ? generation + " / " + t.target + " · " + (phase[t.phase] ?? "Preparing simulator")
      : generation + (validationDue ? " · Holdout pending" : limit ? " · Limit reached" : " / " + t.limit);
    $("#trainingCount").textContent = running
      ? t.done + " / " + t.total + " trials"
      : this.data.busy ? "Another job is running" : "Outcome-based evolution";
    show("#trainingProgress", running);
    $("#trainingProgress").max = t.total;
    $("#trainingProgress").value = t.done;
    this.renderPopulation(t);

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
  renderPopulation(t) {
    const d = t.detail;
    const pick = $("#generationPick");
    const choices = [
      ["", t.status === "running" ? "Follow live" : "Latest generation"],
      ...[...(t.available || [])].reverse().map((n) => [String(n), "Generation " + n]),
      ...(t.holdouts || []).map((k) => [k, k === "baseline" ? "Baseline holdout" : "Holdout · Gen " + t.validated_generation]),
    ];
    const options = choices.map(([key, name]) => `<option value="${key}">${name}</option>`).join("");
    if (options !== this.lastOptions) {
      pick.innerHTML = options;
      this.lastOptions = options;
    }
    pick.value = this.generation;
    show("#populationPanel", !!(d || t.generation || t.holdouts?.length));
    show("#populationResults", !!d);
    show("#populationNotice", !d);
    $("#populationNotice").textContent = "Only totals were recorded for this generation.";
    const label = d?.phase === "baseline" ? "Baseline holdout"
      : d?.phase === "validation" ? "Holdout · Gen " + d.generation
      : d ? "Generation " + d.generation : "Training population";
    $("#populationTitle").textContent = label + (d?.replayed ? " · Replay" : d && !d.complete ? " · Live" : "");
    if (!d) return;
    const batch = [t.run_id, d.phase, d.generation].join(":");
    if (this.lastBatch !== batch) this.trial = null;
    this.lastBatch = batch;
    const done = d.cases.length;
    const reached = d.cases.filter((r) => r.first_won).length;
    const wins = d.cases.filter((r) => r.second_won).length;
    const points = d.cases.reduce((sum, r) => sum + r.enemy_points, 0);
    const stats = [
      ["layers", "Trials", done, t.total, this.data.config.networks.length + " networks"],
      ["target", "Enemy points", points, done * 4, "1 per defeat"],
      ["network", "Reached fight 2", reached, done, (done - reached) + " lost fight 1"],
      ["circle-check", "Both fights won", wins, done, (reached - wins) + " lost fight 2"],
    ];
    $("#populationStats").innerHTML = stats.map(([symbol, name, value, max, note]) =>
      `<div><div class="stat-label">${icon(symbol)}${name}</div>
       <div class="value">${max ? value + " <small>/ " + max + "</small>" : "–"}</div>
       <div class="note">${note}</div></div>`).join("");
    this.matrix({ ...this.data.config, draws: d.draws }, d.cases, true);
  },
  render() {
    if (this.mode === "ppo" && !this.data.ppo) this.mode = "act";
    const act = this.mode === "act" && !!this.data.act;
    const ppo = this.mode === "ppo";
    show("#actTraining", act);
    show("#ppoMode", !!this.data.ppo);
    if (this.data.ppo) $("#ppoMode").textContent = "PPO " + ppoVersion(this.data.ppo);
    show("#ppoTraining", ppo);
    show("#twoFights", !act && !ppo);
    $("#actMode").ariaPressed = String(act);
    $("#ppoMode").ariaPressed = String(ppo);
    $("#twoFightMode").ariaPressed = String(!act && !ppo);
    this.updateLaunch();
    if (act || ppo) {
      $("#context").innerHTML = icon("cpu") + "Ironclad &middot; A0 &middot; Neow to Act 3";
      return ppo ? ppoView.render(this.data.ppo) : actView.render(this.data.act);
    }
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
    button.disabled = this.locked || (running ? cancelling : busy);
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
    this.matrix(c, cases, false);
  },
  matrix(c, cases, training) {
    const layout = training ? "#trainingLayout " : "#frozenLayout ";
    const find = (name) => $(layout + "." + name);
    const order = find("matrix-sort").value;
    const network = training ? this.trainingNetwork : this.network;
    const columns = c.seeds.flatMap((seed) => c.draws.map((draw) => ({ seed, draw })));
    const trials = columns.length;
    const rows = c.networks.map((id) => {
      const results = cases.filter((row) => row.network === id);
      return {
        id,
        results,
        wins: results.filter((row) => row.second_won).length,
        reached: results.filter((row) => row.first_won).length,
        points: results.reduce((sum, row) => sum + row.enemy_points, 0),
        cells: columns.map(({ seed, draw }) =>
          results.find((row) => row.seed === seed && row.draw_seed === draw),
        ),
      };
    });
    const selected = rows.find((row) => row.id === network) || rows[0];
    if (order !== "id") rows.sort((a, b) => b[order] - a[order]);
    const slots = `style="--draws:${c.draws.length}"`;
    find("matrix-header").innerHTML =
      `<div class="bench-row" ${slots}><b>Network</b>` +
      c.seeds.map((seed) => `<span class="seed-name">${seed}</span>`).join("") +
      "<b>Pts</b></div>" +
      `<div class="bench-row" ${slots}><span>Draw</span>` +
      columns.map((col) => `<span>${col.draw}</span>`).join("") +
      "</div>";
    const resultClass = (r) => trialProgress(r) == null ? "waiting" : "scored";
    const grid = find("networks");
    const oldFocus = grid.contains(document.activeElement) && document.activeElement.dataset.network;
    const markup = rows
      .map(
        (row) =>
          `<button class="bench-row" ${slots} data-network="${row.id}"
      aria-pressed="${selected === row}" aria-label="Network ${row.id}, ${row.results.length} of ${trials} trials, ${row.points} points">
      <b>#${String(row.id).padStart(2, "0")}</b>` +
          row.cells
            .map(
              (r, i) =>
                `<span class="${resultClass(r)}" ${trialStyle(r)} data-cell="${i}" title="${columns[i].seed}, draw ${columns[i].draw}: ${
                  r ? r.enemy_points + " points, " + outcome(r) : "Pending"
                }">${r?.enemy_points ?? "·"}</span>`,
            )
            .join("") +
          `<b>${row.results.length ? row.points : "–"}</b></button>`,
      )
      .join("");
    if (grid.lastMarkup !== markup) {
      grid.innerHTML = markup;
      grid.lastMarkup = markup;
      if (oldFocus) grid.querySelector(`[data-network="${oldFocus}"]`)?.focus({ preventScroll: true });
    }
    find("network-name").textContent = "Network #" + String(selected.id).padStart(2, "0");
    find("network-count").textContent = selected.results.length + " / " + trials + " trials";
    find("network-stats").innerHTML = selected.results.length
      ? `<span>${selected.points} pts</span><span>${selected.reached} reached fight 2</span><span>${selected.wins} wins</span>`
      : "<span>Awaiting trials</span>";
    const active = this.trial ?? selected.cells.findIndex(Boolean);
    const lines = c.seeds
      .map(
        (seed, i) =>
          `<h3>${seed}</h3><div class="trial-line"><span>Draw</span><span>Reward</span><span>HP 1 / 2</span><span>Pts</span></div>` +
          c.draws
            .map((draw, j) => {
              const index = i * c.draws.length + j;
              const r = selected.cells[index];
              const card = !r
                ? "Pending"
                : !r.first_won
                  ? "Not reached"
                  : r.card_taken ? itemName(r.card_taken) + (r.card_upgrades ? "+" : "") : "Skipped";
              const tag = training && r ? "button" : "div";
              const attrs = tag === "button" ? `data-cell="${index}" aria-pressed="${index === active}" title="${outcome(r)}"` : "";
              return `<${tag} ${attrs} class="trial-line ${resultClass(r)}" ${trialStyle(r)}><span>${draw}</span><span>${card}</span>
          <span>${r ? r.hp[0] + " / " + (r.hp[1] ?? "–") : "–"}</span><b>${r?.enemy_points ?? "–"}</b></${tag}>`;
            })
            .join(""),
      )
      .join("");
    const list = find("trials");
    if (list.lastLines !== lines) {
      const focus = list.contains(document.activeElement) && document.activeElement.dataset.cell;
      list.innerHTML = lines;
      list.lastLines = lines;
      if (focus) list.querySelector(`[data-cell="${focus}"]`)?.focus({ preventScroll: true });
    }
    if (training) {
      const info = inventory(this.data.training, selected.cells[active]);
      if (info !== this.lastInventory) $("#inventory").innerHTML = info;
      this.lastInventory = info;
      return;
    }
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

// Act 1 names and route labels come from the simulator, not the two-fight allowlist.
function actNode(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const slotLabel = (id) => "#" + String(id).padStart(2, "0");
const legacyContinuation = "Continue uses the saved offspring with new fitness scoring. Earlier generations keep their original kill totals.";
const fitnessLabel = (tenths, digits = 1) => Number.isFinite(tenths) ? (tenths / 10).toFixed(digits) : "–";

const campaignSize = (t) => t.population_size ?? t.networks;

function campaignConfig(t) {
  return campaignSize(t) + " networks · " + (t.species_enabled ? "Dynamic species · " : "") +
    (t.archive_breeding ? "Archive breeding · " : "") +
    (t.adaptive ? "Adaptive map count" : "Fixed at 2 maps") +
    (t.embeddings ? " · Learned card and relic embeddings" : " · Fixed card and relic features") +
    (t.reward_curriculum ? " · Shared menu scoring and reward curriculum" : "") +
    (t.hybrid ? " · Hybrid learning" : "");
}

function campaignProgress(t) {
  const running = t.status === "running";
  const practice = running && !t.assessing && t.practice;
  const phase = practice || t;
  const mapCount = `${t.total / campaignSize(t)} of ${t.pool_size} seeds`;
  const trials = t.hybrid ? "scored trials" : "trials";
  if (t.assessing) {
    $("#actStage").textContent = `Act 1 assessment · Generation ${t.assessing} / ${t.target}`;
    $("#actCount").textContent = "Frozen champion · 50 unseen maps";
  } else if (running) {
    const generation = practice ? practice.generation : Math.min(t.generation + 1, t.target);
    $("#actStage").textContent = (practice ? "Practice · " : "") +
      `Generation ${generation} / ${t.target} · ${t.generation} committed` +
      (phase.retry ? " · Retry " + phase.retry : "");
    $("#actCount").textContent = practice
      ? `${practice.done} / ${practice.total} practice trials`
      : `${t.done} / ${t.total} ${trials} · ${t.upcoming.length > 2 ? mapCount : t.upcoming.join(" + ")}`;
  } else {
    $("#actStage").textContent = `Generation ${t.generation} / ${t.limit}`;
    $("#actCount").textContent = simulator.data.busy ? "Another job is running"
      : !t.run_id ? "Choose your population size at launch" : `${t.total} ${trials} · ${mapCount}`;
  }
  show("#actProgress", running && !t.assessing);
  $("#actProgress").max = phase.total;
  $("#actProgress").value = phase.done;
}

function campaignTrials(schedule, size, adaptive, start, target) {
  if (!adaptive) return (target - start) * 2 * size;
  let previous = 0, trials = 0;
  for (const [end, count] of schedule) {
    const generations = Math.max(0, Math.min(end, target) - Math.max(previous, start));
    trials += generations * count * size;
    previous = end;
  }
  return trials;
}

function actScore(trial) {
  const kills = trial.points + (trial.points === 1 ? " kill" : " kills");
  if (trial.fitness == null) return kills;
  const elites = trial.elites + (trial.elites === 1 ? " elite win" : " elite wins");
  return `${fitnessLabel(trial.fitness)} fitness · ${kills} · ${elites} · +${fitnessLabel(trial.damage_bonus)} damage bonus`;
}

// The checkpoint stores totals, including each model's contribution to avg_fitness.
function historyScores(h) {
  if (!h.cases?.length) return h;
  const scores = { ...h };
  for (const key of ["fitness", "avg_fitness", "max_fitness", "top_fitness", "bottom_fitness", "clears", "points"]) {
    if (Number.isFinite(h[key])) scores[key] /= h.cases.length;
  }
  return scores;
}

function actTrends(history) {
  const scored = history.filter((h) => Number.isFinite(h.avg_fitness) && Number.isFinite(h.max_fitness))
    .map(historyScores);
  const distribution = scored.length >= 2 && scored.every((h) =>
    Number.isFinite(h.top_fitness) && Number.isFinite(h.bottom_fitness));
  show("#populationTrends", distribution);
  show("#actTrends", !distribution && scored.length >= 2);
  if (distribution) return populationTrends(scored);
  if (scored.length < 2) return;
  const last = scored.at(-1);
  for (const [name, key, digits] of [["Mean", "avg_fitness", 2], ["Max", "max_fitness", 1]]) {
    const id = "#act" + name;
    $(id + "Label").textContent = (name === "Mean" ? "Mean" : "Highest") + " fitness per map";
    const peak = scored.reduce((a, b) => a[key] > b[key] ? a : b);
    $(id + "Value").textContent = fitnessLabel(last[key], digits);
    $(id + "Peak").textContent = "Peak " + fitnessLabel(peak[key], digits) + " · Gen " + peak.generation;
    $(id + "Spark").innerHTML = spark(scored.map((h) => h[key] / 10), "Act" + name);
  }
  document.querySelectorAll("#actTrends .act-range").forEach((label) => {
    label.textContent = `Gen ${scored[0].generation}–${last.generation}`;
  });
}

function populationTrends(rows) {
  const series = [
    ["Best", "accent", (h) => h.max_fitness],
    ["Top", "gold", (h) => h.top_fitness],
    ["Mean", "sky", (h) => h.avg_fitness],
    ["Low", "red", (h) => h.bottom_fitness],
  ];
  const qualified = rows.every((h) => h.qualification?.maps > 0 && Number.isFinite(h.qualification.fitness));
  show("#fitnessQualification", qualified);
  if (qualified) series.push(["Qualified", "violet", (h) => h.qualification.fitness / h.qualification.maps]);
  $("#fitnessPeaks").textContent = "Single-generation peaks · " + series
    .filter(([id]) => ["Best", "Mean", "Qualified"].includes(id))
    .map(([id, , score]) => {
      const peak = rows.reduce((a, b) => score(a) > score(b) ? a : b);
      return `${id} ${fitnessLabel(score(peak))} (Gen ${peak.generation})`;
    }).join(" · ");
  const window = $("#fitnessWindow");
  const width = Number(window.value) || 10;
  window.onchange = () => populationTrends(rows);
  // Each generation gets equal weight, even when the map count increases.
  const lines = series.map(([id, color, score]) => ({
    id, color, values: trailingMean(rows.map(score), width).map((value) => value / 10),
  }));
  fitnessPlot("#fitness", rows.map((h) => h.generation), lines, (index) => {
    const start = Math.max(0, index - width + 1);
    return start === index ? "Gen " + rows[index].generation
      : `Gen ${rows[start].generation}–${rows[index].generation}`;
  });
}

function trailingMean(values, width) {
  let sum = 0;
  return values.map((value, i) => {
    sum += value;
    if (i >= width) sum -= values[i - width];
    return sum / Math.min(i + 1, width);
  });
}

// Both charts use displayed points, with campaign tenths converted by the caller.
function fitnessPlot(prefix, ticks, lines, labelAt, scale = {}) {
  const { format = (n) => n.toFixed(1), unit = 10, bottom = 0, axis = String } = scale;
  const last = ticks.length - 1;
  const peak = Math.max(...lines.map(({ values }) => Math.max(...values)));
  const step = Math.max(1, Math.ceil((peak - bottom) / (4 * unit))) * unit;
  $(prefix + "Scale").replaceChildren(...[4, 3, 2, 1, 0].map((n) =>
    actNode("span", axis(bottom + n * step))));
  $(prefix + "Lines").innerHTML = lines.map(({ id, color, values }) => {
    // Restart after missing samples. Round caps keep isolated observations visible.
    const path = values.map((value, i) => {
      if (value == null) return "";
      const x = (1000 * i / last).toFixed(2);
      const y = (200 - 200 * (value - bottom) / (4 * step)).toFixed(2);
      return values[i - 1] == null ? `M${x},${y}l0,0` : `L${x},${y}`;
    });
    const dash = id === "Qualified" ? ' stroke-dasharray="6 4"' : "";
    return `<path stroke="var(--${color})"${dash} vector-effect="non-scaling-stroke" stroke-linecap="round" d="${path.join("")}"/>`;
  }).join("");
  $(prefix + "Ticks").replaceChildren(...Array.from({ length: Math.min(ticks.length, 5) }, (_, i) =>
    actNode("span", ticks[Math.round(i * last / Math.min(last, 4))])));
  const plot = $(prefix + "Plot");
  plot.setAttribute("aria-valuemin", ticks[0]);
  plot.setAttribute("aria-valuemax", ticks[last]);
  let index;
  function inspect(i) {
    index = Math.max(0, Math.min(last, i));
    const label = labelAt(index);
    $(prefix + "Range").textContent = label;
    $(prefix + "Cursor").style.left = 100 * index / last + "%";
    const summary = lines.map(({ id, values }) => {
      const value = values[index] == null ? "—" : format(values[index]);
      $(prefix + id).textContent = value;
      return id + " " + value;
    });
    plot.setAttribute("aria-valuenow", ticks[index]);
    plot.setAttribute("aria-valuetext", label + ", " + summary.join(", "));
  }
  plot.onpointermove = plot.onpointerdown = (e) => {
    const box = plot.getBoundingClientRect();
    inspect(Math.round(last * (e.clientX - box.left) / box.width));
  };
  plot.onpointerleave = (e) => { if (e.pointerType === "mouse") inspect(last); };
  plot.onkeydown = (e) => {
    const next = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: last }[e.key];
    if (!Number.isInteger(next)) return;
    e.preventDefault();
    inspect(next);
  };
  inspect(last);
}

// Stable IDs keep both the stack order and colors independent of the current standings.
function speciesColor(id) {
  const colors = ["#66c6ba", "#9384eb", "#efad56", "#669fe7", "#ec7c8a", "#9bcd62", "#cc81d3", "#54badd"];
  return colors[id - 1] ?? `hsl(${(id * 137.508) % 360} 62% ${51 + (id % 3) * 7}%)`;
}

function speciesBands(history, size) {
  const bands = new Map();
  // Only draw a lineage over its lifetime. Add zero-width endpoints one generation
  // before a birth and after an extinction so neighboring bands meet without gaps.
  history.forEach(({ species }, i) => {
    const counts = new Map(species.map((s) => [s.id, s.size]));
    const ids = new Set(counts.keys());
    for (const neighbor of [history[i - 1], history[i + 1]]) {
      for (const s of neighbor?.species ?? []) ids.add(s.id);
    }
    let y = size;
    for (const id of [...ids].sort((a, b) => a - b)) {
      if (!bands.has(id)) bands.set(id, { id, top: [], bottom: [] });
      const band = bands.get(id);
      const count = counts.get(id) ?? 0;
      band.bottom.push(`${i},${y}`);
      band.top.push(`${i},${y - count}`);
      if (history.length === 1) {
        band.bottom.push(`1,${y}`);
        band.top.push(`1,${y - count}`);
      }
      y -= count;
    }
  });
  return [...bands.values()].map(({ id, top, bottom }) =>
    ({ id, path: "M" + top.join(" ") + " " + bottom.reverse().join(" ") + "Z" }));
}

const speciesChoices = [
  ["Optional elites chosen", "elite_taken", "elite_offered", "chose optional elite fights"],
  ["Relic rewards taken", "relic_taken", "relic_offered", "took relic rewards"],
  ["Affordable relics bought", "shop_bought", "shop_offered", "bought affordable shop relics"],
  ["Mean final deck size", "deck_cards"],
];
const speciesOutcomes = [
  ["Act 1 boss reached", "bosses", "trials"],
  ["Act 1 cleared", "wins", "trials"],
  ["Mean Act 1 rooms reached", "floors"],
  ["Mean steps per trial", "steps"],
];

// Compare observed opportunities. A species with one offer should not carry as
// much weight as a species with 50, and zero offers is different from zero takes.
function profileDifference(id, profile, other, label) {
  if (!other) return `S${id} is the only species in this generation.`;
  const choices = speciesChoices.filter(([, , count]) => profile[count] && other[count]);
  const gap = ([, key, count]) => Math.abs(profile[key] / profile[count] - other[key] / other[count]);
  const choice = choices.sort((a, b) => gap(b) - gap(a))[0];
  const depth = (p) => (p.floors / p.trials).toFixed(1);
  let note = "";
  if (choice && gap(choice) > 0) {
    const [, key, count, action] = choice;
    const rate = (p) => `${p[key]} of ${p[count]} opportunities (${pct(p[key] / p[count])})`;
    note = `S${id} ${action} on ${rate(profile)}, compared with ${rate(other)} for ${label}. `;
  }
  return note + `S${id} reached an average of ${depth(profile)} rooms in Act 1 versus ${depth(other)} for ${label}.`;
}

function renderComparison(h, selected, against) {
  const others = h.species.filter((s) => s.id !== selected.id);
  const opponent = others.find((s) => s.id === against);
  const picker = $("#speciesAgainst");
  show("#speciesAgainstLabel", others.length > 0);
  picker.replaceChildren(...[null, ...others].map((s) => {
    const option = actNode("option", s ? "S" + s.id : "All other species");
    option.value = s?.id ?? "";
    return option;
  }));
  picker.value = String(opponent?.id ?? "");
  const id = "S" + selected.id;
  const label = opponent ? "S" + opponent.id : "all other species";
  const age = h.generation - selected.born + 1;
  $("#speciesName").textContent = id + " · Generation " + h.generation;
  $("#speciesName").style.setProperty("--swatch", speciesColor(selected.id));
  const source = selected.parent ? `Split from S${selected.parent} in generation ${selected.born}` : "Founding species";
  $("#speciesOrigin").textContent = source + ` · ${age} generation${age === 1 ? "" : "s"} old`;
  const profiles = [selected.profile];
  const labels = [id];
  if (others.length) {
    const combined = {};
    for (const s of opponent ? [opponent] : others) {
      for (const [key, count] of Object.entries(s.profile)) combined[key] = (combined[key] ?? 0) + count;
    }
    profiles.push(combined);
    labels.push(opponent ? label : "Others");
  }
  $("#speciesDifference").textContent = profileDifference(selected.id, profiles[0], profiles[1], label);
  $("#speciesSamples").textContent = profiles.map((p, i) => `${labels[i]} · ${fmt(p.trials)} trials`).join("   /   ") +
    " · Same maps · — means no opportunity";
  const display = (p, key, count) => {
    if (!count) return (p[key] / p.trials).toFixed(1);
    return p[count] ? `${p[key]}/${p[count]} · ${pct(p[key] / p[count])}` : "—";
  };
  for (const [name, metrics] of [["Choice", speciesChoices], ["Outcome", speciesOutcomes]]) {
    $("#species" + name + "Labels").replaceChildren(...[name + "s", ...labels].map((l) => actNode("th", l)));
    renderRows("#species" + name + "s", metrics.map(([title, key, count]) =>
      [title, ...profiles.map((p) => display(p, key, count))]));
  }
}

const speciesChart = {
  pinned: null,
  render(t) {
    const history = t.history;
    const visible = t.species_enabled && history.length > 0;
    show("#actSpecies", visible);
    if (!visible || this.history?.length === history.length) return;
    const size = campaignSize(t);
    this.history = history;
    const svg = $("#speciesAreas");
    svg.setAttribute("viewBox", `0 0 ${Math.max(1, history.length - 1)} ${size}`);
    svg.innerHTML = speciesBands(history, size).map(({ id, path }) =>
      `<path data-species="${id}" fill="${speciesColor(id)}" d="${path}"/>`).join("");
    $("#speciesMax").textContent = size;
    $("#speciesPlot").setAttribute("aria-valuemax", history.length);
    const ticks = Math.min(5, history.length);
    $("#speciesTicks").replaceChildren(...Array.from({ length: ticks }, (_, i) => {
      const n = 1 + Math.round(i * (history.length - 1) / Math.max(1, ticks - 1));
      return actNode("span", i === 0 ? "Gen 1" : n);
    }));
    this.index = null;
    $("#speciesLatest").disabled = this.pinned == null;
    this.show(this.pinned ?? history.length - 1);
  },
  show(index) {
    if (this.index === index) return;
    this.index = index;
    const h = this.history[index];
    const position = this.history.length === 1 ? 1 : index / (this.history.length - 1);
    $("#speciesCursor").style.left = position * 100 + "%";
    $("#speciesPlot").setAttribute("aria-valuenow", h.generation);
    const summary = `Generation ${h.generation} · ${h.species.length} species · Champion in S${h.species_id}`;
    $("#speciesPlot").setAttribute("aria-valuetext", summary);
    $("#speciesSummary").textContent = summary;
    const sorted = [...h.species].sort((a, b) => b.size - a.size || a.id - b.id);
    const compare = h.species.every((s) => s.profile?.trials > 0);
    const focused = document.activeElement?.closest("#speciesRows tr")?.dataset.species;
    show("#speciesComparison", compare);
    const buttons = new Map();
    const update = () => {
      const selected = h.species.find((s) => s.id === this.selected) ?? h.species.find((s) => s.id === h.species_id);
      for (const [id, button] of buttons) button.setAttribute("aria-pressed", id === selected.id);
      renderComparison(h, selected, this.against);
    };
    $("#speciesRows").replaceChildren(...sorted.map((s) => {
      const row = actNode("tr");
      row.style.setProperty("--swatch", speciesColor(s.id));
      row.dataset.species = s.id;
      const name = actNode("td", compare ? null : "S" + s.id);
      const origin = s.parent ? `S${s.parent} → Gen ${s.born}` : `Gen ${s.born}`;
      const lineage = actNode("small", origin);
      if (compare) {
        const button = actNode("button", "S" + s.id);
        button.setAttribute("aria-label", "Compare species " + s.id);
        button.setAttribute("aria-controls", "speciesComparison");
        button.onclick = () => {
          this.selected = s.id;
          if (this.against === s.id) this.against = null;
          update();
        };
        row.onclick = (e) => {
          if (e.target !== button) button.click();
        };
        buttons.set(s.id, button);
        name.append(button, lineage);
      } else name.append(lineage);
      row.append(name, actNode("td", s.size), actNode("td", s.fitness.toFixed(1)),
        actNode("td", s.clears), actNode("td", s.temperature.toFixed(2) + "×"));
      return row;
    }));
    if (compare) {
      if (focused) buttons.get(Number(focused))?.focus({ preventScroll: true });
      $("#speciesAgainst").onchange = () => {
        this.against = Number($("#speciesAgainst").value) || null;
        update();
      };
      update();
    }
  },
  pin(index) {
    this.pinned = index;
    $("#speciesLatest").disabled = index == null;
    this.show(index ?? this.history.length - 1);
  },
  bind() {
    const plot = $("#speciesPlot");
    const position = (e) => {
      const { left, width } = plot.getBoundingClientRect();
      const fraction = Math.max(0, Math.min(1, (e.clientX - left) / width));
      return Math.round(fraction * (this.history.length - 1));
    };
    plot.onpointerdown = (e) => {
      if (e.button === 0) this.pin(position(e));
    };
    plot.onpointermove = (e) => {
      if (e.buttons === 1) this.pin(position(e));
      else if (e.pointerType === "mouse") this.show(position(e));
    };
    plot.onpointerleave = () => {
      if (this.history) this.show(this.pinned ?? this.history.length - 1);
    };
    plot.onkeydown = (e) => {
      const last = this.history.length - 1;
      const keys = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: 1, ArrowDown: -1, Home: -last, End: last };
      if (!Object.hasOwn(keys, e.key)) return;
      e.preventDefault();
      this.pin(Math.max(0, Math.min(last, this.index + keys[e.key])));
    };
    $("#speciesLatest").onclick = () => this.pin(null);
    const svg = $("#speciesAreas");
    $("#speciesRows").onpointerover = (e) => {
      const id = e.target.closest("tr")?.dataset.species;
      for (const path of svg.children) path.style.opacity = !id || path.dataset.species === id ? 1 : 0.24;
    };
    $("#speciesRows").onpointerleave = () => {
      for (const path of svg.children) path.style.opacity = 1;
    };
  },
};

function liveChampions(t) {
  const history = new Map(t.history.map((h) => [h.generation, h]));
  return t.live_play.top_generations.map((id) => history.get(id))
    .filter((h) => h?.cases?.length && h.weights_saved !== false && Number.isFinite(h.fitness) &&
      (!t.selective || h.qualification?.maps > 0));
}

function livePpoSnapshots(t) {
  if (!t?.run_id || !t.update || t.blocked) return [];
  // The latest learner is saved every update. Older actors survive at assessment intervals.
  const tests = new Map(t.assessments.map((s) => [s.update, s]));
  return t.history.filter((h) => h.action === true && (h.update === t.update ||
    (h.update < t.update && h.update % t.interval === 0 && tests.has(h.update))))
    .reverse().map((h) => ({ update: h.update, assessment: tests.get(h.update) }));
}

function livePpoStats(ppo, chosen) {
  const stats = [["Training games", fmt(chosen.update * ppo.games_per_update)]];
  const s = chosen.assessment;
  if (!s) return [...stats, ["Act 1 evaluation", ppoAssessmentDue(ppo) ? "Pending" : "Not scheduled"]];
  return [...stats, ["Act 1 wins", s.wins + " / " + s.valid], ["Bosses reached", s.bosses],
    ["Mean floor", s.floor ?? "–"], ["Mean kills", s.kills ?? "–"], ["Invalid games", s.invalid]];
}

function liveCampaignStats(t, chosen) {
  const stats = [
    [t.selective ? "Training fitness/map" : "Mean fitness per map", fitnessLabel(historyScores(chosen).fitness)],
    ["Training maps", chosen.cases.length], ["Training total fitness", fitnessLabel(chosen.fitness)],
    ["Training act clears", chosen.clears], ["Furthest floor", chosen.furthest],
  ];
  if (t.selective) {
    const q = chosen.qualification;
    stats.unshift(["Qualification fitness/map", fitnessLabel(q.fitness / q.maps)]);
  }
  if (chosen.species_id) stats.push(["Species", "S" + chosen.species_id]);
  const assessment = t.measurements?.find((m) => m.generation === chosen.generation && m.network === chosen.network);
  if (assessment) stats.push(["Act 1 assessment wins", assessment.wins + " / " + assessment.valid]);
  return stats;
}

const livePlay = {
  source: null,
  run: null,
  selected: null,
  listKey: "",
  notice: "",
  switchSource(source) {
    if (this.source === source) return;
    this.source = source;
    this.run = null;
    this.render(simulator.data.act);
  },
  select(id) {
    this.selected = id;
    this.notice = "";
    this.render(simulator.data.act);
  },
  render(t) {
    $("#context").textContent = "Slay the Spire 2 · Solo Ironclad · Ascension 0";
    const state = t?.live_play;
    const learner = simulator.data?.ppo;
    const checkpoints = livePpoSnapshots(learner);
    this.source ??= learner ? "ppo" : "campaign";
    const ppo = this.source === "ppo";
    const actor = learner?.v10 ? "V10" : "V8";
    $("#livePpo").textContent = "PPO " + actor;
    $("#livePpo").ariaPressed = String(ppo);
    $("#liveCampaign").ariaPressed = String(!ppo);
    const run = ppo ? learner?.run_id : t?.run_id;
    const rows = state ? (ppo ? checkpoints : liveChampions(t)) : [];
    $("#liveEmpty").textContent = !ppo ? "No saved champions in this campaign yet."
      : learner?.blocked ? "PPO checkpoint verification failed. Choose Campaign to use a champion."
      : `No saved ${actor} updates yet. Train or upgrade in Simulator, or choose Campaign.`;
    show("#liveEmpty", !rows.length);
    show("#liveModels", rows.length);
    $("#liveLaunch").disabled = true;
    if (this.run !== run) {
      this.run = run;
      this.selected = null;
      this.notice = "";
    }
    if (!rows.length) return;
    const id = (h) => ppo ? h.update : h.generation;
    this.selected ??= ppo ? learner.update : state.best_generation ?? rows[0].generation;
    const index = rows.findIndex((h) => id(h) === this.selected);
    const chosen = rows[index];
    $("#liveBoardTitle").textContent = ppo ? (learner.v9 ? "V9 checkpoints · V8 policy" : actor + " checkpoints") : "Top champions";
    $("#liveBoardNote").textContent = ppo
      ? "Act 1 evaluations use original Overgrowth rewards on unseen maps. Only valid games count toward wins."
      : "Up to 10 distinct models across " + fmt(t.history.length) +
      (t.history.length === 1 ? " generation" : " generations") + " in this run. " +
      (t.selective
        ? `Ranked by mean fitness on ${rows[0].qualification.maps} qualification maps, then act clears. Floor is from training.`
        : "Ranked by act clears per map, then fitness per map.");
    // Keep the focused row and select intact when only the game status changes.
    const key = [this.source, run, ppo && learner.assessments.length, ...rows.map(id)].join("-");
    if (key !== this.listKey) {
      this.listKey = key;
      const columns = ppo ? ["Update", "Wins", "Bosses", "Mean floor", "Mean kills", "Invalid"]
        : ["Rank", "Generation", "Model", "Clears/map", "Fitness/map", "Floor"];
      $("#liveColumns").replaceChildren(...columns.map((text) => actNode("th", text)));
      $("#liveGeneration").replaceChildren(...rows.map((h) => {
        const option = actNode("option", ppo ? "Update " + h.update + (h.update === learner.update ? " · Latest" : "")
          : "Generation " + h.generation + " · Model " + slotLabel(h.network));
        option.value = id(h);
        return option;
      }));
      $("#liveRanks").replaceChildren(...rows.map((h, i) => {
        const row = actNode("tr");
        row.dataset.model = id(h);
        const button = actNode("button", ppo ? "Update " + h.update : "Gen " + h.generation);
        const cell = actNode("td");
        cell.append(button);
        if (ppo) {
          const s = h.assessment;
          const data = s ? [s.wins + " / " + s.valid, s.bosses, s.floor, s.kills, s.invalid] : Array(5).fill(null);
          row.append(cell, ...data.map((value) => actNode("td", value ?? "–")));
          return row;
        }
        const score = t.selective ? h.qualification : h;
        const maps = t.selective ? score.maps : h.cases.length;
        row.append(actNode("td", i + 1), cell, actNode("td", slotLabel(h.network)),
          actNode("td", (score.clears / maps).toFixed(2)), actNode("td", fitnessLabel(score.fitness / maps)), actNode("td", h.furthest));
        return row;
      }));
    }
    $("#liveGeneration").value = chosen ? id(chosen) : "";
    for (const row of $("#liveRanks").children) {
      row.querySelector("button").ariaPressed = String(Number(row.dataset.model) === this.selected);
    }
    $("#liveModel").textContent = !chosen ? "Choose a model"
      : ppo ? "PPO update " + chosen.update : "Model " + slotLabel(chosen.network);
    $("#liveRank").textContent = !chosen ? "" : ppo ? (index === 0 ? "Latest" : "Saved")
      : index === 0 ? "Best in run" : "Rank " + (index + 1);
    const stats = !chosen ? [] : ppo ? livePpoStats(learner, chosen) : liveCampaignStats(t, chosen);
    $("#liveStats").replaceChildren(...stats.flatMap(([label, value]) => [actNode("dt", label), actNode("dd", value)]));
    const block = !state.local ? "Launch from the local dashboard on the game PC."
      : state.game_open ? "Close the open game before launching a new session."
      : state.launching ? "Launching the game…"
      : simulator.data.busy ? "Wait for the simulator to finish before launching."
      : !chosen && ppo ? "That update is no longer saved. Choose another checkpoint."
      : !chosen ? "Your selection left the top ten. Choose another champion." : "";
    $("#liveLaunch").disabled = !!block || simulator.locked;
    $("#liveStatus").textContent = state.error || block || this.notice || "Keep Steam open. The model stays fixed for this session.";
  },
  async launch() {
    const t = simulator.data?.act;
    if (!t?.live_play || simulator.locked || $("#liveLaunch").disabled) return;
    let selection;
    if (this.source === "ppo") {
      const ppo = simulator.data.ppo;
      if (this.run !== ppo?.run_id || !livePpoSnapshots(ppo).some((h) => h.update === this.selected)) return;
      selection = { run_id: this.run, update: this.selected };
    } else {
      const selected = liveChampions(t).find((h) => h.generation === this.selected);
      if (!selected || this.run !== t.run_id) return;
      selection = { run_id: this.run, generation: selected.generation, network: selected.network };
    }
    simulator.beginRequest();
    this.notice = "";
    $("#liveStatus").textContent = "Requesting launch…";
    try {
      const response = await fetch("/api/live/play", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(selection),
      });
      if (!response.ok) this.notice = response.status === 409
        ? "Selection unavailable or another job started. Check the refreshed list."
        : "Launch failed. Check Steam and Spire Observer on the game PC.";
    } catch {
      this.notice = "Connection lost. Check the game before retrying.";
    } finally {
      simulator.finishRequest();
    }
  },
};

function campaignPanel(t, champion) {
  show("#campaign", !!champion);
  if (!champion) return;
  $("#campaignModel").textContent = `Generation ${champion.generation} · ${slotLabel(champion.network)} · ${champion.cases.length} recorded maps`;
  const retained = champion.weights_saved !== false;
  show("#campaign .actions", retained);
  if (!retained) $("#campaignModel").textContent += " · Weights no longer saved";
  $("#testChampion").disabled = !retained || simulator.locked || simulator.data.busy;
  const job = simulator.data.evaluation;
  const results = $("#campaignResults");
  if (!job || job.run_id !== t.run_id) {
    results.replaceChildren();
    return;
  }
  const status = job.status === "failed" ? "Stopped · Incomplete test" : title(job.status);
  const heading = `${status} · Gen ${job.generation} · ${slotLabel(job.network)} · Draw ${job.draw}`;
  if (results.dataset.state === heading + job.results.length && results.childElementCount) return;
  results.dataset.state = heading + job.results.length;
  results.replaceChildren(actNode("strong", heading));
  for (const trial of job.results) {
    const stages = trial.acts.map((a) => {
      const boss = itemName(a.boss.replace(/_BOSS$/, ""));
      const result = a.cleared ? `Beat ${boss} (${a.hp} HP)`
        : a.route.at(-1).point_type === "Boss" ? "Lost to " + boss : "Lost on row " + a.route.length;
      return `Act ${a.act}: ${result}`;
    });
    results.append(actNode("div", trial.seed + " · " + stages.join(" · ")));
  }
}

function actStats(h) {
  show("#actStats", h?.fitness != null);
  if (h?.fitness == null) return;
  const scores = historyScores(h);
  const stats = [
    [`Gen ${h.generation} · ${slotLabel(h.network)}`, h.origin],
    ["Champion / population fitness per map", `${fitnessLabel(scores.fitness)} / ${fitnessLabel(scores.avg_fitness, 2)}`],
    ["Max / mean row", `${h.max_row} / ${h.avg_row.toFixed(2)}`],
    ["First fight survival", pct(h.survival)],
    ["Diversity", pct(h.diversity)],
    [h.species_id ? `Species ${h.species_id} mutation` : "Next breeding temp.", h.temperature + "×"],
    [h.species_id ? "Gens since record" : "Stagnation", h.stagnation],
  ];
  if (h.reached) stats.push(["Reached Act 2", h.reached[0]], ["Reached Act 3", h.reached[1]],
    ["Campaign wins", h.victories], [h.practice ? "Scoring retries" : "Retries", h.retries]);
  if (h.practice) stats.push(["Practice map", h.practice.seed], ["Practice trials", h.practice.trials],
    ["Practice retries", h.practice.retry], ["Networks updated", h.practice.updated]);
  renderStats("#actStats", stats);
}

function renderStats(selector, stats) {
  $(selector).replaceChildren(...stats.map(([label, value]) => {
    const metric = actNode("div");
    metric.append(actNode("dt", label), actNode("dd", value));
    return metric;
  }));
}

function renderRows(selector, rows) {
  $(selector).replaceChildren(...rows.map((values) => {
    const row = actNode("tr");
    row.append(...values.map((v) => actNode("td", String(v ?? "—"))));
    return row;
  }));
}

function assessments(t) {
  const scores = t.measurements ?? [];
  const latest = scores.at(-1);
  show("#actAssessments", !!t.interval);
  show("#assessmentBudget", !!t.hybrid);
  show("#assessmentError", !!t.measurement_error);
  $("#assessmentError").textContent = t.measurement_error ?? "";
  $("#assessmentInterval").textContent = t.interval;
  let summary = `Every ${t.interval} generations`;
  if (t.assessing) summary = `Evaluating generation ${t.assessing}`;
  else if (latest) {
    const result = latest.valid ? `${latest.wins} / ${latest.valid} wins` : "No valid trials";
    summary = `Gen ${latest.generation} · ${result} · ${latest.invalid} invalid`;
  }
  $("#assessmentSummary").textContent = summary;
  show("#assessmentTable", !!latest);
  const key = JSON.stringify(scores);
  if (actView.assessmentKey === key) return;
  actView.assessmentKey = key;
  renderRows("#assessmentScores", [...scores].reverse().map((s) => [
    s.generation, slotLabel(s.network), fmt(s.trials), s.valid ? `${s.wins} / ${s.valid}` : null,
    s.valid ? pct(s.wins / s.valid) : null, s.bosses, s.floor, s.kills, s.win_hp, s.invalid,
  ]));
}

function decisionMetrics(t) {
  const m = t.metrics;
  show("#bossMetrics", Array.isArray(m?.bosses));
  if (Array.isArray(m?.bosses)) {
    const count = m.bosses.reduce((sum, b) => sum + b.attempts, 0);
    $("#bossSummary").textContent = `Gen ${t.detail.generation} · ` +
      (count ? `${fmt(count)} fight${count === 1 ? "" : "s"}` : "No boss encounters");
    show("#bossResults", count > 0);
    const name = (b) => itemName(b.boss.replace(/_BOSS$/, ""));
    renderRows("#bossRows", m.bosses.map((b) => [
      b.act, name(b), `${b.wins} / ${b.attempts}`, pct(b.wins / b.attempts),
      b.hp?.toFixed(1), b.damage == null ? null : pct(b.damage / 100),
      b.deck?.toFixed(1), b.relics?.toFixed(1), b.energy?.toFixed(2), b.damage_samples,
    ]));
    $("#bossDecks").replaceChildren(...m.bosses.filter((b) => b.cards?.length).map((b) =>
      actNode("p", `Act ${b.act} · ${name(b)} — ` +
        b.cards.map((c) => itemName(c.model_id) + " ×" + c.count).join(", "))));
  }
  show("#actMetrics", !!m);
  if (!m) return;
  const ratio = (n, total) => total ? `${n} / ${total} · ${pct(n / total)}` : "—";
  $("#metricSummary").textContent = `Gen ${t.detail.generation} · ${m.trials} completed trials`;
  renderStats("#decisionStats", [
    ["Elite chosen when optional", ratio(m.elite_taken, m.elite_offered)],
    ["Forced elite fights", m.elite_forced],
    ["Elite wins, including forced", ratio(m.elite_wins, m.elite_taken + m.elite_forced)],
    ["Relic rewards taken", ratio(m.relic_taken, m.relic_offered)],
    ["Relic rewards skipped", m.relic_skipped],
    ...(Number.isInteger(m.reward_fights) ? [["Fights after optional rewards", m.reward_fights]] : []),
    ["Shop purchases / affordable relics", ratio(m.shop_bought, m.shop_offered)],
  ]);
  renderRows("#floorMetrics", m.floors.map((f) => [f.act, f.row, f.trials, f.mean_relics.toFixed(2)]));
  renderRows("#relicMetrics", m.relics.map((r) => [
    itemName(r.model_id), r.acts, r.clears, r.acts ? pct(r.clears / r.acts) : null,
  ]));
}

function actCell(seed, index, trial) {
  const value = trialProgress(trial);
  const label = value == null ? "Pending" : value === 100 ? "Cleared" : "Row " + trial.route.at(-1).row;
  const act = trial?.acts?.length ?? trial?.act_count;
  const button = actNode("button", act ? "Act " + act + " · " + label : label, "act-cell");
  button.dataset.cell = index;
  button.disabled = !trial;
  button.title = trial
    ? `${seed}, draw ${trial.draw}: ${outcome(trial)}, ${actScore(trial)}, ${trial.fights} fights, ${trial.hp}/${trial.max_hp} HP`
    : seed + ": Pending";
  button.setAttribute("aria-label", button.title);
  return button;
}

function actInventory(trial) {
  const panel = $("#actInventory");
  if (!trial) {
    panel.textContent = "Awaiting trial results";
    return;
  }
  if (!trial.deck) {
    panel.textContent = "Loading generation...";
    return;
  }
  const { hp, max_hp, boss, fights, steps, route, deck, relics } = trial;
  panel.replaceChildren(
    actNode("strong", trial.seed + " · Draw " + trial.draw),
    actNode("p", `${outcome(trial)} · ${hp} / ${max_hp} HP`),
    actNode("p", actScore(trial), "act-score"),
    actNode("p", "Neow: " + itemName(trial.opening)),
    actNode("p", `Boss: ${itemName(boss.replace(/_BOSS$/, ""))} · ${fights} fights · ${steps} steps`),
  );
  for (const a of trial.acts ?? [{ route }]) {
    panel.append(actNode("h3", a.act ? "Act " + a.act + " · " + itemName(a.boss.replace(/_BOSS$/, "")) : "Route"));
    if (a.act) panel.append(actNode("p", itemName(a.ancient) + ": " + itemName(a.opening) +
      " · " + a.kills + " kills · " + a.hp + " HP"));
    const path = actNode("ol");
    for (const { row, col, point_type } of a.route)
      path.append(actNode("li", `${row}. ${point_type} (col ${col})`));
    panel.append(path);
  }

  function entry(id, upgrades, count) {
    const el = actNode("div", null, "item");
    el.title = id;
    const suffix = upgrades > 1 ? "+" + upgrades : upgrades ? "+" : "";
    el.append(
      actNode("b", (count > 1 ? count + " × " : "") + itemName(id) + suffix, upgrades ? "upgraded" : ""),
      actNode("span", itemEffect(id, upgrades)),
    );
    panel.append(el);
  }
  panel.append(actNode("h3", "Deck · " + deck.length + " cards"));
  for (const [id, cards] of Map.groupBy(deck, (card) => card.model_id)) {
    for (const [level, copies] of Map.groupBy(cards, (card) => card.upgrades))
      entry(id, level, copies.length);
  }
  panel.append(actNode("h3", "Relics · " + relics.length));
  for (const id of relics) entry(id, 0, 1);
}

function trainingControls(id, t, saved, limit, retryEvaluation = false) {
  const running = t.status === "running";
  const stopping = running && t.cancelling;
  const status = stopping ? "stopping" : t.status;
  const badge = $("#" + id.toLowerCase() + "Status");
  if (badge.dataset.status !== status) {
    badge.dataset.status = status;
    badge.replaceChildren(actNode("span", title(status), "status " + status));
  }
  const locked = simulator.locked || !!t.blocked;
  show("#new" + id, !running && saved);
  $("#new" + id).disabled = locked || simulator.data.busy || running;
  const start = $("#start" + id);
  start.disabled = locked || (running ? stopping : simulator.data.busy || (limit && !retryEvaluation));
  start.classList.toggle("stop", running);
  if (running || limit) start.removeAttribute("aria-haspopup");
  else start.setAttribute("aria-haspopup", "dialog");
  if (running) start.innerHTML = icon("square") + (stopping ? "Stopping" : "Stop");
  else if (retryEvaluation) start.innerHTML = icon("play") + "Run evaluation";
  else if (limit) start.textContent = "Limit reached";
  else start.innerHTML = icon("play") + (saved ? "Continue" : "Start training");
  const error = "#" + id.toLowerCase() + "Error";
  $(error).textContent = t.error || "";
  show(error, !!t.error);
}

function ppoPoints(difference, digits = 1) {
  const value = (difference * 100).toFixed(digits);
  return Number(value) === 0 ? (0).toFixed(digits) : (difference > 0 ? "+" : "") + value;
}

function ppoRegression(reports, interval) {
  // Repeated maps do not give independent observations. Show a descriptive
  // warning only when even the most favorable resolution of missing results
  // cannot close the gap. No invalid result is scored or imputed in the table.
  const six = reports.slice(-6);
  const status = $("#ppoRegression");
  status.dataset.alert = "false";
  if (six.length < 6 || six.some((r, i) => !r.valid || r.valid + r.invalid !== 100 ||
      (i && r.update - six[i - 1].update !== interval))) {
    status.textContent = "Trend checks need six consecutive full campaign evaluations with valid games.";
    return;
  }
  const prior = six.slice(0, 3), recent = six.slice(3);
  const metrics = [["clears", "Act 1 clear rate"], ["act3", "Act 3 reach rate"]];
  const declines = metrics.filter(([key]) => {
    const earlier = prior.reduce((n, s) => n + s[key], 0);
    return recent.every((s) => (s[key] + s.invalid + 5) * prior.length <= earlier);
  }).map(([, label]) => label);
  const range = (rows) => fmt(rows[0].update) + "–" + fmt(rows.at(-1).update);
  status.dataset.alert = String(!!declines.length);
  status.textContent = declines.length
    ? `Sustained decline in ${declines.join(" and ")}. Each check at updates ${range(recent)} fell at least five points below the average for ${range(prior)}, even allowing for invalid games.`
    : `No sustained decline flagged in Act 1 clears or Act 3 reach at updates ${range(recent)} against ${range(prior)}.`;
}

const ppoComparison = {
  refresh(t) {
    const reports = t.campaign_assessments ?? [];
    const visible = t.mixed && reports.length >= 2 && reports.every((r) => r.mixed && r.areas);
    show("#ppoComparison", visible);
    if (!visible) return;
    // Avoid rebuilding open selectors between campaign evaluations.
    if (this.run === t.run_id && this.latest === reports.at(-1).update) return;
    if (this.run !== t.run_id) {
      this.run = t.run_id;
      this.from = this.to = null;
    }
    this.latest = reports.at(-1).update;
    ppoRegression(reports, t.campaign_interval);
    this.render(reports);
  },
  render(reports) {
    const from = $("#ppoCompareFrom"), to = $("#ppoCompareTo");
    // An unset selection follows the newest two checks on each refresh.
    const choose = (select, choices, selected) => {
      const choice = choices.find((r) => r.update === selected) ?? choices.at(-1);
      select.replaceChildren(...choices.slice().reverse().map(({ update }) => {
        const option = actNode("option", "Update " + fmt(update));
        option.value = update;
        return option;
      }));
      select.value = choice.update;
      return choice;
    };
    const later = choose(to, reports.slice(1), this.to);
    const earlier = choose(from, reports.filter((r) => r.update < later.update), this.from);
    to.onchange = () => {
      this.to = Number(to.value) === reports.at(-1).update ? null : Number(to.value);
      if (this.from >= Number(to.value)) this.from = null;
      this.render(reports);
    };
    from.onchange = () => {
      this.from = Number(from.value);
      this.render(reports);
    };
    $("#ppoCompareEarlier").textContent = "Update " + fmt(earlier.update);
    $("#ppoCompareLater").textContent = "Update " + fmt(later.update);
    $("#ppoCompareInvalid").textContent = `Invalid games excluded · ${earlier.invalid} at update ${fmt(earlier.update)} and ${later.invalid} at update ${fmt(later.update)}.`;
    const totals = (label, key, area) => {
      const [a, b] = [earlier, later].map((r) => area ? r.areas[area] : r);
      const score = (r) => r.valid ? `${r[key]} / ${r.valid} · ${pct(r[key] / r.valid)}` : null;
      const change = a.valid && b.valid ? ppoPoints(b[key] / b.valid - a[key] / a.valid) : null;
      return [label, score(a), score(b), change];
    };
    renderRows("#ppoCompareRows", [
      totals("Act 1 clears", "clears"), totals("Overgrowth", "clears", "overgrowth"),
      totals("Underdocks", "clears", "underdocks"), totals("Act 3 reached", "act3"),
      totals("Overgrowth", "act3", "overgrowth"), totals("Underdocks", "act3", "underdocks"),
      totals("Campaign wins", "victories"),
    ]);
  },
};

function ppoCampaignResults(t) {
  const reports = t.campaign_assessments ?? [];
  const last = reports.at(-1);
  const pending = ppoCampaignDue(t);
  show("#ppoCampaignPanel", t.extended || pending || last);
  if (!t.extended && !pending && !last) return;
  $("#ppoCampaignInterval").textContent = t.campaign_interval;
  $("#ppoCampaignAreaNote").textContent = t.mixed
    ? "The 100 games alternate between Overgrowth and Underdocks with returning-player rewards." : "";
  show("#ppoCampaignScores", !!last);
  $("#ppoCampaignEvaluation").textContent = pending ? "Pending at update " + t.update
    : last ? (last.valid ? pct(last.victories / last.valid) + " wins" : "No valid games") + " at update " + last.update
    : "Next at update " + (Math.floor(t.update / t.campaign_interval) + 1) * t.campaign_interval;
  renderRows("#ppoCampaignAssessments", reports.slice().reverse().map((s) => [
    s.update, s.clears, s.act3, s.victories + " / " + s.valid, s.invalid,
  ]));
}

function ppoCombatChecks(t) {
  show("#ppoChecks", t.action);
  if (!t.action) return;
  const reports = t.assessments.filter((row) => row.probe);
  const latest = reports.at(-1);
  if (t.baseline_probe) reports.unshift(t.baseline_probe);
  const previous = reports.at(-2);
  $("#ppoCheckUpdate").textContent = latest ? "Update " + latest.update :
    `Waiting for the first ${ppoVersion(t)} assessment`;
  const gap = (p) => p.strike_exact - p.strike_short;
  show("#ppoCheckChanges", !!previous);
  if (previous) {
    const change = (key) => ppoPoints(latest.probe[key] - previous.probe[key]);
    $("#ppoCheckChanges").textContent = [
      "Change in percentage points since update " + previous.update,
      "Defend against Buff " + change("defend_buff"),
      "Defend against Defend " + change("defend_defend"),
      "Strike for exact damage " + change("strike_exact"),
      "Strike gap " + ppoPoints(gap(latest.probe) - gap(previous.probe), 2),
    ].join(" · ");
  }
  show("#ppoCheckScores", reports.length > 0);
  renderRows("#ppoCheckRows", reports.reverse().map((row) => {
    const p = row.probe;
    return [row === t.baseline_probe ? row.update + " · Baseline" : row.update,
      pct(p.defend_attack), pct(p.defend_buff), pct(p.defend_defend),
      pct(p.strike_exact), pct(p.strike_short), ppoPoints(gap(p), 2), pct(p.two_exact), pct(p.two_short)];
  }));
}

// A run can contain several architectures. Use the saved rows, since the
// requested upgrade can still roll back until the first successful save.
function ppoSnapshot(t) {
  const latest = t.history.at(-1);
  const boundary = t.history.findLastIndex((h) =>
    !!h.action !== !!latest.action || !!h.combat !== !!latest.combat || !!h.context !== !!latest.context);
  const after = t.history[boundary]?.update ?? 0;
  return { ...t, history: t.history.slice(boundary + 1),
    assessments: t.assessments.filter((a) => a.update > after),
    campaign_assessments: (t.campaign_assessments ?? []).filter((a) => a.update > after) };
}

const ppoChoices = [
  ["Defend without an attack", "no_attack_defend", "no_attack"],
  ["Defend with a possible finish", "lethal_defend", "strike_lethal"],
  ["Strike toward a finish", "lethal_strike", "strike_lethal"],
  ["Rest at full HP", "full_hp_rest", "full_hp_rest_site"],
  ["Gold taken", "gold_take", "gold"],
];

function ppoOpportunities(counts, key) {
  return key === "gold" ? counts.gold_take + counts.gold_skip : counts[key];
}

function ppoTrend(rows) {
  show("#ppoTrends", rows.length > 1);
  if (rows.length < 2) return;
  const select = $("#ppoMetric");
  const hasLoss = rows.every((h) => Number.isFinite(h.outcome_loss));
  $("#ppoLossOption").disabled = !hasLoss;
  if (!hasLoss && select.value === "outcome_loss") select.value = "fitness";
  const hasChoices = rows.every((h) => h.behavior);
  $("#ppoDecisionOptions").disabled = !hasChoices;
  const choice = ppoChoices.find(([, key]) => key === select.value);
  if (choice && !hasChoices) select.value = "fitness";
  const pairFields = ["verified", "act3_bosses", "late_deck"];
  const hasPairs = rows.every((h) => Number.isInteger(h.pairs?.attempted) &&
    pairFields.every((key) => Number.isInteger(h.pairs[key])));
  $("#ppoReplayOptions").disabled = !hasPairs;
  const pair = pairFields.find((key) => "pairs_" + key === select.value);
  if (pair && !hasPairs) select.value = "fitness";
  const later = Number.isFinite(rows.at(-1).boss2);
  $("#ppoBoss2Option").disabled = $("#ppoBoss3Option").disabled = !later;
  if (!later && ["boss2", "boss3"].includes(select.value)) select.value = "fitness";
  const metric = select.value || "fitness";
  const behavior = hasChoices && choice;
  const replay = hasPairs && pair;
  const isRate = !!behavior || !!replay || ["clears", "act3", "victories", "boss2", "boss3"].includes(metric);
  const digits = metric === "fitness" ? 1 : metric === "entropy" ? 3 : 4;
  const counts = rows.map((h) => replay ? h.pairs[pair] : behavior ? h.behavior[metric] : h[metric]);
  let scores = counts, means = trailingMean(counts, 10);
  if (isRate) {
    // Divide pooled counts so a rare opportunity cannot outweigh a busy update.
    const totals = rows.map((h) => replay ? h.pairs.attempted :
      behavior ? ppoOpportunities(h.behavior, choice[2]) : h.games);
    const denominators = trailingMean(totals, 10);
    scores = counts.map((n, i) => totals[i] ? n / totals[i] : null);
    means = means.map((n, i) => denominators[i] ? n / denominators[i] : null);
  }
  $("#ppoHelp").textContent = "Hover, tap or use the arrow keys. " + (replay
    ? "Verified pairs as a share of all replay attempts. The mean pools up to 10 updates. Gaps mean no attempts."
    : behavior
    ? "Rates pool eligible choices across up to 10 displayed updates. Gaps mean no opportunities."
    : "The mean uses up to 10 displayed updates.");
  const unit = isRate ? .005 : metric === "fitness" ? 10 : 10 ** -digits;
  const format = isRate ? pct : (x) => x.toFixed(digits);
  const bottom = isRate ? 0 : Math.floor(Math.min(...scores) / unit) * unit;
  $("#ppoPlot").setAttribute("aria-label", (select.selectedOptions?.[0]?.textContent ?? metric) + " by update");
  fitnessPlot("#ppo", rows.map((h) => h.update), [
    { id: "Score", color: "sky", values: scores },
    { id: "Mean", color: "accent", values: means },
  ], (i) => "Update " + rows[i].update, { format, unit, bottom, axis: metric === "fitness" ? String : format });
}

// Keep a gap when a panel had no valid games. A point at zero is a real result.
function ppoEvaluationTrend(reports, field) {
  const rates = reports.map((r) => r.valid ? r[field] / r.valid : null);
  const peak = Math.max(.01, ...rates);
  const span = reports.at(-1).update - reports[0].update;
  let previous;
  const marks = rates.map((rate, i) => {
    if (rate === null) {
      previous = null;
      return "";
    }
    const x = span ? 3 + 114 * (reports[i].update - reports[0].update) / span : 60;
    const y = 31 - 28 * rate / peak;
    const line = previous ? `<line x1="${previous.x}" y1="${previous.y}" x2="${x}" y2="${y}"/>` : "";
    previous = { x, y };
    return line + `<circle cx="${x}" cy="${y}" r="2"><title>Update ${reports[i].update} · ${pct(rate)}</title></circle>`;
  });
  return '<svg viewBox="0 0 120 34" aria-hidden="true">' + marks.join("") + "</svg>";
}

function ppoHoldouts(t) {
  const panels = [["Act 1 wins", t.assessments, "wins"],
    ["Act 3 reached", t.campaign_assessments, "act3"],
    ["Campaign wins", t.campaign_assessments, "victories"]];
  $("#ppoHeldOut").replaceChildren(...panels.map(([label, reports, field]) => {
    const last = reports.at(-1);
    const row = actNode("div", null, "ppo-eval");
    const spark = actNode("span");
    if (last) spark.innerHTML = ppoEvaluationTrend(reports, field);
    const count = last?.valid ? last[field] + " / " + last.valid : "No valid games";
    const note = last ? `${count} · ${last.invalid} invalid · Update ${last.update}`
      : field !== "wins" && !t.extended ? "Requires expanded training" : "Awaiting evaluation";
    const environment = field === "wins" ? "Original Overgrowth" : "Returning · both areas";
    row.append(actNode("span", label), spark, actNode("strong", last?.valid ? pct(last[field] / last.valid) : "—"),
      actNode("small", t.mixed ? environment + " · " + note : note));
    return row;
  }));
}

function ppoBlocks(t) {
  const width = t.campaign_interval;
  show("#ppoBlockPanel", t.v10 && t.mixed && width);
  if (!t.v10 || !t.mixed || !width) return;
  $("#ppoBlockTitle").textContent = `Results every ${fmt(width)} updates`;
  const recurring = new Map(t.campaign_assessments.map((r) => [r.update, r]));
  const rotating = new Map((t.generalization ?? []).map((r) => [r.update, r]));
  const extra = !!t.generalization_interval || rotating.size > 0;
  show("#ppoRotatingHead", extra);
  show("#ppoRotatingNote", extra);
  // Group by the scheduled checkpoint, independent of the chart's trailing window.
  const blocks = new Map();
  for (const row of t.history) {
    const end = Math.ceil(row.update / width) * width;
    if (!blocks.has(end)) blocks.set(end, []);
    blocks.get(end).push(row);
  }
  const count = (n, name, plural = "s") => fmt(n) + " " + name + (n === 1 ? "" : plural);
  const cell = (heading, result, waiting) => {
    const td = actNode("td");
    td.dataset.label = $(heading).textContent;
    if (!result) td.append(actNode("span", waiting));
    else if (!result.valid) td.append(actNode("span", "No valid games"), actNode("small", fmt(result.invalid) + " invalid"));
    else {
      const rates = `Act 1 ${pct(result.clears / result.valid)} · Act 3 ${pct(result.act3 / result.valid)}`;
      const bosses = Number.isInteger(result.boss3) ? count(result.boss3, "final boss", "es") + " · " : "";
      const games = result.training
        ? count(result.valid, "game") + (result.replacements == null ? "" : ` · ${fmt(result.replacements)} replaced`)
        : `${fmt(result.valid)} valid · ${fmt(result.invalid)} invalid`;
      td.append(actNode("strong", rates), actNode("span", bosses + count(result.victories, "win")), actNode("small", games));
    }
    return td;
  };
  $("#ppoBlocks").replaceChildren(...Array.from(blocks, ([end, rows]) => {
    const first = rows[0].update, last = rows.at(-1).update;
    const range = first === last ? fmt(last) : fmt(first) + "–" + fmt(last);
    const heading = actNode("th");
    heading.scope = "row";
    heading.append(actNode("strong", range), actNode("small", rows.length < width ? "Partial" : "Complete"));
    const sum = (key) => rows.every((r) => Number.isInteger(r[key])) ? rows.reduce((n, r) => n + r[key], 0) : null;
    const training = { training: true, valid: sum("games"), clears: sum("clears"), act3: sum("act3"),
      boss3: sum("boss3"), victories: sum("victories"), replacements: sum("replacements") };
    const waiting = last < end ? "Due at " + fmt(end) : last === t.update && ppoCampaignDue(t) ? "Pending" : "No result";
    const tr = actNode("tr");
    tr.append(heading, cell("#ppoTrainingHead", training), cell("#ppoRecurringHead", recurring.get(end), waiting),
      ...(extra ? [cell("#ppoRotatingHead", rotating.get(end), waiting)] : []));
    return tr;
  }).reverse());
}

function ppoTotals(rows) {
  const totals = { games: 0, bosses: 0, clears: 0, act3: 0, victories: 0, decisions: 0, replacements: 0, retries: 0,
    abandoned: 0 };
  for (const row of rows) {
    for (const field of ["games", "bosses", "clears", "act3", "victories", "decisions"]) totals[field] += row[field];
    totals.replacements += row.replacements ?? 0;
    totals.abandoned += row.abandoned ?? 0;
    if (row.replacements == null) totals.retries += row.retries;
    for (const [key, count] of Object.entries(row.behavior ?? {})) totals[key] = (totals[key] ?? 0) + count;
  }
  return totals;
}

function ppoAreas(rows, campaign) {
  const visible = rows.every((row) => row.areas);
  show("#ppoAreaPanel", visible);
  if (!visible) return;
  const summarize = (samples) => ["overgrowth", "underdocks"].map((area) => {
    const sum = (field) => samples.reduce((n, row) => n + row.areas[area][field], 0);
    const valid = sum("valid");
    return [title(area), fmt(valid), valid ? pct(sum("clears") / valid) : "—",
      fmt(sum("act3")), fmt(sum("victories")), fmt(sum("invalid"))];
  });
  renderRows("#ppoTrainingAreas", summarize(rows));
  $("#ppoCampaignAreaLabel").textContent = campaign?.areas
    ? "Full campaign evaluation · Update " + fmt(campaign.update) : "Awaiting full campaign evaluation";
  renderRows("#ppoCampaignAreas", campaign?.areas ? summarize([campaign]) : []);
}

function ppoPairs(rows) {
  const visible = rows.every((row) => row.v10 && row.pairs);
  show("#ppoPairs", visible);
  if (!visible) return;
  const sum = (field) => fmt(rows.reduce((total, row) => total + row.pairs[field], 0));
  const balanced = rows.every((row) => row.balanced_replay);
  const boss = balanced || rows.every((row) => row.boss_replay);
  const forecast = boss || rows.every((row) => row.forecast);
  const coverage = forecast || rows.every((row) => row.coverage);
  const tactical = coverage || rows.every((row) => row.tactical);
  $("#ppoPairTitle").textContent = balanced ? "Balanced replay" : boss ? "Boss replay" : forecast ? "Forecast replay" : coverage ? "Coverage replay"
    : tactical ? "Tactical replay" : "Targeted replay";
  $("#ppoPairSummary").textContent = `Targets sampled ${sum("attempted")} · Reached ${sum("reached")} · Verified pairs ${sum("verified")}`;
  const outcomes = rows.every((row) => ["better", "worse", "tied"].every((key) => Number.isInteger(row.pairs[key])));
  show("#ppoPairOutcomes", outcomes);
  $("#ppoPairOutcomes").textContent = outcomes
    ? `Alternative campaign fitness compared with the original choice · ${sum("better")} better · ${sum("worse")} worse · ${sum("tied")} tied` : "";
  const stats = [["Rest sites", sum("rests")]];
  if (tactical) stats.push(["Regular fights", sum("combat")]);
  stats.push(["Elite fights", sum("elites")], ["Boss fights", sum("bosses")]);
  if (tactical) stats.push(["Act 1 deck choices", sum("early_deck")], ["Act 2–3 deck choices", sum("late_deck")]);
  else stats.push(["Deck choices", sum("late_deck")]);
  renderStats("#ppoPairStats", stats);
  let note = `Of the rest site pairs, ${sum("full_hp")} began at full HP. `;
  if (tactical) note += `Of the boss pairs, ${sum("act3_bosses")} came from Act 3. ` +
    `In ${sum("turn_flips")} combat pairs, only one choice led to victory that turn. `;
  if (coverage) note += `In ${sum("hp_swings")} combat pairs, the player's HP loss differed by the end of the turn cycle. ` +
    `In ${sum("fight_flips")} pairs, only one choice won the fight. These counts can overlap. `;
  $("#ppoPairNote").textContent = note + "Each verified pair compares two choices from the same decision.";
}

function ppoCountBar(label, count, total, previous) {
  const row = actNode("div", null, "ppo-bar");
  const track = actNode("div", null, "ppo-track");
  const rate = total ? count / total : null;
  const fill = actNode("div");
  fill.style.width = (rate ?? 0) * 100 + "%";
  track.append(fill);
  const values = [actNode("span", label), actNode("small", total ? fmt(count) + " / " + fmt(total) : "—"),
    actNode("strong", total ? pct(rate) : "—")];
  if (previous !== undefined) {
    const change = previous && total && previous.total ? ppoPoints(rate - previous.count / previous.total) + " pp"
      : previous ? "—" : "";
    values.push(actNode("small", change));
  }
  row.append(...values, track);
  return row;
}

const quietOptions = [
  ["Only Defends playable", "only"], ["Attack available", "attack"], ["Other Skill available", "skill"],
  ["Power available", "power"], ["Unclassified card available", "unknown"],
  ["Possible Strike finish", "finish"], ["Possible block synergy", "synergy"],
];
const quietOrder = [
  ["Only card played", "alone"], ["First of several", "first"],
  ["Between other plays", "middle"], ["Last of several", "last"],
];
const quietFields = ["quiet", "quiet_defend", "quiet_only_after",
  ...quietOptions.flatMap(([, key]) => ["quiet_" + key, "quiet_" + key + "_defend"]),
  ...quietOrder.map(([, key]) => "quiet_" + key)];

function ppoQuietChoices(rows) {
  // Older rows contribute to the original overall rate, never to these denominators.
  const measured = rows.filter((r) => quietFields.every((field) => Number.isInteger(r.behavior?.[field])));
  show("#ppoQuiet", rows.some((r) => Number.isInteger(r.behavior?.no_attack)));
  show("#ppoQuietDetail", measured.length > 0);
  $("#ppoQuietCoverage").textContent = measured.length
    ? `Playable card and turn order data cover ${fmt(measured.length)} of ${fmt(rows.length)} updates.`
    : "These updates did not record playable alternatives and play order together.";
  const summary = $("#ppoQuietSummary");
  if (!measured.length) {
    summary.textContent = "";
    return;
  }
  const c = ppoTotals(measured);
  const only = c.quiet_only_defend, played = c.quiet_defend;
  summary.textContent = !c.quiet ? "No eligible decisions in these updates."
    : !played ? `The policy never chose Defend in ${fmt(c.quiet)} eligible decisions.`
    : `Defend was the only playable card in ${fmt(only)} of ${fmt(played)} Defend decisions (${pct(only / played)}).` +
      (only ? ` In ${fmt(c.quiet_only_after)} of those ${fmt(only)}, the policy had already played a card that turn.` : "");
  $("#ppoQuietRates").replaceChildren(
    ppoCountBar("Another card playable", played - only, c.quiet - c.quiet_only),
    ...quietOptions.map(([label, key]) => ppoCountBar(label, c["quiet_" + key + "_defend"], c["quiet_" + key])));
  $("#ppoQuietOrder").replaceChildren(
    ...quietOrder.map(([label, key]) => ppoCountBar(label, c["quiet_" + key], played)));
}

function ppoTurnOutcomes(rows) {
  const measured = rows.filter((r) => Number.isInteger(r.behavior?.strict));
  show("#ppoTurns", measured.length > 0);
  if (!measured.length) return;
  const counts = ppoTotals(measured);
  const rate = (n, total) => total ? `${fmt(n)} / ${fmt(total)} (${pct(n / total)})` : "—";
  function group(title, key) {
    const total = counts[key], defends = counts[key + "_defend"];
    return [title, rate(defends, total), rate(counts[key + "_defend_win"], defends),
      rate(counts[key + "_other_win"], total - defends)];
  }
  renderRows("#ppoTurnRows", [group("Last energy", "strict"), group("Other possible finishes", "surplus"),
    group("No incoming attack", "quiet")]);
  $("#ppoTurnNote").textContent = `Turn evidence covers ${fmt(measured.length)} of ${fmt(rows.length)} updates. ` +
    "Last energy means a possible Strike finish with one energy, no free or X-cost plays and no usable potion. " +
    "Wins include the enemy response. Each decision counts, so one fight can appear more than once. " +
    "These choices came from different situations and cannot prove which move was better.";
}

function ppoBreakdown(history, campaign) {
  const choice = $("#ppoWindow").value || "100";
  const width = choice === "all" ? history.length : Number(choice);
  const rows = history.slice(-width);
  const now = ppoTotals(rows);
  ppoAreas(rows, campaign);
  ppoPairs(rows);
  ppoQuietChoices(rows);
  ppoTurnOutcomes(rows);
  const before = history.length >= width * 2 ? ppoTotals(history.slice(-2 * width, -width)) : null;
  const range = rows[0].update === rows.at(-1).update ? "Update " + rows[0].update
    : `Updates ${rows[0].update}–${rows.at(-1).update}`;
  $("#ppoSample").textContent = [range, fmt(now.games) + " games", fmt(now.decisions) + " decisions",
    fmt(now.replacements) + " replacements", now.abandoned && fmt(now.abandoned) + " confirmed abandonments",
    now.retries && fmt(now.retries) + " batch retries"].filter(Boolean).join(" · ");
  $("#ppoDeltaNote").textContent = before
    ? `Changes are in percentage points (pp) against the previous ${width} updates. A dash means no eligible decisions.`
    : "A dash means no data. Changes appear when a full previous window is available.";
  function bar(label, key, total = "games") {
    const previous = before && { count: before[key], total: ppoOpportunities(before, total) };
    return ppoCountBar(label, now[key], ppoOpportunities(now, total), previous);
  }
  $("#ppoStages").replaceChildren(bar("Act 1 boss reached", "bosses"), bar("Act 1 won", "clears"),
    bar("Act 3 reached", "act3"), bar("Campaign won", "victories"), bar("Wins after reaching Act 3", "victories", "act3"));
  show("#ppoChoicePanel", now.no_attack !== undefined);
  show("#ppoChoiceNote", now.no_attack !== undefined);
  $("#ppoChoices").replaceChildren(...ppoChoices.map((args) => bar(...args)));
  $("#ppoMetric").onchange = () => ppoTrend(rows);
  ppoTrend(rows);
}

function progressPanel(label, ratio, detail) {
  const panel = actNode("div", null, "ppo-act");
  const track = actNode("div", null, "ppo-track");
  const fill = actNode("div");
  fill.style.width = (ratio == null ? 0 : 100 * ratio) + "%";
  track.append(fill);
  panel.append(actNode("span", label), actNode("strong", ratio == null ? "—" : pct(ratio)),
    track, actNode("small", detail));
  return panel;
}

function ppoPhases(boss) {
  const phases = boss?.phases;
  show("#ppoPhases", !!phases?.samples);
  if (!phases?.samples) return;
  $("#ppoPhaseSample").textContent = `Tracked ${fmt(phases.samples)} of ${fmt(boss.attempts)} fights. ` +
    `Downed the first form in ${fmt(phases.downed_once)} and the second in ${fmt(phases.downed_twice)}. ` +
    "Each bar shows the share of tracked fights that reached that phase.";
  const counts = [phases.samples, phases.revived_once, phases.revived_twice];
  $("#ppoPhaseBars").replaceChildren(...counts.map((count, i) => {
    const deaths = phases.deaths[i];
    const detail = `${fmt(count)} reached · ${fmt(deaths)} ${deaths === 1 ? "death" : "deaths"}` +
      (i === 2 ? ` · ${fmt(phases.wins)} won` : "");
    return progressPanel("Phase " + (i + 1), count / phases.samples, detail);
  }));
}

function ppoBossReport(data) {
  const average = (n) => n == null ? null : n.toFixed(1);
  $("#ppoBossActs").replaceChildren(...[1, 2, 3].map((act) => {
    const visits = data.bosses.filter((b) => b.act === act);
    const fights = visits.reduce((sum, b) => sum + b.attempts, 0);
    const wins = visits.reduce((sum, b) => sum + b.wins, 0);
    const reached = fmt(fights) + " reached (" + pct(fights / data.games) + ")";
    return progressPanel("Act " + act + " boss win rate", fights ? wins / fights : null,
      reached + " · " + fmt(wins) + " won");
  }));
  ppoPhases(data.bosses.find((b) => b.act === 3 && b.boss === "TEST_SUBJECT_BOSS"));
  show("#ppoBossTable", data.bosses.length);
  renderRows("#ppoBossRows", data.bosses.map((b) => [
    "Act " + b.act + " · " + itemName(b.boss.replace(/_BOSS$/, "")),
    fmt(b.wins) + " / " + fmt(b.attempts), pct(b.wins / b.attempts),
    average(b.hp), average(b.deck), average(b.relics), b.damage == null ? null : pct(b.damage / 100),
    fmt(b.damage_samples),
  ]));
}

function ppoItemReport(data, kind) {
  const cards = kind === "cards";
  $("#ppoCards").ariaPressed = String(cards);
  $("#ppoRelics").ariaPressed = String(!cards);
  $("#ppoItemName").textContent = cards ? "Card" : "Relic";
  show("#ppoItemUpgrades", cards);
  const query = $("#ppoFindItem").value?.trim().toLowerCase() || "";
  const sort = $("#ppoItemSort").value || "games";
  const items = data[kind].map((row) => ({ ...row, label: itemName(row.name) }))
    .filter((r) => !query || r.label.toLowerCase().includes(query) || r.name.toLowerCase().includes(query))
    .sort((a, b) => (sort === "name" ? 0 : b[sort] - a[sort]) || a.label.localeCompare(b.label));
  const distinct = data[kind].filter((r) => r.gained).length;
  const copies = data[kind].reduce((n, r) => n + r.gained, 0);
  $("#ppoItemSummary").textContent = !items.length ? "No matching " + kind + "."
    : query ? fmt(items.length) + " matching " + kind
    : fmt(distinct) + " distinct " + kind + " gained · " + fmt(copies) + " additions · " +
      (copies / data.games).toFixed(1) + " per game";
  show("#ppoItemTable", items.length);
  const result = (n, games) => games ? fmt(n) + " (" + pct(n / games) + ")" : null;
  renderRows("#ppoItemRows", items.map((r) => [
    r.label, fmt(r.games), pct(r.games / data.games), fmt(r.gained),
    result(r.act3, r.games), result(r.wins, r.games), fmt(r.held), fmt(r.copies),
    ...(cards ? [fmt(r.upgraded)] : []),
  ]));
}

const ppoReport = {
  revision: 0,
  kind: "cards",
  async load(t) {
    const request = ++this.revision;
    const source = $("#ppoReportSource");
    const assessment = t.campaign_assessments.at(-1);
    $("#ppoPanelOption").disabled = !assessment;
    if (!assessment) source.value = "training";
    const panel = source.value === "evaluation";
    const window = panel ? "evaluation" : $("#ppoWindow").value || "100";
    const expected = panel ? assessment.update : t.update;
    const coverage = $("#ppoCoverage");
    source.onchange = $("#ppoRetryReport").onclick = () => this.load(t);
    show("#ppoRetryReport", false);
    // Keep the previous dated results (and search focus) until an automatic
    // refresh completes. A window or run switch must never show the old data.
    const selection = [t.run_id, window, t.history[0].update].join(":");
    if (this.selection !== selection || $("#ppoReportBody").hidden) {
      show("#ppoReportBody", false);
      coverage.textContent = "Loading campaign statistics…";
    }
    this.selection = selection;
    try {
      const data = await get("/api/ppo-stats/" + window);
      if (request !== this.revision) return;
      if (data.run_id !== t.run_id || data.update !== expected) {
        show("#ppoReportBody", false);
        coverage.textContent = "The checkpoint changed. Waiting for the next refresh.";
        show("#ppoRetryReport", true);
        return;
      }
      coverage.textContent = panel
        ? `Held-out update ${expected} · ${data.games} valid games · ${data.invalid} invalid`
        : `Training updates ${data.first}–${expected} · ${fmt(data.games)} games`;
      if (!data.games) return show("#ppoReportBody", false);
      ppoBossReport(data);
      const refresh = () => ppoItemReport(data, this.kind);
      const change = (kind) => {
        this.kind = kind;
        $("#ppoFindItem").value = "";
        refresh();
      };
      $("#ppoCards").onclick = () => change("cards");
      $("#ppoRelics").onclick = () => change("relics");
      $("#ppoFindItem").oninput = $("#ppoItemSort").onchange = refresh;
      refresh();
      show("#ppoReportBody", true);
    } catch (error) {
      if (request !== this.revision) return;
      show("#ppoReportBody", false);
      coverage.textContent = "Could not load boss and inventory statistics.";
      show("#ppoRetryReport", true);
    }
  },
};

function jobDuration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const n = Math.round(seconds);
  if (n < 60) return n + "s";
  if (n < 3600) return Math.floor(n / 60) + "m " + n % 60 + "s";
  return Math.floor(n / 3600) + "h " + String(Math.floor(n / 60) % 60).padStart(2, "0") + "m";
}

function ppoTiming(t) {
  const job = t.performance;
  show("#ppoTiming", !!job);
  if (!job) return;
  const time = (s) => !Number.isFinite(s) ? "—" : s >= 1 ? s.toFixed(2) + " s"
    : s > 0 && s < .001 ? "<1 ms" : Math.round(s * 1000) + " ms";
  const percent = (n) => Number.isFinite(n) ? n.toFixed(1) + "%" : "—";
  const rate = (n) => Number.isFinite(n) ? fmt(Math.round(n)) : "—";
  const ofTotal = (part, total) => Number.isFinite(part) && Number.isFinite(total)
    ? part.toFixed(1) + " of " + total.toFixed(1) : "—";
  const eta = t.status === "running" && !t.cancelling && Number.isFinite(job.eta_s);
  $("#ppoTimingSummary").textContent = [
    jobDuration(job.elapsed_s) + " elapsed",
    eta && "~" + jobDuration(job.eta_s) + " left" + (job.eta_partial ? " + untimed evaluations" : ""),
    job.updates && rate(job.games_per_min) + " games/min",
    job.updates && time(job.mean_s) + " per update",
  ].filter(Boolean).join(" · ");
  $("#ppoTimeScope").textContent = job.updates
    ? `${fmt(job.updates)} saved update${job.updates === 1 ? "" : "s"} in this job. Rates and update times exclude setup and evaluation.`
    : t.status === "running" && t.update < t.target
      ? "Update times and throughput appear after the first save." : "No updates saved in this job.";
  const evaluation = job.evaluation_parts ?? {};
  renderStats("#ppoTimeStats", [
    ["Simulator setup", time(job.setup_s)], ["Evaluation", time(job.evaluation_s)],
    ["First update", time(job.first_s)], ["Subsequent mean", time(job.warm_mean_s)],
    ["Latest update", time(job.latest_s)], ["Decisions per second", rate(job.decisions_per_s)],
    ...(Object.keys(evaluation).length ? [
      ["Act 1 checks", time(evaluation.act1)], ["Campaign checks", time(evaluation.campaign)],
      ...(Number.isFinite(evaluation.generalization) ? [["Rotating map checks", time(evaluation.generalization)]] : []),
      ["Combat probes", time(evaluation.probe)], ["Evaluation saves", time(evaluation.save)],
    ] : []),
  ]);
  const r = job.resources ?? {};
  const usage = (average, peak) => Number.isFinite(average) ? percent(average) + " / " + percent(peak) : "—";
  renderStats("#ppoResourceStats", [
    ["CPU mean / peak", usage(r.cpu_pct, r.cpu_peak_pct)],
    ["GPU mean / peak", usage(r.gpu_pct, r.gpu_peak_pct)],
  ]);
  $("#ppoResourceNote").textContent = fmt(r.samples ?? 0) +
    " system-wide samples. GPU tracks the busiest engine. A dash means no reading.";
  show("#ppoTimeBreakdown", job.updates > 0);
  if (!job.updates) return;
  const phases = [["Campaigns", "rollout"], ["Replay wait", "replay_wait"], ["Learning", "learning"],
    ["Checkpoint save", "save"], ["Other", "other"]];
  $("#ppoTimePhases").replaceChildren(...phases.map(([label, key]) => {
    const seconds = job.phases?.[key];
    const share = Number.isFinite(seconds) && job.mean_s > 0 ? seconds / job.mean_s : null;
    const row = actNode("div");
    const track = actNode("div", null, "ppo-track");
    const fill = actNode("div");
    fill.style.width = (share ?? 0) * 100 + "%";
    track.append(fill);
    row.append(actNode("span", label), track, actNode("strong", time(seconds)),
      actNode("small", share == null ? "—" : pct(share)));
    return row;
  }));
  $("#ppoTimeNote").textContent = `Mean ${time(job.mean_s)} · 95th percentile ${time(job.p95_s)}. Replay wait starts after the last campaign finishes.`;
  const d = job.detail ?? {};
  renderStats("#ppoLearningTimes", [
    ["Batch & forward pass", time(d.forward)], ["Loss", time(d.loss)],
    ["Backward pass", time(d.backward)], ["Adam optimizer", time(d.adam)],
  ]);
  renderStats("#ppoWorkerStats", [
    ["Worker occupancy", percent(d.worker_pct)], ["Last worker alone", time(d.worker_tail)],
    ["Trial duration", time(d.trial_mean)], ["Longest trial per update", time(d.trial_max)],
  ]);
  renderStats("#ppoWorkerTimes", [
    ["Simulator & transport", time(d.simulation)], ["Observation encoding", time(d.encoding)],
    ["Policy & sampling", time(d.inference)], ["Replay total", time(d.replay)],
    ["Replay encoding", time(d.replay_encoding)], ["Replay inference", time(d.replay_inference)],
    ...(Number.isFinite(d.native) ? [
      ["Host processing", time(d.native)], ["Response encoding", time(d.serialize)],
      ["Python decoding", time(d.decode)], ["Transport & waiting", time(d.transport)],
    ] : []),
    ...(Number.isFinite(d.native_play) ? [
      ["New run", time(d.native_construct)], ["Map generation", time(d.native_map)],
      ["Opening event", time(d.native_reset)], ["Room entry", time(d.native_room)],
      ["Playing cards", time(d.native_play)], ["Ending turns", time(d.native_end_turn)],
      ["Events", time(d.native_event)], ["Rewards", time(d.native_reward)],
      ["Choices", time(d.native_choice)], ["Act changes", time(d.native_advance)],
      ["Potions", time(d.native_potion)], ["Other actions", time(d.native_action)],
      ["Creatures", time(d.native_creatures)], ["Card piles", time(d.native_piles)],
      ["Legal actions", time(d.native_legal)], ["Observation", time(d.native_observation)],
      ["State hash", time(d.native_hash)], ["Other capture", time(d.native_capture)],
      ["Validation", time(d.native_validate)], ["Settling actions", time(d.native_settle)],
    ] : []),
    ...(Number.isFinite(d.choice_calls) ? [
      ["Choices ≥10 ms", ofTotal(d.slow_choices, d.choice_calls)],
      ["Time in slow choices", time(d.slow_choice_s)],
      ["Turn ends ≥10 ms", ofTotal(d.slow_turns, d.turn_calls)],
      ["Time in slow turn ends", time(d.slow_turn_s)],
    ] : []),
    ...(Number.isFinite(d.pair_base_games) ? [
      ["Replay alternatives", ofTotal(d.pair_alt_games, d.pair_base_games)],
      ["Paired base simulation", time(d.pair_base_simulation)],
      ["Alternative simulation", time(d.pair_alt_simulation ?? 0)],
    ] : []),
  ]);
}

const ppoView = {
  render(t) {
    ppoControls(t);
    const running = t.status === "running";
    const assessing = ["assessment", "campaign_assessment", "generalization"].includes(t.phase);
    const progress = $("#ppoProgress");
    show("#ppoProgress", running);
    if (running) {
      const current = assessing ? t.update : Math.min(t.target, t.update + 1);
      const phase = { rollout: "Playing campaigns", learning: "Learning", assessment: "Act 1 evaluation",
        campaign_assessment: "Campaign evaluation", generalization: "Rotating maps" };
      const preparing = !t.update && t.source?.parent_update && !t.source.actor_sha256
        ? "Preparing simulator and verifying policy " + fmt(t.source.update) : "Preparing simulator";
      $("#ppoStage").textContent = `Update ${current} / ${t.target} · ${phase[t.phase] ?? preparing}`;
      const measured = t.phase === "rollout" || (assessing && t.done > 0);
      if (measured) {
        progress.max = t.total;
        progress.value = t.done;
      } else progress.removeAttribute("value");
      const count = measured ? `${t.done} / ${t.total} games` : assessing ? `${t.total} maps` : "";
      $("#ppoCount").textContent = [count, t.retry && `Retry ${t.retry}`].filter(Boolean).join(" · ");
    } else {
      const saved = t.update ? "Saved at update " + fmt(t.update) : "Proximal policy optimization";
      $("#ppoStage").textContent = saved + (ppoCampaignDue(t) ? " · Campaign evaluation pending"
        : ppoAssessmentDue(t) ? " · Act 1 evaluation pending" : "");
      $("#ppoCount").textContent = simulator.data.busy ? "Another job is running"
        : t.update ? fmt(t.update * t.games_per_update) + " training games" : "";
    }
    const schedule = t.extended && t.combat ? (t.action ? "8,000" : "2,000") + " maps with up to 8 Act 3 revisits" :
      t.extended ? "Expanded training with 500 new maps" +
      (t.context ? " and up to 16 later-act revisits" : "") : "Original training on 20 maps";
    const reward = t.relic_bonus ? "Experimental relic bonus on" : "Outcome rewards only";
    const environment = t.mixed ? `Returning player · ${mixedSchedule}`
      : `Original Overgrowth · ${t.games_per_update} campaigns per update · ${schedule}`;
    const rate = Number.isFinite(t.learning_rate) ? " · Learning rate " + t.learning_rate : "";
    $("#ppoConfig").textContent = t.update || running
      ? `${ppoModel(t)}${rate} · ${environment} · ${reward}.`
      : supportsV10(t) ? `V8 by default · Choose a training objective for a new run · ${mixedSchedule}.`
      : supportsV9(t) ? `V8 with optional experimental V9 training · ${mixedSchedule}.`
      : `V8 action outcomes · ${t.games_per_update} campaigns per update. Live Play can launch a saved update.`;
    if (t.source) {
      const run = t.source.run_id ? " of run " + t.source.run_id : "";
      $("#ppoConfig").textContent += ` Warm start from update ${fmt(t.source.update)}${run}.`;
    }
    if (t.v8_backend === "cuda") $("#ppoConfig").textContent += " Learning uses CUDA (experimental).";
    ppoTiming(t);
    // Saved rows are immutable. Keep the selected chart point during progress polls.
    const key = [t.run_id, t.update, t.assessments.length, t.campaign_assessments?.length,
      t.generalization?.length, t.generalization_interval, t.extended, t.action, t.mixed, t.v9, t.v10,
      t.weighted, t.focused, t.tactical, t.coverage, t.forecast, t.boss_replay, t.balanced_replay, t.slow, t.baseline_probe?.update].join(":");
    if (this.historyKey === key) return;
    this.historyKey = key;
    const latest = t.history.at(-1);
    ppoReport.revision++;
    show("#ppoResults", !!latest);
    if (!latest) return;
    t = ppoSnapshot(t);
    $("#ppoScope").textContent = latest.action ? ppoVersion(t) + " performance" : "Before upgrade";
    const reports = Number.isFinite(latest.boss2);
    show("#ppoReport", reports);
    $("#ppoWindow").onchange = () => {
      ppoBreakdown(t.history, t.campaign_assessments.at(-1));
      if (reports) ppoReport.load(t);
    };
    $("#ppoWindow").onchange();
    ppoHoldouts(t);
    ppoBlocks(t);
    ppoComparison.refresh(t);
    renderStats("#ppoStats", [
      ["Update " + latest.update + " fitness", latest.fitness.toFixed(1)],
      ["Mean Act 1 floor", latest.floor.toFixed(2)],
      ["Act 1 boss reached", latest.bosses + " / " + latest.games],
      ["Act 1 wins", latest.clears], ["Act 3 reached", latest.act3], ["Campaign wins", latest.victories],
    ]);
    $("#ppoLearning").textContent = fmt(latest.decisions) + " decisions in update " + latest.update +
      (Number.isFinite(latest.outcome_loss) ? " · Outcome log loss " + latest.outcome_loss.toFixed(4) : "");
    const tracked = t.history.slice(-25).filter((row) => row.behavior);
    show("#ppoBehavior", tracked.length > 0);
    if (tracked.length) {
      const totals = ppoTotals(tracked);
      const rate = (key, total) => {
        const count = totals[key], opportunities = totals[total];
        return opportunities ? fmt(count) + " / " + fmt(opportunities) + " (" + pct(count / opportunities) + ")"
          : "—";
      };
      $("#ppoBehavior").textContent = [
        `Updates ${tracked[0].update}–${latest.update}`,
        "Defend on possible Strike finishes " + rate("lethal_defend", "strike_lethal"),
        "Defend without an attack " + rate("no_attack_defend", "no_attack"),
        "Full HP heals with Smith available " + rate("full_hp_rest", "full_hp_rest_site"),
        `Gold taken / skipped ${fmt(totals.gold_take)} / ${fmt(totals.gold_skip)}`,
      ].join(" · ") + ". Finish estimates use one or two basic Strikes against one enemy without active powers. Relics and on-play effects can change the result.";
    }
    renderRows("#ppoHistory", t.history.slice(-25).reverse().map((h) => [
      h.update, h.fitness.toFixed(1), h.floor.toFixed(2), h.curriculum, h.pickups,
      h.relic_offered ? h.relic_skipped + " / " + h.relic_offered : null, h.relic_bonus ? "+2" : "Off",
      fmt(h.decisions), fmt(h.steps),
      h.entropy.toFixed(3), h.kl.toFixed(4), h.outcome_loss?.toFixed(4), h.policy_loss.toFixed(4), h.value_loss.toFixed(4),
      h.replacements ?? (h.retries + " batch retries"),
    ]));
    const result = t.assessments.at(-1);
    show("#ppoScores", !!result);
    $("#ppoEvaluation").textContent = result
      ? (result.valid ? pct(result.wins / result.valid) + " wins" : "No valid games") + " at update " + result.update
      : ppoAssessmentDue(t) ? "Pending at update " + t.update
      : "Next at update " + (Math.floor(t.update / t.interval) + 1) * t.interval;
    $("#ppoEvaluationNote").textContent = `Every ${t.interval} updates, the frozen policy plays the same 50 unseen maps. ` +
      "This test uses the original Overgrowth setup with zero prior runs. Only valid games count. Evaluation results never affect training.";
    renderRows("#ppoAssessments", t.assessments.slice().reverse().map((s) => [
      s.update, s.wins + " / " + s.valid, s.bosses, s.floor, s.kills, s.invalid,
    ]));
    ppoCampaignResults(t);
    ppoCombatChecks(t);
  },
};

const actView = {
  sortKey: "generation",
  descending: true,
  sortBy(key) {
    this.descending = key !== this.sortKey || !this.descending;
    this.sortKey = key;
  },
  champions(history) {
    // Keep the underlying history chronological for the selector and latest stats.
    return history.map(historyScores).sort((a, b) => {
      const x = a[this.sortKey], y = b[this.sortKey];
      if (Number.isFinite(x) !== Number.isFinite(y)) return Number.isFinite(x) ? -1 : 1;
      return (this.descending ? y - x : x - y) || b.generation - a.generation;
    });
  },
  generation: null,
  network: null,
  cell: null,
  reset() {
    this.generation = this.network = this.cell = null;
    speciesChart.pinned = speciesChart.history = null;
    speciesChart.selected = speciesChart.against = null;
    this.historyKey = this.summaryGeneration = this.optionsKey = this.trialKey = this.assessmentKey = null;
    $("#actHistory").replaceChildren();
    $("#holdoutScores").replaceChildren();
    $("#campaignResults").replaceChildren();
  },
  render(t) {
    const running = t.status === "running";
    const limit = t.generation >= t.limit;
    trainingControls("Act", t, t.run_id !== 0, limit);
    campaignProgress(t);
    show("#actConfig", !!(t.run_id && t.schedule));
    $("#actConfig").textContent = campaignConfig(t);
    show("#actLegacy", t.legacy && !running && !limit);
    $("#actLegacy").textContent = legacyContinuation;
    this.history(t);
    assessments(t);
    const report = simulator.data.holdout;
    show("#actHoldout", !!report && report.run_id === t.run_id);
    if (report && report.run_id === t.run_id && !$("#holdoutScores").childElementCount) {
      renderRows("#holdoutScores", report.scores.map((s) =>
        [s.generation, s.wins + " / " + s.valid, s.bosses, s.floor, s.kills, s.win_hp, s.invalid]));
    }
    campaignPanel(t, t.history.find((h) => h.generation === this.generation) ?? t.history.at(-1));
    this.population(t);
  },
  history(t) {
    // Committed champions are immutable within a run.
    const key = [t.generation, t.status, this.sortKey, this.descending].join(":");
    if (this.historyKey !== key) {
      this.historyKey = key;
      actTrends(t.history);
      $("#actSelection").textContent = t.selective
        ? "Champions rank by mean fitness across training maps, then boss clears. A shared set of qualification trials ranks the top ten for breeding and Live Play."
        : "Champions rank by boss clears, then mean fitness. Legacy generations use kills after clears.";
      speciesChart.render(t);
      for (const button of document.querySelectorAll("#actHistoryHead button")) {
        const header = button.parentElement;
        if (button.dataset.sort === this.sortKey)
          header.setAttribute("aria-sort", this.descending ? "descending" : "ascending");
        else header.removeAttribute("aria-sort");
      }
      const body = $("#actHistory");
      const pick = $("#actGeneration");
      pick.replaceChildren(new Option(t.status === "running" ? "Follow live" : "Latest generation", ""));
      document.querySelectorAll("#actTraining .act-seed").forEach((el, i) => {
        el.hidden = t.adaptive && i > 0;
        el.textContent = t.adaptive ? "Maps" : "Map " + (i + 1);
      });
      if (!t.history.length) {
        const empty = actNode("td", "No completed generations");
        empty.colSpan = t.adaptive ? 8 : 9;
        body.replaceChildren(actNode("tr"));
        body.firstChild.append(empty);
      } else {
        body.querySelector("td[colspan]")?.parentElement.remove();
        for (const h of t.history)
          pick.add(new Option("Generation " + h.generation, h.generation), 1);
        const existing = new Map(Array.from(body.rows, (row) => [Number(row.dataset.generation), row]));
        this.champions(t.history).forEach((h, index) => {
          const prior = existing.get(h.generation);
          if (prior) {
            if (body.rows[index] !== prior) body.insertBefore(prior, body.rows[index]);
            return;
          }
          const row = actNode("tr");
          row.dataset.generation = h.generation;
          const name = actNode("td");
          name.append(actNode("button", slotLabel(h.network)));
          row.append(actNode("th", h.generation), name,
            actNode("td", h.fitness == null ? "Legacy" : fitnessLabel(h.fitness)),
            actNode("td", h.points.toFixed(2)), actNode("td", fitnessLabel(h.avg_fitness, 2)),
            actNode("td", h.clears.toFixed(2)), actNode("td", h.furthest));
          if (t.adaptive) {
            const cell = actNode("td");
            cell.append(actNode("button", `View ${h.cases.length} maps`));
            row.append(cell);
          } else h.cases.forEach((trial, i) => {
            const cell = actNode("td");
            const button = actCell(trial.seed, i, trial);
            button.textContent = trial.seed + " · " + button.textContent;
            cell.append(button);
            row.append(cell);
          });
          body.insertBefore(row, body.rows[index] ?? null);
        });
      }
    }
    $("#actGeneration").value = this.generation ?? "";
  },
  population(t) {
    const d = this.generation && this.generation !== t.detail?.generation ? null : t.detail;
    const generation = this.generation ?? d?.generation ?? t.generation;
    const champion = t.history.find((h) => h.generation === generation);
    // During a live batch, only the last committed generation has population statistics.
    const summary = champion ?? t.history.at(-1);
    if (this.summaryGeneration !== summary?.generation) {
      this.summaryGeneration = summary?.generation;
      actStats(summary);
    }
    if (!d) {
      show("#actMetrics", false);
      show("#bossMetrics", false);
    }
    show("#actPopulation", !!(d || champion));
    if (!d && !champion) return;
    $("#actPopulationTitle").textContent = "Generation " + generation +
      (!d ? " · Champion only" : d.complete ? " · Complete" : t.status === "running" ? " · Live" : " · Partial");
    for (const row of $("#actHistory").rows)
      row.classList.toggle("selected", Number(row.dataset.generation) === generation);

    const cases = d?.cases ?? champion.cases;
    const seeds = champion ? champion.cases.map((c) => c.seed) : t.seeds;
    const rows = Array.from({ length: campaignSize(t) }, (_, id) => {
      const results = cases.filter((r) => r.network === id);
      return {
        id,
        species: d?.members?.[id] ?? (id === champion?.network ? champion.species_id : null),
        results,
        cells: seeds.map((seed) => results.find((r) => r.seed === seed)),
        clears: results.reduce((total, r) => total + (r.clears ?? Number(r.outcome === "boss_clear")), 0),
        fitness: results.length && results.length === seeds.length && results.every((r) => Number.isFinite(r.fitness))
          ? results.reduce((sum, r) => sum + r.fitness, 0) / results.length : null,
        points: results.reduce((sum, r) => sum + r.points, 0),
      };
    });
    const selected = rows[this.network ?? champion?.network] ?? rows.find((r) => r.results.length) ?? rows[0];
    const active = selected.cells[this.cell] ? this.cell : selected.cells.findIndex(Boolean);
    const order = $("#actSort").value;
    const key = [generation, d?.complete, d?.members, champion?.network, order, selected.id, active,
      ...cases.map((r) => r.trace_sha256)].join(":");
    if (key === this.optionsKey) return;
    this.optionsKey = key;
    if (d) decisionMetrics(t);
    const legacy = champion != null && champion.fitness == null;
    $("#actRank").textContent = legacy ? "Clears, then kills" :
      t.selective ? "Mean fitness, then clears" : "Clears, then mean fitness";
    if (order === "rank") {
      rows.sort((a, b) => {
        // Partial trials show progress only. Keep them below completed models.
        if (a.results.length !== b.results.length) return b.results.length - a.results.length;
        if (a.results.length !== seeds.length) return 0;
        if (legacy) return b.clears - a.clears || b.points - a.points;
        return t.selective ? b.fitness - a.fitness || b.clears - a.clears
          : b.clears - a.clears || b.fitness - a.fitness;
      });
    }
    this.networkOptions(rows, selected, seeds.length);
    this.inspect(seeds, selected, active, champion, generation);
  },
  networkOptions(rows, selected, count) {
    const pick = $("#actNetworkPick");
    pick.replaceChildren(...rows.map((row) => {
      const score = row.results.length === count
        ? (row.fitness == null ? "" : fitnessLabel(row.fitness) + " fitness/map · ") + row.points + " kills"
        : row.results.length + " / " + count + " trials";
      const species = row.species ? ` · S${row.species}` : "";
      return new Option(slotLabel(row.id) + species + " · " + score, row.id);
    }));
    pick.value = selected.id;
  },
  inspect(seeds, selected, active, champion, generation) {
    $("#actNetwork").textContent = (selected.id === champion?.network ? "Champion " : "Network ") + slotLabel(selected.id) +
      (selected.species ? ` · Species ${selected.species}` : "");
    $("#actInspector .network-count").textContent = `${selected.results.length} / ${seeds.length} trials`;
    const trial = selected.cells[active];
    const trialKey = [generation, selected.id, active, ...selected.cells.map((r) => r?.trace_sha256)].join(":");
    if (this.trialKey === trialKey) return;
    this.trialKey = trialKey;
    $("#actInspector").scrollTop = 0;
    $("#actTrials").dataset.network = selected.id;
    $("#actTrials").replaceChildren(...selected.cells.map((r, i) => {
      const button = actCell(seeds[i], i, r);
      button.textContent = seeds[i] + " · " + button.textContent;
      button.ariaPressed = String(i === active);
      return button;
    }));
    actInventory(trial);
  },
};

document.addEventListener("DOMContentLoaded", () => {
  $("#livePpo").onclick = () => livePlay.switchSource("ppo");
  $("#liveCampaign").onclick = () => livePlay.switchSource("campaign");
  $("#liveGeneration").onchange = (e) => livePlay.select(Number(e.target.value));
  $("#liveRanks").onclick = (e) => {
    const row = e.target.closest("tr[data-model]");
    if (row) livePlay.select(Number(row.dataset.model));
  };
  $("#liveLaunch").onclick = () => livePlay.launch();
  const ramp = progressStops.map(([stop, color]) => color + " " + stop + "%").join(", ");
  document.querySelectorAll("#twoFights .bench-key").forEach((key) => {
    key.innerHTML = `<div class="progress-scale"><span>Lost fight 1</span><span>Act 1 boss defeated</span></div>
      <div class="progress-ramp" style="background:linear-gradient(to right, ${ramp})"></div>
      <div class="progress-key"><span style="--swatch:${progressColor(20)}">Lost fight 2</span>
      <span style="--swatch:${progressColor(40)}">Won both fights</span><span>Pending</span></div>`;
  });
  // app.js reports failed polls without rendering the simulator.
  new MutationObserver(() => {
    if (!$("#problem").hidden) {
      $("#newTraining").disabled = true;
      simulator.updateLaunch();
    }
  }).observe($("#problem"), { attributes: true, attributeFilter: ["hidden"] });

  async function requestTraining({ generation, update, run_id }, { kind, stop, ...options } = {}) {
    const act = kind === "act";
    const ppo = kind === "ppo";
    const path = ppo ? "/api/ppo-training" : act ? "/api/act-training" : "/api/training";
    const errorBox = ppo ? "#ppoRequestError" : act ? "#actRequestError" : "#trainingError";
    const position = ppo ? { update } : { generation };
    simulator.beginRequest();
    show(errorBox, false);
    try {
      const response = await fetch(path + (stop ? "/cancel" : ""), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...position, run_id, ...options }),
      });
      if (!response.ok)
        throw new Error(
          response.status === 409
            ? "The checkpoint changed or another job is running. Check the current status before retrying."
            : "Training request failed.",
        );
    } catch (error) {
      $(errorBox).textContent = error.message;
      show(errorBox, true);
    } finally {
      simulator.finishRequest();
    }
  }
  function switchMode(mode) {
    if (simulator.mode === mode) return;
    simulator.mode = mode;
    simulator.render();
    refresh();
  }
  $("#actMode").onclick = () => switchMode("act");
  $("#ppoMode").onclick = () => switchMode("ppo");
  $("#startPpo").onclick = () => {
    const t = simulator.data.ppo;
    if (t.status === "running") return requestTraining(t, { kind: "ppo", stop: true });
    if (finalPpoAssessment(t)) return requestTraining(t, { kind: "ppo", fresh: false, updates: 0,
      ...ppoSettings(t, t.extended, t.relic_bonus) });
    simulator.openLaunch(t.update === 0, "ppo");
  };
  $("#newPpo").onclick = () => simulator.openLaunch(true, "ppo");
  $("#warmPpo").onclick = () => simulator.openLaunch(true, "ppo", { warm: true });
  $("#overnightPpo").onclick = () => simulator.openLaunch(true, "ppo", { warm: true, overnight: true });
  $("#ppoDecisionOptions").replaceChildren(...ppoChoices.map(([name, key]) => {
    const option = actNode("option", name);
    option.value = key;
    return option;
  }));
  speciesChart.bind();
  $("#twoFightMode").onclick = () => switchMode("two");
  $("#startAct").onclick = () => {
    const t = simulator.data.act;
    if (t.status === "running") return requestTraining(t, { kind: "act", stop: true });
    simulator.openLaunch(t.run_id === 0, "act");
  };
  $("#newAct").onclick = () => simulator.openLaunch(true, "act");
  function pickGeneration(generation, network = null, cell = null) {
    actView.generation = generation;
    actView.network = network;
    actView.cell = cell;
    const t = simulator.data.act;
    campaignPanel(t, t.history.find((h) => h.generation === generation) ?? t.history.at(-1));
    actView.population(simulator.data.act);
    $("#actGeneration").value = generation ?? "";
    refresh();
  }
  $("#actGeneration").onchange = (e) => pickGeneration(Number(e.target.value) || null);
  $("#testChampion").onclick = async () => {
    const t = simulator.data.act;
    const generation = actView.generation ?? t.generation;
    simulator.beginRequest();
    show("#campaignError", false);
    try {
      const response = await fetch("/api/campaign", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: t.run_id, generation, fresh_draw: $("#campaignDraw").value === "fresh" }),
      });
      if (!response.ok) throw new Error("Test unavailable. Check the selected generation and active job.");
    } catch (error) {
      $("#campaignError").textContent = error.message;
      show("#campaignError", true);
    } finally {
      simulator.finishRequest();
    }
  };
  $("#actHistoryHead").onclick = (event) => {
    const button = event.target.closest("button[data-sort]");
    if (!button || !simulator.data?.act) return;
    actView.sortBy(button.dataset.sort);
    actView.history(simulator.data.act);
    $("#actTraining .training-results .generation-scroll").scrollTop = 0;
  };
  $("#actHistory").onclick = (event) => {
    const row = event.target.closest("[data-generation]");
    if (!row) return;
    const generation = Number(row.dataset.generation);
    const champion = simulator.data.act.history.find((h) => h.generation === generation);
    const cell = event.target.dataset.cell;
    pickGeneration(generation, champion.network, cell == null ? null : Number(cell));
    $("#actInspector").scrollIntoView({ block: "start" });
  };
  $("#actSort").onchange = () => actView.population(simulator.data.act);
  $("#actNetworkPick").onchange = (event) => {
    actView.network = Number(event.target.value);
    actView.cell = null;
    actView.population(simulator.data.act);
  };
  $("#actTrials").onclick = (event) => {
    const cell = event.target.dataset.cell;
    if (cell == null) return;
    actView.network = Number($("#actTrials").dataset.network);
    actView.cell = Number(cell);
    actView.population(simulator.data.act);
    $("#actTrials").children[cell]?.focus({ preventScroll: true });
  };
  $("#startTraining").onclick = () => {
    const t = simulator.data.training;
    if (t.status === "running") return requestTraining(t, { stop: true });
    if (holdoutDue(t)) return requestTraining(t);
    simulator.openLaunch(!hasCheckpoint(t));
  };
  $("#newTraining").onclick = () => simulator.openLaunch(true);
  $("#trainingLaunch form").onsubmit = (event) => {
    event.preventDefault();
    simulator.updateLaunch();
    if (!$("#trainingLaunch").open || $("#confirmTraining").disabled) return;
    const options = simulator.trainingOptions();
    $("#trainingLaunch").close();
    return requestTraining(simulator.launch.training, options);
  };
  $("#generationPick").onchange = (e) => {
    simulator.generation = e.target.value;
    simulator.trial = null;
    refresh();
  };
  $("#trainingLayout .matrix-sort").onchange = () => simulator.render();
  $("#trainingLayout .networks").onclick = (event) => {
    const row = event.target.closest("[data-network]");
    if (!row) return;
    simulator.trainingNetwork = Number(row.dataset.network);
    simulator.trial = event.target.dataset.cell == null ? null : Number(event.target.dataset.cell);
    simulator.render();
    if (matchMedia("(max-width: 900px)").matches)
      $("#trainingLayout .inspector").scrollIntoView({ block: "start" });
  };
  $("#trainingLayout .trials").onclick = (event) => {
    const row = event.target.closest("button[data-cell]");
    if (!row) return;
    simulator.trial = Number(row.dataset.cell);
    simulator.render();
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
    simulator.beginRequest();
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
      simulator.finishRequest();
    }
  };
});
