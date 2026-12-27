"""Neow-to-boss evolution. No partial trials, strategic features or live inputs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import secrets
import sqlite3
from threading import Event, Thread

import numpy as np

from . import act_worker
from . import qualification
from .training import archive_breeding, act_genetics, act_policy, campaign_metrics, champion_archive, curriculum, species
from .training import hybrid as learning
from .training.evolution import _rank
from .training.storage import unique_fields
from tests.check_divine_catalog import BUILD
from tests.check_linked_build import (ACT_PIN, CAMPAIGN_PIN, PRE_ACTION_CAMPAIGN, PRE_COMBAT_CAMPAIGN, PRE_COMPACT_ACT, PRE_COMPACT_CAMPAIGN,
                                      PRE_CONTEXT_ACT, PRE_CONTEXT_CAMPAIGN,
                                      PRE_CRUSHER_CAMPAIGN, PRE_ENCOUNTERS_CAMPAIGN, PRE_EVENTS_ACT, PRE_EVENTS_CAMPAIGN,
                                      PRE_FAST_ACT, PRE_FAST_CAMPAIGN, PRE_GROUP_CAMPAIGN, PRE_LANTERN_CAMPAIGN, PRE_PPO_MAPS_CAMPAIGN,
                                      PRE_PROFILE_CAMPAIGN, PRE_TEST_SUBJECT_CAMPAIGN)
from tests.linked_diagnostic import SEEDS

LOG = logging.getLogger(__name__)
SIZE = act_worker.NETWORKS
TOTAL = SIZE * len(SEEDS)
SCHEDULE = act_genetics.SCHEDULE
LIMIT = SCHEDULE[-1][0]
MAX_RETRIES = 3
SPEC = dict(schema=3, host=ACT_PIN, policy=act_policy.VERSION, inputs=act_policy.INPUTS, actions=act_policy.ACTIONS,
            build=BUILD, seeds=list(SEEDS), networks=SIZE, genetics="adaptive-v1", reward="progress-v1", draw_start=20000)
# Sequential card choices changed the host and policy, not the weights or scoring.
SCHEMA_2_SPEC = dict(SPEC, schema=2, host="95C949B9ED2BC2DA630F1A3C9AD08A6587CCD614992A528669014AA485FE7848",
                     policy=1)
# Identical schema, policy and scoring before suppressing the Demon Form scene node.
PRE_FORM_SPEC = dict(SPEC, host="0F8B88CF664BACE0129A3DB215C75AE842197B9EBF21B803BCD0FAD19211F9CD")
PRE_GREED_SPEC = dict(SPEC, host="E4DBA218CAABC628E02FDC113B5FF5279015D26F83469A4841D61F0CAE7C9CDC")
PRE_BOULDER_SPEC = dict(SPEC, host="FED5208F49A77161321379574B591E436AE2D96B4FE2C3D0248B4A1DAFC2C5CA")
PRE_TOOLBOX_SPEC = dict(SPEC, host="82DAECC3F0EA862562866667E53E64B3C806E659ED547C984535DF4B6658A684")
PRE_HOLDOUT_SPEC = dict(SPEC, host="C5DE6850737048F35DFBCC8B29F675D697B9C87715137BFFA8F13085F0CD5A23")
PRE_POOL_SPEC = dict(SPEC, host="65196238E706158561794A74407FE2E2B832C073EC82EF07B6DDAFF0396695BB")
POOL_SPEC = dict(SPEC, schema=4, seeds=list(act_worker.TRAINING_POOL), schedule="shuffle-pairs-v1")
ACT_HOSTS = (ACT_PIN, PRE_CONTEXT_ACT, PRE_FAST_ACT, PRE_EVENTS_ACT, PRE_COMPACT_ACT)
# Compatible campaign checkpoint layouts, oldest to newest. PPO batches can only advance.
CAMPAIGN_HOSTS = (PRE_LANTERN_CAMPAIGN, PRE_CRUSHER_CAMPAIGN, PRE_TEST_SUBJECT_CAMPAIGN,
                  PRE_PPO_MAPS_CAMPAIGN, PRE_FAST_CAMPAIGN, PRE_ENCOUNTERS_CAMPAIGN,
                  PRE_CONTEXT_CAMPAIGN, PRE_COMBAT_CAMPAIGN, PRE_ACTION_CAMPAIGN, PRE_GROUP_CAMPAIGN,
                  PRE_PROFILE_CAMPAIGN, CAMPAIGN_PIN)
POOL_SPECS = tuple(dict(POOL_SPEC, host=pin) for pin in ACT_HOSTS)
CAMPAIGN_SPEC = dict(POOL_SPEC, schema=6, host=CAMPAIGN_PIN, reward="campaign-progress-v1")
PRE_AMALGAMATOR_SPEC = dict(CAMPAIGN_SPEC, host="1A926EE592FE04D37BD04B982FBFA74DFCA13E01DAB93C5DEFAFEB58F8A85540")
PRE_SIX_SPEC = dict(CAMPAIGN_SPEC, schema=5, host="5418F3EA5503D1B464D2F07C97061F3E358A1DEC5DE1C749551852180D2BEBD0")
PRE_EVENT_SPEC = dict(PRE_SIX_SPEC, host="F8E4B83490DE0EC7F290DAE83416EE7D03C7CD2D244233E16676BBFAA20D260B")
LEGACY_SPEC = dict(schema=1, host="04191F0176B49402710DA87184012108D2DAC8AE8DFA0A75515E38B2E39890B8",
                   policy=1, inputs=act_policy.INPUTS, actions=act_policy.ACTIONS, build=BUILD, seeds=list(SEEDS),
                   networks=SIZE, genetics=dict(elites=3, parents=6, mutation_rate=0.05, mutation_strength=0.02),
                   draw_start=20000)


def _require(valid):
    if not valid:
        raise ValueError("Invalid Act 1 training result")


def _validate(case, draw, *, legacy=False):
    act_worker.validate_case(case, legacy=legacy)
    _require(case["draw"] == draw)


def _rng(run_id, generation):
    return np.random.default_rng([run_id, generation])


def seed_pair(run_id, generation):
    # Independent of policy sampling and breeding. Restarting cannot reroll a pair.
    block, offset = divmod(generation - 1, len(act_worker.TRAINING_POOL) // 2)
    prefix = f"shuffle-pairs-v1:{run_id}:{block}:".encode()
    order = sorted(act_worker.TRAINING_POOL, key=lambda s: sha256(prefix + s.encode()).digest())
    return tuple(order[2 * offset:2 * offset + 2])


def generation_seeds(run_id, generation, adaptive=False, *, archive=False, exposure=None):
    """Every member plays each map once. Shuffle independently from breeding and action draws."""
    if exposure is not None and curriculum.CALIBRATION < generation <= curriculum.LAST_GENERATION:
        return curriculum.reward_pair(run_id, generation, exposure)
    stages = act_genetics.ARCHIVE_SCHEDULE if archive else SCHEDULE
    if not adaptive or generation <= stages[0][0]:
        return seed_pair(run_id, generation)
    previous = stages[0][0]
    for end, width in stages[1:]:
        if generation <= end:
            if width == 3:
                # Walk a shuffled ring three times before reshuffling. Each map
                # appears exactly three times per 20 generations, never twice in a batch.
                count = len(act_worker.TRAINING_POOL)
                block, offset = divmod(generation - previous - 1, count)
                prefix = f"adaptive-v2:{run_id}:{width}:{block}:".encode()
                order = sorted(act_worker.TRAINING_POOL, key=lambda s: sha256(prefix + s.encode()).digest())
                return tuple(order[(offset * width + i) % count] for i in range(width))
            block, offset = divmod(generation - previous - 1, len(act_worker.TRAINING_POOL) // width)
            prefix = f"adaptive-v1:{run_id}:{width}:{block}:".encode()
            order = sorted(act_worker.TRAINING_POOL, key=lambda s: sha256(prefix + s.encode()).digest())
            return tuple(order[width * offset:width * (offset + 1)])
        previous = end
    raise ValueError("Generation beyond the campaign limit")


def selection_scores(scores, selective):
    # Everyone plays the same maps. Integer totals order means exactly.
    return [(fitness, clears) for clears, fitness in scores] if selective else scores


def evaluate(run_id, generation, cases, *, legacy=False, seeds=SEEDS, size=SIZE, selective=False):
    """The isolated pilot verifies deaths and boss evidence; require a complete common matrix."""
    _require(len(seeds) == len(set(seeds)) in act_genetics.CAMPAIGN_WIDTHS)
    _require(type(size) is int and size in species.SIZES and isinstance(cases, list)
             and len(cases) == size * len(seeds))
    _require(size == SIZE or (not legacy and isinstance(cases[0], dict) and "acts" in cases[0]))
    _require(len(seeds) == 2 or (not legacy and isinstance(cases[0], dict) and "acts" in cases[0]))
    base = SPEC["draw_start"] + generation
    draw = cases[0]["draw"] if isinstance(cases[0], dict) and "acts" in cases[0] else base
    _require(draw in range(base, base + (MAX_RETRIES + 1) * LIMIT, LIMIT))
    groups = [{} for _ in range(size)]
    for case in cases:
        _validate(case, draw, legacy=legacy)
        _require(case["network"] < size)
        row = groups[case["network"]]
        _require(case["seed"] in seeds and case["seed"] not in row)
        row[case["seed"]] = case
    _require(len({"acts" in c for c in cases}) == 1)
    scores = [(sum(c.get("clears", int(c["outcome"] == "boss_clear")) for c in row.values()),
               sum(c["points" if legacy else "fitness"] for c in row.values())) for row in groups]
    # Use exactly the same permutation as breeding, without consuming its RNG.
    best = int(_rank(selection_scores(scores, selective), _rng(run_id, generation))[0])
    trials = [groups[best][seed] for seed in seeds]
    winner = dict(generation=generation, network=best, clears=scores[best][0],
                  points=sum(c["points"] for c in trials), furthest=max(len(c["route"]) for c in trials), cases=trials)
    if not legacy:
        if "acts" in trials[0]:
            winner["retries"] = (draw - base) // LIMIT
            winner["reached"] = [sum(len(c["acts"]) >= a for c in cases) for a in (2, 3)]
            winner["victories"] = sum(c["outcome"] == "victory" for c in cases)
        def depth(case):
            return sum(len(a["route"]) for a in case.get("acts", [case]))
        rows = [depth(c) for c in cases]
        winner["furthest"] = max(map(depth, trials))
        fitness = sorted(score for _, score in scores)
        bottom, top = fitness[:size // 2], fitness[-((size + 9) // 10):]
        winner.update(fitness=scores[best][1], max_fitness=fitness[-1],
                      bottom_fitness=sum(bottom) / len(bottom), top_fitness=sum(top) / len(top),
                      avg_fitness=sum(s[1] for s in scores) / size,
                      avg_row=sum(rows) / len(cases), max_row=max(rows), survival=sum(r > 1 for r in rows) / len(cases))
    return scores, winner


def _history_row(winner):
    # The inspector fetches full cases by generation. Don't resend every deck on each poll.
    if "cases" not in winner:
        return winner
    columns = ("network", "seed", "draw", "outcome", "hp", "max_hp", "fights",
               "points", "elites", "damage_bonus", "fitness", "clears")
    cases = []
    for trial in winner["cases"]:
        summary = {k: trial[k] for k in columns if k in trial}
        summary["route"] = trial["route"][-1:]
        if "acts" in trial:
            summary["act_count"] = len(trial["acts"])
            summary["depth"] = sum(len(a["route"]) for a in trial["acts"])
        cases.append(summary)
    row = dict(winner, cases=cases)
    row.pop("_lineage", None)
    row.pop("_model_hash", None)
    return row


def _metrics(history, winner, diversity, lineage=None, scores=None, cases=None):
    # Only compare generations ranked under the same objective.
    scored = [h for h in history if "fitness" in h and
              ("acts" in h["cases"][0]) == ("acts" in winner["cases"][0])]
    temperature, stagnant = act_genetics.schedule([*scored, winner], start=len(history) - len(scored) + 1)
    if lineage is not None:
        slot = winner["network"]
        origin = lineage["origins"][slot]
        members = lineage["members"]
        _require(lineage["groups"][0]["id"] == members[slot])
        temperature = lineage["groups"][0]["temperature"]
        profiles = campaign_metrics.species_profiles(cases, members)
        groups = []
        for group in sorted(lineage["groups"], key=lambda g: g["id"]):
            identity = group["id"]
            results = [scores[i] for i, member in enumerate(members) if member == identity]
            groups.append(dict(id=identity, parent=group["parent"], born=group["born"],
                               size=len(results), temperature=group["temperature"], profile=profiles[identity],
                               clears=sum(c for c, _ in results),
                               fitness=round(sum(f for _, f in results) / (10 * len(results) * len(winner["cases"])), 2)))
        winner.update(species=groups, species_id=members[slot], _lineage=lineage)
    elif history and not scored:
        origin = "legacy elite" if winner["network"] < 3 else "legacy mutation"
    else:
        origin = act_genetics.origin(winner["generation"], winner["network"])
    winner.update(temperature=round(temperature, 6), stagnation=stagnant, origin=origin, diversity=diversity)


@dataclass(frozen=True)
class CampaignConfig:
    adaptive: bool = False
    embeddings: bool = False
    # Absent for the original fixed 25-slot breeding schedule.
    species_size: int | None = None
    selective: bool = False
    archive: bool = False
    # None preserves older runs. Empty until the tenth complete generation.
    exposure: tuple | None = None
    hybrid: bool = False

    @property
    def size(self):
        return self.species_size or SIZE


def campaign_spec(adaptive, embeddings, species_size=None, *, selective=False, archive=False, exposure=None,
                  hybrid=False):
    _require(type(hybrid) is bool and (not hybrid or exposure is not None))
    if exposure is not None:
        _require(archive and embeddings and isinstance(exposure, tuple)
                 and len(exposure) in (0, len(act_worker.TRAINING_POOL))
                 and all(type(n) is int and n >= 0 for n in exposure))
        base = campaign_spec(adaptive, embeddings, species_size, selective=selective, archive=archive)
        current = dict(base, schema=12, policy=act_policy.MENU_VERSION, inputs=act_policy.MENU_INPUTS,
                       curriculum="reward-fights-v1", exposure=exposure)
        return dict(current, schema=13, learning=learning.VERSION) if hybrid else current
    if archive:
        _require(selective)
        base = campaign_spec(adaptive, embeddings, species_size, selective=True)
        return dict(base, schema=11, genetics="archive-breeding-v1",
                    schedule=dict(name="adaptive-v2", stages=act_genetics.ARCHIVE_SCHEDULE)
                    if adaptive else base["schedule"])
    if selective:
        _require(species_size is not None)
        return dict(campaign_spec(adaptive, embeddings, species_size), schema=10,
                    selection="mean-first-qualification-v1")
    _require(type(adaptive) is bool and type(embeddings) is bool)
    if species_size is not None:
        _require(type(species_size) is int and species_size in species.SIZES)
        return dict(campaign_spec(adaptive, embeddings), schema=9, networks=species_size,
                    genetics="species-v1", retention="top-ten-v1")
    if not (adaptive or embeddings):
        return CAMPAIGN_SPEC
    return dict(CAMPAIGN_SPEC, schema=7, policy=act_policy.EMBEDDING_VERSION if embeddings else act_policy.VERSION,
                schedule=dict(name="adaptive-v1", stages=SCHEDULE) if adaptive else CAMPAIGN_SPEC["schedule"])


def _matches_campaign(spec, expected):
    """These hosts share the same layouts, including hybrid and compact archives."""
    return any(spec == _json(dict(expected, host=host)) for host in reversed(CAMPAIGN_HOSTS))


def campaign_config(spec):
    _require(isinstance(spec, str))
    parsed = json.loads(spec, object_pairs_hook=unique_fields)
    if isinstance(parsed, dict) and parsed.get("schema") in (12, 13):
        hybrid = parsed["schema"] == 13
        _require(isinstance(parsed.get("exposure"), list))
        exposure = tuple(parsed["exposure"])
        size = parsed.get("networks")
        for adaptive in (False, True):
            expected = campaign_spec(adaptive, True, size, selective=True, archive=True,
                                     exposure=exposure, hybrid=hybrid)
            if _matches_campaign(spec, expected):
                return CampaignConfig(adaptive, True, size, selective=True, archive=True,
                                      exposure=exposure, hybrid=hybrid)
        raise ValueError("Invalid reward curriculum checkpoint")
    if spec in (_json(PRE_AMALGAMATOR_SPEC), _json(PRE_SIX_SPEC), _json(PRE_EVENT_SPEC)):
        return CampaignConfig()
    for adaptive in (False, True):
        for embeddings in (False, True):
            current = campaign_spec(adaptive, embeddings)
            if _matches_campaign(spec, current) or any(spec == _json(dict(current, host=pin))
                                                       for pin in (PRE_EVENTS_CAMPAIGN, PRE_COMPACT_CAMPAIGN)):
                return CampaignConfig(adaptive, embeddings)
            for size in species.SIZES:
                if _matches_campaign(spec, campaign_spec(adaptive, embeddings, size, selective=True, archive=True)):
                    return CampaignConfig(adaptive, embeddings, size, selective=True, archive=True)
                if _matches_campaign(spec, campaign_spec(adaptive, embeddings, size, selective=True)):
                    return CampaignConfig(adaptive, embeddings, size, selective=True)
                previous = dict(current, schema=8, networks=size, genetics="species-v1")
                if _matches_campaign(spec, previous) or _matches_campaign(spec, campaign_spec(adaptive, embeddings, size)):
                    return CampaignConfig(adaptive, embeddings, size)
    raise ValueError("Unknown campaign checkpoint")


def compact_archive(spec, config):
    """Only retention-enabled species checkpoints permit receipt-only rows."""
    return config.species_size is not None and _matches_campaign(spec, campaign_spec(
        config.adaptive, config.embeddings, config.species_size, selective=config.selective,
        archive=config.archive, exposure=config.exposure, hybrid=config.hybrid))


def campaign_options(spec):
    config = campaign_config(spec)
    return config.adaptive, config.embeddings


def is_campaign_spec(spec):
    try:
        campaign_options(spec)
    except ValueError:
        return False
    return True


def is_modern_spec(spec):
    versions = (*POOL_SPECS, *(dict(SPEC, host=pin) for pin in ACT_HOSTS),
                PRE_POOL_SPEC, PRE_HOLDOUT_SPEC, PRE_TOOLBOX_SPEC, PRE_BOULDER_SPEC,
                PRE_GREED_SPEC, PRE_FORM_SPEC, SCHEMA_2_SPEC)
    return is_campaign_spec(spec) or any(spec == _json(version) for version in versions)


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


class CheckpointFailure(RuntimeError):
    """A completed matrix could not be committed."""


def _packed_child(child):
    model = act_worker.pack_policy(child)
    return model, sha256(model).digest()


def decode_record(run_id, generation, raw, config, previous=None):
    """Reconstruct the original map order and bind experimental settings to each digest."""
    _require(isinstance(raw, str))
    record = json.loads(raw, object_pairs_hook=unique_fields)
    adaptive, embeddings = config.adaptive, config.embeddings
    if isinstance(record, list):
        _require(config == CampaignConfig())
        return record, None, None, None, None, None
    _require(isinstance(record, dict))
    seeds = None
    lineage = None
    if config != CampaignConfig():
        experiment = dict(adaptive=adaptive, embeddings=embeddings)
        if config.species_size is not None:
            experiment["species_size"] = config.size
            lineage = record.pop("lineage", None)
            if config.archive:
                experiment["archive"] = True
            if config.exposure is not None:
                experiment["exposure"] = config.exposure if generation >= curriculum.CALIBRATION else ()
            species.validate(lineage, config.size, generation, previous=previous, archive=config.archive)
        _require(_json(record.pop("experiment", None)) == _json(experiment))
        _require("seeds" in record)
    if "seeds" in record:
        seeds = generation_seeds(run_id, generation, adaptive, archive=config.archive, exposure=config.exposure)
        _require(record.pop("seeds") == list(seeds))
    practice = None
    if config.hybrid:
        practice = record.pop("practice", None)
        learning.validate(practice, run_id, generation, seeds, config.size)
    trials = record.pop("qualification", None) if config.selective else None
    _require(not config.selective or isinstance(trials, list))
    _require(set(record) == {"cases", "diversity"} and type(record["diversity"]) in (int, float)
             and 0 <= record["diversity"] <= 1)
    cases = record["cases"]
    if config != CampaignConfig():
        _require(isinstance(cases, list) and cases and isinstance(cases[0], dict) and "acts" in cases[0])
    if config.exposure is not None:
        _require(all(isinstance(c, dict) and isinstance(c.get("metrics"), dict)
                     and "reward_fights" in c["metrics"] for c in cases))
    return cases, record["diversity"], seeds, lineage, trials, practice


def model_matches(model, embeddings, exposure=None):
    expected = (act_policy.MENU_VERSION if exposure is not None else
                act_policy.EMBEDDING_VERSION if embeddings else act_policy.VERSION)
    return act_policy.version(model) == expected


def verify_exposure(db, run_id, last, config):
    """Verify learning mode even before the curriculum has frozen its exposure totals."""
    if config.exposure is None:
        return
    _require(bool(config.exposure) == (last >= curriculum.CALIBRATION))
    n = min(last, curriculum.CALIBRATION)
    row = db.execute("SELECT cases, model, digest FROM champions WHERE run=? AND gen=?",
                     (run_id, n)).fetchone()
    _require(row is not None)
    champion_archive.verify(*row)
    decode_record(run_id, n, row[0], config)


class Checkpoints:
    """Commit the winning parent, all trial summaries and resumable children together."""

    def __init__(self, directory):
        self.path = directory / "act-training.sqlite3"
        self.adaptive = self.embeddings = False
        self.species_size = None
        self.selective = False
        self.archive = False
        self.exposure = None
        self.hybrid = False

    def _connect(self):
        if self.path.is_symlink():
            raise ValueError("Unexpected Act 1 database link")
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA trusted_schema=OFF")
        return db

    def save(self, run_id, generation, cases, parent, children, *, diversity, seeds=None, adaptive=False,
             lineage=None, history=None, trials=None, archive=False, exposure=None, hybrid=False):
        _require(not archive or trials is not None)
        size = len(children)
        if lineage is None:
            _require(size == SIZE)
        else:
            species.validate(lineage, size, generation, archive=archive)
            _require(seeds is not None and len(cases) == size * len(seeds))
        embeddings = isinstance(parent, act_policy.EmbeddingPolicy)
        _require(type(adaptive) is bool and model_matches(parent, embeddings, exposure)
                 and all(model_matches(child, embeddings, exposure) for child in children))
        if exposure is not None:
            _require(archive and bool(exposure) == (generation >= curriculum.CALIBRATION)
                     and all("reward_fights" in c.get("metrics", {}) for c in cases))
        record = dict(cases=cases, diversity=diversity)
        if seeds is not None:
            _require(seeds == generation_seeds(run_id, generation, adaptive, archive=archive, exposure=exposure))
            record["seeds"] = list(seeds)
        if adaptive or embeddings or lineage is not None:
            _require("acts" in cases[0] and seeds is not None)
            record["experiment"] = dict(adaptive=adaptive, embeddings=embeddings)
            if lineage is not None:
                record["experiment"]["species_size"] = size
                if archive:
                    record["experiment"]["archive"] = True
                if exposure is not None:
                    record["experiment"]["exposure"] = exposure
                record["lineage"] = lineage
        if trials is not None:
            _require(lineage is not None and history and
                     qualification.summary(trials, history[-1]["network"]) == history[-1]["qualification"])
            record["qualification"] = trials
        if hybrid:
            _require(exposure is not None and trials is not None)
            practice = history[-1].get("practice")
            learning.validate(practice, run_id, generation, seeds, size)
            record["practice"] = practice
        elif history:
            _require("practice" not in history[-1])
        raw = _json(record)
        champion = act_worker.pack_policy(parent)
        stored = champion
        if lineage is not None:
            policy_hash = sha256(champion).digest()
            _require(history and len(history) == generation
                     and history[-1]["_model_hash"] == policy_hash.hex())
            keep = {row["generation"] for row in champion_archive.top(history)}
            if generation not in keep:
                stored = None
                checksum = champion_archive.receipt(raw, policy_hash)
        if stored is not None:
            checksum = sha256(raw.encode() + stored).digest()
        with closing(self._connect()) as db, db:
            # Large weight blobs need fewer page writes. SQLite applies this only
            # to newly created databases. Never VACUUM a user's existing history.
            db.execute("PRAGMA page_size=65536")
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS champions (run INTEGER, gen INTEGER, cases TEXT, "
                       "model BLOB, digest BLOB, PRIMARY KEY(run,gen))")
            db.execute("CREATE TABLE IF NOT EXISTS active (id INTEGER PRIMARY KEY, run INTEGER, "
                       "gen INTEGER, spec TEXT)")
            # Write into free pages before releasing the previous population.
            # Overwriting in place journals ~100 MB of old weights per save.
            db.execute("CREATE TABLE incoming (slot INTEGER PRIMARY KEY, "
                       "model BLOB, digest BLOB)")
            db.execute("INSERT INTO champions VALUES (?,?,?,?,?)",
                       (run_id, generation, raw, stored, checksum))
            if lineage is not None:
                champion_archive.prune(db, run_id, history, keep)
            spec = POOL_SPEC if seeds is not None else SPEC
            if "acts" in cases[0]:
                _require(seeds is not None)
                spec = campaign_spec(adaptive, embeddings, size if lineage is not None else None,
                                     selective=trials is not None, archive=archive, exposure=exposure, hybrid=hybrid)
            db.execute("INSERT OR REPLACE INTO active VALUES (1,?,?,?)", (run_id, generation, _json(spec)))
            # Compute digests while SQLite writes the previous slots. Only this
            # thread touches the database and map preserves the exact slot order.
            with ThreadPoolExecutor(max_workers=3) as pool:
                for i, (model, digest) in enumerate(pool.map(_packed_child, children)):
                    if lineage is not None and i == 0:
                        # The latest champion remains available for assessment via this clone.
                        _require(model == champion)
                    db.execute("INSERT INTO incoming VALUES (?,?,?)", (i, model, digest))
            db.execute("DROP TABLE IF EXISTS population")
            db.execute("ALTER TABLE incoming RENAME TO population")

    def load(self):
        if not self.path.exists():
            return 0, [], None, []
        with closing(self._connect()) as db:
            current = db.execute("SELECT run,gen,spec FROM active WHERE id=1").fetchone()
            if current is None:
                return 0, [], None, []
            run_id, gen, spec = current
            modern_spec = is_modern_spec(spec)
            _require((modern_spec or spec == _json(LEGACY_SPEC)) and 0 < run_id < 2**52 and 1 <= gen <= LIMIT)
            config = campaign_config(spec) if is_campaign_spec(spec) else CampaignConfig()
            self.adaptive, self.embeddings = config.adaptive, config.embeddings
            self.species_size = config.species_size
            self.selective = config.selective
            self.archive = config.archive
            self.exposure = config.exposure
            self.hybrid = config.hybrid
            if self.exposure is not None:
                _require(bool(self.exposure) == (gen >= curriculum.CALIBRATION))
            compact = compact_archive(spec, config)
            batches, history = [], []
            lineage = None
            modern = False
            rotating = False
            campaign = False
            for n, raw, champion, digest in db.execute(
                    "SELECT gen,cases,model,digest FROM champions WHERE run=? ORDER BY gen", (run_id,)):
                _require(n == len(batches) + 1 and (champion is not None or compact))
                policy_hash = champion_archive.verify(raw, champion, digest)
                if champion is not None:
                    _require(model_matches(act_worker.unpack_policy(champion), self.embeddings, self.exposure))
                cases, diversity, seeds, lineage, trials, practice = decode_record(run_id, n, raw, config, lineage)
                legacy = diversity is None
                _require(not (modern and legacy) and not (rotating and seeds is None))
                rotating, modern = seeds is not None, not legacy
                scores, winner = evaluate(run_id, n, cases, legacy=legacy, seeds=seeds or SEEDS,
                                          size=config.size, selective=config.selective)
                if config.selective:
                    winner["qualification"] = qualification.summary(trials, winner["network"])
                if practice is not None:
                    winner["practice"] = practice
                _require(not campaign or "acts" in cases[0])
                campaign = "acts" in cases[0]
                if campaign:
                    winner.update(_model_hash=policy_hash, weights_saved=champion is not None)
                if not legacy:
                    _metrics(history, winner, diversity, lineage, scores, cases)
                batches.append(cases)
                if self.exposure is not None and n == curriculum.CALIBRATION:
                    _require(self.exposure == curriculum.calibrate(run_id, batches, size=config.size))
                history.append(winner)
            _require(modern == modern_spec)
            _require(campaign == is_campaign_spec(spec))
            _require(rotating == (campaign or any(spec == _json(old) for old in POOL_SPECS)))
            _require(len(batches) == gen)
            if compact:
                retained = {h["generation"] for h in champion_archive.top(history)}
                _require({h["generation"] for h in history if h["weights_saved"]} == retained)
            population = []
            for i, data, digest in db.execute("SELECT slot,model,digest FROM population ORDER BY slot"):
                _require(i == len(population) and sha256(data).digest() == digest)
                if self.species_size is not None and i == 0:
                    _require(digest.hex() == history[-1]["_model_hash"])
                population.append(act_worker.unpack_policy(data))
                _require(model_matches(population[-1], self.embeddings, self.exposure))
            _require(len(population) == config.size)
            return run_id, batches, population, history


class ActTraining:
    """One job slot shared with frozen, synthetic and two-room work."""

    def __init__(self, runs, runtime):
        self.runs = runs
        self.runtime = runtime
        self.store = Checkpoints(runs.directory)
        self.run_id, self.batches, self.population, self.history = self.store.load()
        self.adaptive, self.embeddings = self.store.adaptive, self.store.embeddings
        self.species_size = self.store.species_size
        self.selective = self.store.selective
        self.archive = self.store.archive
        self.exposure = self.store.exposure
        self.hybrid = self.store.hybrid
        self.practice = None
        self.target = self.generation
        self.status = "completed" if self.batches else "ready"
        self.error = None
        self.live = None
        self.previous = None
        self.cancelled = Event()
        self.retry = 0
        self.assessing = None
        self.measurements = []
        self.measurement_error = None
        from . import measurements
        self.interval = measurements.INTERVAL
        for n in range(self.interval, self.generation + 1, self.interval):
            try:
                report = measurements.read(self.runs.directory, self.run_id, n)
                if report is not None:
                    self._publish_measurement(report)
            except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, OverflowError, RecursionError):
                self.measurement_error = f"Could not verify the generation {n} evaluation."
                LOG.warning("Ignoring an invalid measurement for generation %s", n, exc_info=True)

    def _publish_measurement(self, report):
        trials = sum(self.population_size * len(row["cases"]) + row.get("practice", {}).get("trials", 0)
                     for row in self.history[:report["generation"]])
        self.measurements = [*self.measurements, dict(report, trials=trials)]

    def _assess(self, prepare=None):
        """Use a separate Act 1 pool after commit. Scores never flow back into selection."""
        from . import measurements
        n = self.generation
        if (not n or n % self.interval or
                any(item["generation"] == n for item in self.measurements)):
            return
        self._check_stop()
        with self.runs.lock:
            self.assessing = n
        try:
            with (prepare or act_worker.prepared)(self.runtime[0]) as lanes:
                report = measurements.measure(lanes, self.runs.directory, self.run_id, n, self.cancelled)
            with self.runs.lock:
                self._publish_measurement(report)
                self.measurement_error = None
        except Exception:
            self._check_stop()
            LOG.exception("Independent evaluation failed for generation %s", n)
            with self.runs.lock:
                self.measurement_error = f"Generation {n} was saved but its evaluation failed."
        finally:
            with self.runs.lock:
                self.assessing = None

    @property
    def generation(self):
        return len(self.batches)

    @property
    def population_size(self):
        return self.species_size or SIZE

    def view(self, selection=None):
        detail = None
        if self.live is not None and selection is None and self.assessing is None:
            detail = dict(generation=self.generation + 1, complete=False, cases=self.live.copy())
        elif 0 < (n := selection or self.generation) <= self.generation:
            detail = dict(generation=n, complete=True, cases=self.batches[n - 1])
        upcoming = generation_seeds(self.run_id, self.generation + 1, self.adaptive,
                                    archive=self.archive, exposure=self.exposure) if self.generation < LIMIT else ()
        seeds = upcoming
        if detail and detail["complete"]:
            champion = self.history[detail["generation"] - 1]
            if "_lineage" in champion:
                detail["members"] = champion["_lineage"]["members"]
            seeds = tuple(c["seed"] for c in champion["cases"]) if "cases" in champion else SEEDS
        metrics = campaign_metrics.summarize(detail["cases"]) if detail and detail["complete"] else None
        # Inspecting an older generation must not change the progress denominator.
        live = self.live is not None and self.assessing is None
        total = self.population_size * len(upcoming if live else seeds)
        return dict(run_id=self.run_id, status=self.status, generation=self.generation,
                    adaptive=self.adaptive, embeddings=self.embeddings, metrics=metrics,
                    reward_curriculum=self.exposure is not None,
                    hybrid=self.hybrid, practice=self.practice,
                    archive_breeding=self.archive, fresh_schedule=act_genetics.ARCHIVE_SCHEDULE,
                    schedule=act_genetics.ARCHIVE_SCHEDULE if self.archive else SCHEDULE,
                    legacy=bool(self.history and "fitness" not in self.history[-1]),
                    target=self.target, limit=LIMIT, error=self.error, seeds=list(seeds), networks=self.population_size,
                    population_size=self.population_size, selective=self.selective, species_enabled=self.species_size is not None,
                    pool_size=len(act_worker.TRAINING_POOL), upcoming=list(upcoming),
                    interval=self.interval, assessing=self.assessing, measurements=self.measurements,
                    measurement_error=self.measurement_error,
                    retry=self.retry,
                    cancelling=self.status == "running" and self.cancelled.is_set(),
                    done=len(self.live) if live else total if self.generation else 0,
                    total=total, history=[_history_row(h) for h in self.history], detail=detail)

    def request(self, generation, run_id, *, generations=None, fresh=False, stop=False,
                adaptive=False, embeddings=False, population_size=None, reward_curriculum=False, hybrid=False):
        # Omission preserves the old fixed-size API for legacy clients. The
        # dashboard always supplies a size for a new species campaign.
        _require(population_size is None or (fresh is True and not stop and
                 type(population_size) is int and population_size in species.SIZES))
        _require(type(adaptive) is bool and type(embeddings) is bool
                 and (fresh and not stop or not (adaptive or embeddings)))
        _require(type(reward_curriculum) is bool and
                 (not reward_curriculum or (population_size is not None and embeddings)))
        _require(type(hybrid) is bool and (not hybrid or reward_curriculum))
        _require(type(generation) is int and 0 <= generation <= LIMIT and type(run_id) is int
                 and 0 <= run_id < 2**52 and type(fresh) is bool)
        if not stop:
            _require(type(generations) is int and 1 <= generations <= LIMIT - (0 if fresh else generation))
        with self.runs.lock:
            if self.runs.closed or (generation, run_id) != (self.generation, self.run_id):
                return None
            if stop:
                if self.status != "running":
                    return None
                self.cancelled.set()
                return run_id
            if self.runs.worker and self.runs.worker.is_alive():
                return None
            if fresh:
                new_id = secrets.randbelow(2**52 - 1) + 1
                _require(new_id != self.run_id)
                self.previous = (self.run_id, self.population, self.batches, self.history,
                                 self.measurements, self.measurement_error, self.adaptive, self.embeddings,
                                 self.species_size, self.selective, self.archive, self.exposure, self.hybrid)
                self.run_id, self.population, self.batches, self.history = new_id, None, [], []
                self.adaptive, self.embeddings = adaptive, embeddings
                self.species_size = population_size
                self.selective = self.archive = population_size is not None
                self.exposure = () if reward_curriculum else None
                self.hybrid = hybrid
                self.measurements, self.measurement_error = [], None
            elif not self.population:
                return None
            self.error = None
            self.cancelled.clear()
            self.status, self.target, self.live = "running", self.generation + generations, []
            self.runs.worker = Thread(target=self._run, daemon=True)
            try:
                self.runs.worker.start()
            except RuntimeError:
                self._finish("failed", "Could not start Act 1 training.")
                raise
            return self.run_id

    def _finish(self, status, error):
        if self.previous is not None:
            (self.run_id, self.population, self.batches, self.history,
             self.measurements, self.measurement_error, self.adaptive, self.embeddings,
             self.species_size, self.selective, self.archive, self.exposure, self.hybrid) = self.previous
            self.previous = None
            self.target = self.generation
        self.live, self.status, self.error = None, status, error
        self.practice = None

    def _check_stop(self):
        if self.cancelled.is_set() or self.runs.closed:
            raise InterruptedError

    def _archive_parent(self, generation):
        """Match the retained weights to this run's verified in-memory history."""
        _require(1 <= generation <= self.generation)
        expected = self.history[generation - 1]
        _require(expected["weights_saved"])
        with closing(self.store._connect()) as db:
            row = db.execute("SELECT cases, model, digest FROM champions WHERE run=? AND gen=?",
                             (self.run_id, generation)).fetchone()
        _require(row and row[1] is not None and champion_archive.verify(*row) == expected["_model_hash"])
        model = act_worker.unpack_policy(row[1])
        _require(model_matches(model, self.embeddings, self.exposure))
        return model

    def _generation(self, runtime):
        n = self.generation + 1
        size = self.population_size
        draw = SPEC["draw_start"] + n
        seeds = generation_seeds(self.run_id, n, self.adaptive, archive=self.archive, exposure=self.exposure)
        seen = set()

        def progress(index, total, case):
            self._check_stop()
            _validate(case, draw)
            _require(case["seed"] in seeds)
            key = case["network"], case["seed"]
            _require(key[0] < size and key not in seen and index == len(seen) + 1 and total == size * len(seeds))
            seen.add(key)
            with self.runs.lock:
                self.live.append(case)

        parents = self.population
        if parents is None:
            parents = [act_policy.policy(self.run_id * size + i, embeddings=self.embeddings,
                                         shared_menu=self.exposure is not None) for i in range(size)]
        practice = None
        if self.hybrid:
            def practicing(state):
                with self.runs.lock:
                    self._check_stop()
                    self.practice = state
                    self.retry = 0

            # Practice on copies before evaluation. A scoring retry must reuse
            # the same learned parents. A cancelled generation discards them.
            parents, practice = learning.learn(runtime, parents, self.run_id, n, seeds,
                                                self.cancelled, practicing)
        # All parents must face the same maps and action stream. A failed batch
        # contributes no points; never reroll just the failing individual.
        for attempt in range(MAX_RETRIES + 1):
            self._check_stop()
            with self.runs.lock:
                self.practice = None
                self.retry = attempt
                self.live = []
            seen.clear()
            draw = SPEC["draw_start"] + n + attempt * LIMIT
            try:
                act_worker.run_population(runtime, parents, draw, progress, self.cancelled, seeds=seeds)
                break
            except act_worker.TrialFailure as exc:
                if attempt == MAX_RETRIES or not isinstance(runtime, act_worker._Lanes) or not runtime.campaign:
                    raise
                LOG.warning("Discarding incomplete campaign generation %s: %s", n, exc)
        self._check_stop()
        cases = sorted(self.live, key=lambda c: (c["network"], c["seed"]))
        scores, best = evaluate(self.run_id, n, cases, seeds=seeds, size=size, selective=self.selective)
        if practice is not None:
            best["practice"] = practice
        exposure = self.exposure
        if exposure is not None and n == curriculum.CALIBRATION:
            exposure = curriculum.calibrate(self.run_id, [*self.batches, cases], size=size)
        trials = None
        lineage = None
        diversity = act_genetics.diversity(parents)
        if self.species_size is None:
            _metrics(self.history, best, diversity)
            children = act_genetics.breed(parents, scores, rng=_rng(self.run_id, n), temperature=best["temperature"])
        else:
            previous = self.history[-1]["_lineage"] if self.history else None
            best["_model_hash"] = sha256(act_worker.pack_policy(parents[best["network"]])).hexdigest()
            if self.selective:
                slot = best["network"]
                trials = qualification.evaluate(runtime, parents[slot], slot, self.cancelled)
                self._check_stop()
                best["qualification"] = qualification.summary(trials, slot)
            ranked_scores = selection_scores(scores, self.selective)
            children, lineage = species.evolve(parents, ranked_scores, rng=_rng(self.run_id, n),
                                               generation=n, width=len(seeds), previous=previous,
                                               archive=self.archive,
                                               bonus=1.0 if self.archive else
                                               champion_archive.breakthrough(self.history, best))
            if self.archive:
                children, lineage = archive_breeding.apply(
                    children, lineage, [*self.history, best],
                    rng=np.random.default_rng([self.run_id, n, 11]), load=self._archive_parent)
            _metrics(self.history, best, diversity, lineage, scores, cases)
        with self.runs.lock:
            self._check_stop()
            if "acts" in cases[0] and "_model_hash" not in best:
                best["_model_hash"] = sha256(act_worker.pack_policy(parents[best["network"]])).hexdigest()
            history = [*self.history, best]
            try:
                self.store.save(self.run_id, n, cases, parents[best["network"]], children,
                                diversity=best["diversity"], seeds=seeds, adaptive=self.adaptive, lineage=lineage,
                                history=history, trials=trials, archive=self.archive, exposure=exposure,
                                hybrid=self.hybrid)
            except (sqlite3.Error, OSError, ValueError) as exc:
                raise CheckpointFailure from exc
            self.population, self.previous = children, None
            self.exposure = exposure
            if lineage is not None:
                retained = {h["generation"] for h in champion_archive.top(history)}
                for row in history:
                    row["weights_saved"] = row["generation"] in retained
            elif "_model_hash" in best:
                best["weights_saved"] = True
            self.history = history
            self.batches.append(cases)
            self.live = [] if n < self.target else None

    def _run(self):
        status, error = "completed", None
        assessments = ExitStack()
        holdout = None

        @contextmanager
        def assessment_pool(root):
            # Lazily retain only this job's separate Act 1 host. Each report
            # still verifies the build, and _Lanes enforces its lifetime cap.
            nonlocal holdout
            if holdout is None:
                holdout = assessments.enter_context(act_worker.prepared(root))
            try:
                yield holdout
            except Exception as exc:
                holdout = None
                assessments.__exit__(type(exc), exc, exc.__traceback__)
                raise

        try:
            self._assess(assessment_pool)  # A previous stop may have interrupted the last evaluation.
            with act_worker.prepared(self.runtime[0], campaign=True) as runtime:
                while self.generation < self.target:
                    self._check_stop()
                    self._generation(runtime)
                    self._assess(assessment_pool)
        except Exception as exc:
            if self.cancelled.is_set() or self.runs.closed:
                status = "cancelled"
            else:
                LOG.exception("Act 1 job failed after generation %s", self.generation)
                status = "failed"
                n = self.generation + 1
                if isinstance(exc, act_worker.TrialFailure):
                    phase = "hybrid practice" if self.practice is not None else "simulation"
                    error = f"Generation {n} stopped during {phase} ({exc})."
                elif isinstance(exc, CheckpointFailure):
                    error = f"Generation {n} finished but its checkpoint could not be saved."
                elif self.generation == self.target:
                    error = f"Generation {self.generation} was saved, but simulator shutdown failed."
                else:
                    error = f"Generation {n} stopped before saving. Check the local training log."
                error += " No incomplete generation was scored."
        finally:
            try:
                assessments.close()
            except Exception:
                LOG.exception("Independent evaluation pool shutdown failed")
                with self.runs.lock:
                    self.measurement_error = "The independent evaluation pool failed to shut down cleanly."
            with self.runs.lock:
                self._finish(status, error)
