"""Read a saved Act 1 parent for evaluation without resuming training."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from . import act_training as training, act_worker
from .training.policy import NeuralPolicy
from . import qualification
from .training import champion_archive


class WeightsEvicted(ValueError):
    """The signed trial summary remains available for assessment verification."""

    def __init__(self, run_id, generation, network, policy_hash):
        super().__init__("Champion weights were not retained in the top ten")
        self.run_id, self.generation = run_id, generation
        self.network, self.policy_hash = network, policy_hash


def _winner(run_id, gen, raw, options=training.CampaignConfig()):
    cases, diversity, seeds, _, trials = training.decode_record(run_id, gen, raw, options)
    _, winner = training.evaluate(run_id, gen, cases, legacy=diversity is None,
                                  seeds=seeds or training.SEEDS, size=options.size, selective=options.selective)
    if options.selective:
        winner["qualification"] = qualification.summary(trials, winner["network"])
    return winner


def _select(db, run_id, last, generation, modern, options):
    if generation is not None:
        if type(generation) is not int or not 1 <= generation <= last:
            raise ValueError("Invalid Act 1 generation")
        row = db.execute("SELECT cases FROM champions WHERE run=? AND gen=?", (run_id, generation)).fetchone()
        if row is None:
            raise ValueError("Missing Act 1 generation")
        winner = _winner(run_id, generation, row[0], options)
        if ("fitness" in winner and not modern) or (generation == last and ("fitness" in winner) != modern):
            raise ValueError("Act 1 champion does not match the active specification")
        return winner, row[0]

    best = None
    previous = 0
    for gen, raw in db.execute("SELECT gen,cases FROM champions WHERE run=? ORDER BY gen", (run_id,)):
        if type(gen) is not int or gen != previous + 1 or gen > last:
            raise ValueError("Invalid Act 1 generation sequence")
        previous = gen
        winner = _winner(run_id, gen, raw, options)
        if "fitness" not in winner:
            if best is not None:
                raise ValueError("Legacy generation after scored Act 1 generation")
            continue
        rank = "acts" in winner["cases"][0], champion_archive.rank_key(winner)
        if best is None or rank > best[0]:
            best = rank, winner, raw
    if previous != last or not modern or best is None:
        raise ValueError("No complete scored Act 1 history")
    return best[1], best[2]


def load_champion(directory: Path, generation: int | None = None) -> tuple[NeuralPolicy, dict]:
    """Select by the saved campaign rules, or pin an active-run generation.

    Only the selected parent and its trial payload are digest-verified. Legacy
    parents can be requested explicitly; their fitness is unknown (None).
    """
    path = training.Checkpoints(directory).path
    if path.is_symlink():
        raise ValueError("Unexpected Act 1 database link")
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        # Keep the active pointer, ranking and single weight lookup in one snapshot.
        db.execute("BEGIN")
        active = db.execute("SELECT run,gen,spec FROM active WHERE id=1").fetchone()
        if active is None:
            raise ValueError("No active Act 1 run")
        run_id, last, spec = active
        modern = training.is_modern_spec(spec)
        if not ((modern or spec == training._json(training.LEGACY_SPEC))
                and type(run_id) is int and 0 < run_id < 2**52
                and type(last) is int and 1 <= last <= training.LIMIT):
            raise ValueError("Invalid active Act 1 checkpoint")
        options = training.campaign_config(spec) if training.is_campaign_spec(spec) else training.CampaignConfig()
        winner, raw = _select(db, run_id, last, generation, modern, options)
        model, digest = db.execute("SELECT model,digest FROM champions WHERE run=? AND gen=?",
                                   (run_id, winner["generation"])).fetchone()
        if model is None and options.species_size and spec == training._json(training.campaign_spec(
                options.adaptive, options.embeddings, options.species_size)):
            fingerprint = champion_archive.verify(raw, model, digest)
            if winner["generation"] != last:
                raise WeightsEvicted(run_id, winner["generation"], winner["network"], fingerprint)
            # The latest champion is cloned without mutation for the next batch.
            # Assess that clone without keeping an eleventh historical model.
            row = db.execute("SELECT model,digest FROM population WHERE slot=0").fetchone()
            if (not row or not isinstance(row[0], bytes) or sha256(row[0]).digest() != row[1]
                    or row[1].hex() != fingerprint):
                raise ValueError("Latest champion clone mismatch")
            model = row[0]
        elif not isinstance(model, bytes) or sha256(raw.encode() + model).digest() != digest:
            raise ValueError("Act 1 champion digest mismatch")
    info = dict(run_id=run_id, generation=winner["generation"], network=winner["network"],
                fitness=winner.get("fitness"), clears=winner["clears"], cases=winner["cases"])
    parent = act_worker.unpack_policy(model)
    if not training.model_matches(parent, options.embeddings):
        raise ValueError("Champion policy does not match the active specification")
    return parent, info
