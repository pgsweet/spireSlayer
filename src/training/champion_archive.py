"""Rank distinct champion policies, retaining trial evidence after eviction."""

from hashlib import sha256

from .act_genetics import comparable_score


CAPACITY = 10


def rank_key(row):
    # Keep incumbents on exact qualification ties, including repeated policies.
    generation = row["generation"]
    return comparable_score(row), -generation if "qualification" in row else generation


def top(history):
    """One best appearance per policy. Use the frozen loader's per-map ranking."""
    ranked = sorted((h for h in history if "_model_hash" in h),
                    key=rank_key, reverse=True)
    winners = {}
    for row in ranked:
        winners.setdefault(row["_model_hash"], row)
        if len(winners) == CAPACITY:
            break
    return list(winners.values())


def breakthrough(history, winner):
    """One generation of extra small mutations for a new, distinct entrant."""
    prior = top(history)
    if len(prior) < CAPACITY or any(h.get("_model_hash") == winner["_model_hash"] for h in history):
        return 1.0
    score = comparable_score(winner)
    # Ties don't break records. Give incumbent scores precedence for bonuses.
    rank = 1 + sum(comparable_score(h) >= score for h in prior)
    if rank > CAPACITY:
        return 1.0
    return 4.0 if rank == 1 else 2.0 if rank <= 3 else 1.5


def receipt(raw, policy_hash):
    # Recheck historic assessments against the exact parent even after eviction.
    return policy_hash + sha256(raw.encode() + policy_hash).digest()


def verify(raw, model, digest):
    """Verify either a complete champion or a metadata-only archive receipt."""
    if isinstance(raw, str) and isinstance(digest, bytes):
        if model is None and len(digest) == 64 and digest == receipt(raw, digest[:32]):
            return digest[:32].hex()
        if isinstance(model, bytes) and sha256(raw.encode() + model).digest() == digest:
            return sha256(model).hexdigest()
    raise ValueError("Invalid champion digest")


def prune(db, run, history, keep):
    """Prune only inside the generation transaction, before swapping populations."""
    stored = {gen for gen, in db.execute(
        "SELECT gen FROM champions WHERE run=? AND model IS NOT NULL", (run,))}
    if not keep <= stored:
        raise ValueError("Missing retained champion")
    for gen in stored - keep:
        raw, model, digest = db.execute(
            "SELECT cases,model,digest FROM champions WHERE run=? AND gen=?", (run, gen)).fetchone()
        digest_hex = verify(raw, model, digest)
        if not 1 <= gen <= len(history) or history[gen - 1]["_model_hash"] != digest_hex:
            raise ValueError("Changed champion before eviction")
        db.execute("UPDATE champions SET model=NULL,digest=? WHERE run=? AND gen=?",
                   (receipt(raw, bytes.fromhex(digest_hex)), run, gen))
