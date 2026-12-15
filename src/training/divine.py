"""Read-only checks for divine-sts2. Never load game code or start a worker."""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from src.knowledge.cards import lookup
from .observations import encode_observation
from .storage import unique_fields


# favet/divine-sts2, python/sts2_native_sim/cli.py:SUPPORTED_BUILD.
# Review the protocol and replay evidence before changing this pin.
REVISION = "7cb715916fc9abfb0281c0adf4939c74468e05a4"
SUPPORTED_BUILD = {
    "assembly_sha256": "A1F9E653F1E28E4076558FEE1E60D218619CB7E057B887C6417F62C62C6D7A52",
    "pck_sha256": "42520EB8B0911C6C0F0BD102D92B33F41ABD4D26B83489817D0A6DBD7DD48587",
}
_TITLES = {"STRIKE_IRONCLAD": "Strike", "DEFEND_IRONCLAD": "Defend", "BASH": "Bash"}


def check_build(root: Path) -> dict[str, bool]:
    """Compare installed files as data only, independently of the vendor runtime."""
    paths = {
        "assembly_sha256": root / "data_sts2_windows_x86_64" / "sts2.dll",
        "pck_sha256": root / "SlayTheSpire2.pck",
    }
    matches = {}
    for key, path in paths.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest().upper()
        matches[key] = digest == SUPPORTED_BUILD[key]
    return matches


@dataclass(frozen=True)
class CombatTurn:
    """Keep opaque worker action IDs outside the policy input."""

    record: dict
    action_ids: tuple[str | None, ...]

    @property
    def legal(self) -> list[bool]:
        return [action is not None for action in self.action_ids]


def _id(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative native ID")
    return value


def _enemy(creature, *, strong_debuff):
    markers = []
    damage = None
    intents = creature["next_move"]["intents"]
    if not isinstance(intents, list) or not intents:
        raise ValueError("Missing enemy intents")
    for intent in intents:
        kind = intent["intent_type"]
        if kind == "Attack":
            if type(intent["repeats"]) is not int or intent["repeats"] != 1:
                raise ValueError("Unsupported attack multiplicity")
            damage = intent["damage"]
            if type(damage) is not int:
                raise ValueError("Missing attack damage")
            markers.append("attack")
        elif kind == "Debuff" or (strong_debuff and kind == "DebuffStrong"
                                  and intent.get("implementation") == "DebuffIntent"):
            markers.append("debuff")
        else:
            raise ValueError("Unsupported intent")
    return dict(hp=[creature["hp"], creature["max_hp"]],
                visible_intents=markers, displayed_damage=damage)


def _hand(piles, enemy_id):
    hands = [pile["cards"] for pile in piles if pile["name"] == "Hand"]
    if len(hands) != 1 or not isinstance(hands[0], list):
        raise ValueError("Expected one hand")
    cards, by_id = [], {}
    for card in hands[0]:
        net_id = _id(card["net_id"])
        instance = card["instance_id"]
        if net_id in by_id or not isinstance(instance, str) or not instance:
            raise ValueError("Invalid hand identity")
        upgrades = card["upgrades"]
        if (type(upgrades) is not int or upgrades not in (0, 1) or card["costs_x"] is not False
                or type(card["energy_cost"]) is not int or card.get("enchantment") is not None):
            raise ValueError("Unsupported card variant")
        title = _TITLES[card["model_id"]] + "+" * upgrades
        definition = lookup(title)
        if definition is None:
            raise ValueError("Unrecognized title")
        targeted = definition.target == "one_enemy"
        if card["target_type"] != ("AnyEnemy" if targeted else "Self"):
            raise ValueError("Unsupported targeting mode")
        by_id[net_id] = (len(cards), instance, enemy_id if targeted else None)
        cards.append({"definition": {"title": title}, "displayed_cost": card["energy_cost"]})
    return cards, by_id


def _actions(actions, by_id):
    # IDs, not titles or list position, distinguish duplicate hand entries.
    slots = [None] * (len(by_id) + 1)
    for action in actions:
        token = action["action_id"]
        params = action["parameters"]
        if not isinstance(token, str) or not token.strip() or token in slots:
            raise ValueError("Invalid or duplicated action ID")
        if action["kind"] == "end_turn" and params == {}:
            index = len(by_id)
        elif action["kind"] == "play_card":
            index, instance, target = by_id[_id(params["card_id"])]
            actual = params["target_id"]
            if actual is not None:
                _id(actual)
            if instance != params["instance_id"] or target != actual:
                raise ValueError("Card or target mismatch")
        else:
            raise ValueError("Cannot represent every legal action")
        if slots[index] is not None:
            raise ValueError("Ambiguous action for one slot")
        slots[index] = token
    if slots[-1] is None:
        raise ValueError("Missing End Turn in native Play phase")
    return tuple(slots)


def read_turn(observation: dict) -> CombatTurn:
    """Project one pinned v2 observation, not an RPC envelope or a CLI trace."""
    return _project_turn(observation, SUPPORTED_BUILD, strong_debuff=False)


def _project_turn(observation, fingerprints, *, strong_debuff):
    """Shared with the opt-in diagnostic, whose fingerprints are not training pins."""
    try:
        obs = observation
        if type(obs["schema_version"]) is not int or obs["schema_version"] != 2:
            raise ValueError("Expected observation schema v2")
        if any(obs["game_build"][k] != v for k, v in fingerprints.items()):
            raise ValueError("Unsupported divine-sts2 game build")
        decision = obs["decision"]
        if (obs["terminal"] is not False or obs["victory"] is not False
                or decision["kind"] != "combat_action" or obs.get("outstanding_choice") is not None
                or obs.get("outstanding_rewards") is not None
                or not isinstance(decision["legal_actions"], list)):
            raise ValueError("Expected an active combat decision")
        combat = obs["combat"]
        ascension = obs["run"]["ascension"]
        if type(ascension) is not int or ascension != 0 or combat["phase"] != "Play":
            raise ValueError("Expected ascension zero and player Play phase")
        creatures = combat["creatures"]
        sides = {c["side"]: c for c in creatures}
        player, enemy = sides["Player"], sides["Enemy"]
        enemy_id = _id(enemy["combat_id"])
        if (len(creatures) != 2 or player["model_id"] != "IRONCLAD"
                or _id(player["combat_id"]) == enemy_id
                or any(c["alive"] is not True or c["hp"] <= 0 for c in creatures)):
            raise ValueError("Expected living Ironclad and one living enemy")
        cards, by_id = _hand(combat["piles"], enemy_id)
        # Deliberately omit native IDs, seeds, deck order, effects and all scores.
        record = {"combat": {
            "player_hp": [player["hp"], player["max_hp"]],
            "energy": [combat["energy"], combat["max_energy"]],
            "visible_enemies": [_enemy(enemy, strong_debuff=strong_debuff)],
            "visible_cards": cards,
        }}
        encode_observation(record)
        return CombatTurn(record, _actions(decision["legal_actions"], by_id))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Missing, malformed or unsupported native observation fields") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--check-build", type=Path, metavar="GAME_ROOT")
    source.add_argument("--observation", type=Path, metavar="JSON")
    args = parser.parse_args(argv)
    try:
        if args.check_build is not None:
            matches = check_build(args.check_build)
            print(json.dumps({"revision": REVISION, "matches": matches}))
            return 0 if all(matches.values()) else 1
        with args.observation.open(encoding="utf-8-sig") as stream:
            turn = read_turn(json.load(stream, object_pairs_hook=unique_fields))
        print(json.dumps({"record": turn.record, "legal": turn.legal}))
        return 0
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
