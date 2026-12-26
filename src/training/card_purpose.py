"""Normalize the operation of a card picker without exposing native stacks."""

import re

PURPOSES = ("unknown", "gain", "remove", "upgrade", "transform", "enchant")

# PendingNativeChoice.Snapshot already records these frames. Match exact
# selector names only, never an event, relic, card, option ID or translated text.
_COMMAND = "MegaCrit.Sts2.Core.Commands.CardSelectCmd"
_SELECTOR = re.compile(re.escape(_COMMAND) + r"\+<(From[A-Za-z]+)>d__[0-9]+\.MoveNext")
_OPERATIONS = {
    "FromSimpleGridForRewards": "gain",
    "FromDeckForUpgrade": "upgrade",
    "FromHandForUpgrade": "upgrade",
    "FromDeckForTransformation": "transform",
    "FromDeckForEnchantment": "enchant",
}


def card_purpose(choice: dict, *, in_combat: bool = False) -> str:
    """Read a typed Observer operation or the simulator's innermost selector."""
    if "purpose" in choice:
        purpose = choice["purpose"]
        if type(purpose) is not str or purpose not in PURPOSES or "provenance" in choice:
            raise ValueError("Invalid live card purpose")
        return purpose
    stack = choice.get("provenance", "")
    if type(stack) is not str:
        raise ValueError("Invalid card selector provenance")
    frames = iter(stack.split(" > "))
    for frame in frames:
        if match := _SELECTOR.fullmatch(frame):
            method = match[1]
            if method == "FromChooseACardScreen":
                # In combat the same screen can resolve a non-card effect.
                return "unknown" if in_combat else "gain"
            if method == "FromDeckGeneric":
                # FromDeckForRemoval is a synchronous wrapper. Its absence
                # (including inlined or truncated stacks) gives no evidence.
                caller = next(frames, "")
                if caller == _COMMAND + ".FromDeckGeneric":
                    caller = next(frames, "")
                if caller == _COMMAND + ".FromDeckForRemoval":
                    return "remove"
            return _OPERATIONS.get(method, "unknown")
    return "unknown"  # Older Observer logs have neither field.
