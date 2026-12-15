import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from mss import ScreenShotError
from PIL import Image

from capture import Frame, ScreenCapture, WindowNotFoundError
from knowledge.cards import CATALOG_BUILD, TITLES, lookup
from knowledge.offers import OFFER_TITLES
from vision.combat import CombatHints, annotate, detect_combat, format_fraction
from vision.opener import read_offers


GAME_WINDOW_TITLE = "Slay the Spire 2"
SCREENSHOT_PATH = Path("screen.png")


def save_png(image: Image.Image, path: Path) -> None:
    """Replace a previous capture only once encoding and writing succeed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    pending = Path(temporary.name)
    try:
        with temporary:
            image.save(temporary, format="PNG")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def replay(path: Path):
    """Yield one disconnected frame at a time, in filename order."""
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.suffix.lower() == ".png" and p.is_file())
        if not paths:
            raise ValueError(f"No PNG frames in {path}")
    else:
        paths = [path]
    for source in paths:
        yield source, Frame.from_png(source)


def combat_record(hints: CombatHints | None) -> dict | None:
    """Export partial evidence without desktop geometry or run metadata."""
    if hints is None:
        return None
    cards = []
    for item in hints.costs:
        card = lookup(item.title)
        cards.append({
            "slot": item.slot,
            "displayed_cost": item.value,
            "definition": None if card is None else {**asdict(card), "upgraded": card.upgraded},
        })
    enemies = []
    for hp, intent in zip(hints.enemy_hp, hints.enemy_intents, strict=True):
        markers = []
        if intent.attack_box is not None:
            markers.append("attack")
        if intent.debuff_box is not None:
            markers.append("debuff")
        enemies.append({"hp": hp, "visible_intents": markers, "displayed_damage": intent.damage})
    return {
        "player_hp": hints.player_hp,
        "energy": hints.energy,
        "visible_enemies": enemies,
        "visible_cards": cards,
    }


def describe(hints: CombatHints | None) -> str:
    if hints is None:
        return "unknown"
    details = [
        f"player HP {format_fraction(hints.player_hp)}",
        f"energy {format_fraction(hints.energy)}",
    ]
    enemies = zip(hints.enemy_hp, hints.enemy_bars, hints.enemy_intents, strict=True)
    for index, (hp, box, intent) in enumerate(enemies, 1):
        details.append(f"enemy {index} HP {format_fraction(hp)} at {box}, intent: {intent.description}")
    costs = ["?" if item.value is None else str(item.value) for item in hints.costs]
    details.append("visible costs: " + (" ".join(costs) or "unknown"))
    if any(item.slot is not None for item in hints.costs):
        details.append("slots: " + " ".join(str(item.slot or "?") for item in hints.costs))
    if hints.costs:
        details.append("titles: " + " | ".join(item.title or "?" for item in hints.costs))
    return ", ".join(details)


def inspect_frame(path: Path, frame: Frame, debug_dir: Path | None, json_output: bool):
    hints = detect_combat(frame.bgr, titles=TITLES)
    offers = read_offers(frame.bgr, OFFER_TITLES) if hints is None else None
    if json_output:
        print(json.dumps({
            "catalog_build": CATALOG_BUILD, "combat": combat_record(hints), "offers": offers,
        }))
    else:
        details = "visible offers: " + " | ".join(offers) if offers else describe(hints)
        print(f"{path} ({frame.size[0]}x{frame.size[1]}): {details}")
    if debug_dir is not None:
        save_png(annotate(frame.to_image(), hints), debug_dir / path.name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Capture or replay game frames.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path, help="read a PNG or directory of PNGs offline")
    mode.add_argument("--output", type=Path, help="save the live capture here (default: screen.png)")
    parser.add_argument("--delay", type=int, help="seconds to focus the game (default: 5)")
    parser.add_argument("--debug-dir", type=Path, help="write annotated copies here")
    parser.add_argument("--json", action="store_true", help="print one JSON observation per frame")
    args = parser.parse_args(argv)

    try:
        output = args.output or SCREENSHOT_PATH
        source_path = args.replay or output
        folder = source_path if source_path.is_dir() else source_path.parent
        if args.debug_dir is not None and args.debug_dir.resolve() == folder.resolve():
            raise ValueError("Choose a separate directory for debug images.")

        if args.replay is not None:
            if args.delay is not None:
                parser.error("--delay only applies to live capture")
            for source, frame in replay(args.replay):
                inspect_frame(source, frame, args.debug_dir, args.json)
            return 0

        if output.suffix.lower() != ".png":
            parser.error("--output requires a PNG filename")
        delay = 5 if args.delay is None else args.delay
        if delay < 0:
            parser.error("--delay cannot be negative")
        time.sleep(delay)
        frame = ScreenCapture(window_title=GAME_WINDOW_TITLE).capture()
        save_png(frame.to_image(), output)
        if not args.json:
            print(f"Saved {frame.size[0]}x{frame.size[1]} at {frame.origin} to {output.resolve()}")
        inspect_frame(output, frame, args.debug_dir, args.json)
        return 0

    except (WindowNotFoundError, ScreenShotError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
