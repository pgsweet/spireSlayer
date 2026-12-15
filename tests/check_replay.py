"""Explicit check of local captures. Run from the repo root with -m tests.check_replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.capture import Frame
from src.knowledge.cards import CATALOG_BUILD, TITLES
from src.knowledge.offers import OFFER_TITLES
from src.vision.combat import detect_combat
from src.vision.hand import detect_costs
from src.vision.opener import read_offers


def check_frame(name, bgr, expected, scale, expected_offers):
    offers = read_offers(bgr, OFFER_TITLES)
    if offers != expected_offers:
        raise AssertionError(f"{name}: expected offers {expected_offers}, got {offers}")
    hints = detect_combat(bgr, titles=TITLES)
    if expected is None:
        if hints is not None:
            raise AssertionError(f"{name}: unexpected combat detection {hints}")
        return
    if hints is None:
        raise AssertionError(f"{name}: missing health bars")

    points = [expected["player_bar_center"], *expected["enemy_bar_centers"]]
    boxes = [hints.player_bar, *hints.enemy_bars]
    if len(boxes) != len(points):
        raise AssertionError(
            f"{name}: expected {len(points) - 1} enemy bars, got {len(boxes) - 1}"
        )
    for box, (x, y) in zip(boxes, points, strict=True):
        left, top, right, bottom = box
        if not (left <= x * scale < right and top <= y * scale < bottom):
            raise AssertionError(f"{name}: bar {box} misses {(x * scale, y * scale)}")
    values = {
        "player_hp": tuple(expected["player_hp"]),
        "enemy_hp": tuple(map(tuple, expected["enemy_hp"])),
        "energy": tuple(expected["energy"]),
    }
    for field, value in values.items():
        actual = getattr(hints, field)
        if actual != value:
            raise AssertionError(f"{name}: {field} expected {value}, got {actual}")
    intents = [
        {
            "attack": item.attack_box is not None,
            "damage": item.damage,
            "debuff": item.debuff_box is not None,
        }
        for item in hints.enemy_intents
    ]
    if intents != expected["enemy_intents"]:
        raise AssertionError(f"{name}: expected {expected['enemy_intents']}, got {intents}")
    check_cards(name, hints.costs, expected)
    if any(item.slot is not None for item in hints.costs):
        raise AssertionError(f"{name}: unexpected slot on unnumbered hand")


def check_cards(name, cards, expected):
    actual = [(card.title, card.value) for card in cards]
    pairs = list(zip(expected["hand"], expected["costs"], strict=True))
    if actual != pairs:
        raise AssertionError(f"{name}: expected {pairs}, got {actual}")


def check_numbered_hand(path, labels):
    # The attachment is a crop. Supply only the missing canvas dimensions,
    # never a fake combat HUD or any labels to the reader.
    crop = Frame.from_png(path)
    expected = labels["numbered_hand_crop"]
    if crop.size != tuple(expected["size"]):
        raise AssertionError(f"{path}: unexpected crop size {crop.size}")
    width, height = labels["size"]
    image = Image.new("RGB", (width, height))
    image.paste(crop.to_image(), ((width - crop.size[0]) // 2, height - crop.size[1]))
    for h in (height, 1080, 900, 720):
        resized = image.resize((round(width * h / height), h), Image.Resampling.BICUBIC)
        cards = detect_costs(np.asarray(resized)[:, :, ::-1], titles=TITLES)
        check_cards(f"{path} at {h}p", cards, expected)
        slots = [c.slot for c in cards]
        if slots != expected["slots"]:
            raise AssertionError(f"{path} at {h}p: unexpected slots {slots}")
    print(f"OK {path} (padded hand crop and 3 resized copies)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbered-hand", type=Path, help="also check the optional hand crop")
    args = parser.parse_args()
    manifest = Path(__file__).with_name("ironclad-01.json")
    labels = json.loads(manifest.read_text(encoding="utf-8"))
    if labels["build"] != CATALOG_BUILD:
        raise AssertionError(f"Recheck catalog {CATALOG_BUILD} against {labels['build']}")
    folder = Path("runs") / manifest.stem
    for sample in labels["frames"]:
        path = folder / sample["file"]
        frame = Frame.from_png(path)
        if frame.size != tuple(labels["size"]):
            raise AssertionError(f"{path}: unexpected size {frame.size}")
        expected = labels["opening"] if sample["screen"] == "opening" else None
        offers = tuple(sample["offers"]) if "offers" in sample else None
        check_frame(path, frame.bgr, expected, 1, offers)
        # Derived copies only exercise resizing, not independent game layouts.
        image = frame.to_image()
        for height in (720, 900, 1080):
            scale = height / image.height
            size = (round(image.width * scale), height)
            rgb = image.resize(size, Image.Resampling.BICUBIC)
            check_frame(f"{path} at {height}p", np.asarray(rgb)[:, :, ::-1], expected, scale, offers)
        print(f"OK {path} (original and 3 resized copies)")
    if args.numbered_hand is not None:
        check_numbered_hand(args.numbered_hand, labels)


if __name__ == "__main__":
    main()
