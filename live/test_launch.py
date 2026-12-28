"""Exercise desktop launch selection without starting a game or reading user files."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from live import play
from live.advisor import Champion
from live.audit import decisions
from live.test_audit import offer
from src.training import act_policy
from tests.test_act_map import frame_for
from tests.test_act_menus import rest
from tests.test_act_policy import visible
from tests.test_linked_policy import combat_frame


class LaunchTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.game = self.root / "game"
        dll = self.game / "data_sts2_windows_x86_64" / "sts2.dll"
        dll.parent.mkdir(parents=True)
        dll.write_bytes(b"test assembly")
        self.manifest = self.game / "mods" / "SpireObserver" / "SpireObserver.json"
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text('{"version":"0.3.0"}')
        self.manifest.with_suffix(".dll").touch()
        self.enterContext(patch.multiple(play, GAME=self.game, ROOT=self.root,
                                         ASSEMBLY=sha256(dll.read_bytes()).hexdigest()))
        self.enterContext(patch.dict(os.environ, LOCALAPPDATA=str(self.root)))
        self.open = self.enterContext(patch.object(play, "game_open", return_value=False))
        self.load = self.enterContext(patch.object(play, "load_champion",
                                                    return_value=Champion(11, 417, 35, Mock())))
        self.start = self.enterContext(patch.object(play.subprocess, "Popen"))

    def test_selected_model_and_session_reach_monitor(self):
        folder, champion, game = play.launch_selected(11, 417, 35)
        self.load.assert_called_once_with(self.root / "runs/simulator-dashboard/act-training.sqlite3", 417)
        self.assertIs(champion, self.load.return_value)
        self.assertIs(game, self.start.return_value)
        args, kwargs = self.start.call_args
        self.assertEqual(args, ([str(self.game / "SlayTheSpire2.exe")],))
        self.assertEqual(kwargs["cwd"], self.game)
        self.assertEqual(kwargs["env"]["SPIRE_PILOT"], folder.name)
        self.assertEqual(kwargs["env"]["SPIRE_OBSERVER"], "1")
        self.assertEqual(kwargs["env"]["SPIRE_PILOT_AUDIT"], "0")
        self.assertEqual(folder.parent, self.root / "SpireSlayer/observer")
        (folder / "request.json").touch()
        game.poll.return_value = 0
        with patch.object(play, "service") as service:
            play.monitor(folder, champion, game)
            service.assert_called_once_with(folder, champion, game, planner=None)
        self.assertFalse(folder.exists())

    def test_ppo_selection_uses_the_actor_for_a_live_decision(self):
        self.manifest.write_text('{"version":"0.6.0"}')
        model = act_policy.policy(31, embeddings=True, shared_menu=True)
        with patch("src.ppo_checkpoint.Checkpoints.load_actor", return_value=(73, 500, model)) as load:
            folder, selected, game = play.launch_ppo(73, 500)
        load.assert_called_once_with(73, 500)
        self.load.assert_not_called()
        self.assertEqual((selected.run_id, selected.update), (73, 500))
        self.assertIs(selected.model, model)
        packet = dict(request=str(uuid4()), frame=visible(frame_for()))
        reply = play.answer(packet, selected, np.random.default_rng(7))
        self.assertIn(reply["action_id"], ("choose_map:0:1", "choose_map:2:1"))
        planned = play.answer(packet, selected, np.random.default_rng(7),
                              planner=play.RoutePlanner(selected, seed=7))
        first = planned["route"][0]
        self.assertEqual(planned["action_id"], f"choose_map:{first['col']}:{first['row']}")
        self.assertEqual(planned["route"][-1], dict(col=6, row=4))
        game.poll.return_value = 0
        play.monitor(folder, selected, game)

    def test_current_observer_v7_combat_and_menu_match_frozen_policy(self):
        self._check_frozen_policy(act_policy.CombatPolicy(31), act_policy.COMBAT_VERSION)

    def test_current_observer_v8_combat_and_menu_match_frozen_policy(self):
        self._check_frozen_policy(act_policy.ActionPolicy(31), act_policy.ACTION_VERSION)

    def test_current_observer_v10_combat_and_menu_match_frozen_policy(self):
        self._check_frozen_policy(act_policy.V10Policy(31), act_policy.V10_VERSION)

    def _check_frozen_policy(self, original, version):
        manifest = Path(__file__).with_name("SpireObserver.json")
        self.manifest.write_bytes(manifest.read_bytes())
        self.assertEqual(json.loads(self.manifest.read_bytes())["version"], "0.8.1")
        saved = act_policy.unpack(act_policy.pack(original))
        with patch.object(play.Checkpoints, "load_actor", return_value=(73, 500, saved)):
            folder, selected, game = play.launch_ppo(73, 500)
        self.assertIs(selected.model, saved)
        self.assertEqual(act_policy.version(selected.model), version)
        for frame in (visible(combat_frame()), visible(rest()), visible(frame_for())):
            frame["observation"]["run"]["act_index"] = 0
            decision = act_policy.encode_act(frame, model=original, campaign=True)
            packet = dict(request=str(uuid4()), frame=frame)
            reply = play.answer(packet, selected, np.random.default_rng(8))
            self.assertEqual(reply["action_id"], decision.sample(original, np.random.default_rng(8)))
        game.poll.return_value = 0
        play.monitor(folder, selected, game)

    def test_ppo_audit_records_the_resolved_update(self):
        self.manifest.write_text('{"version":"0.7.0"}')
        model = act_policy.policy(31, embeddings=True, shared_menu=True)
        with patch.object(play.Checkpoints, "load_actor", return_value=(73, 500, model)) as load:
            folder, selected, game = play._start(None, audit=True, ppo_selection=(None, None))
        load.assert_called_once_with(None, None)
        game.poll.return_value = 0
        play.monitor(folder, selected, game)
        header = json.loads(folder.with_suffix(".jsonl").read_bytes())
        session = dict(run_id=73, update=500, version="0.7.0")
        self.assertEqual(header, dict(event="session", **session))
        row, = decisions([header, offer("a")])
        self.assertEqual(row["session"], session)

    def test_ppo_requires_current_observer_and_game_still_closed(self):
        with self.assertRaisesRegex(ValueError, "0.6.0"):
            play.launch_ppo(73, 500)
        self.manifest.write_text('{"version":"0.6.0"}')
        self.open.side_effect = [False, True]
        with patch.object(play.Checkpoints, "load_actor", return_value=(73, 500, Mock())):
            with self.assertRaisesRegex(ValueError, "Close"):
                play.launch_ppo(73, 500)
        self.start.assert_not_called()
        self.assertFalse((self.root / "SpireSlayer").exists())

    def test_missing_or_invalid_ppo_selection_never_falls_back_to_campaign(self):
        self.manifest.write_text('{"version":"0.6.0"}')
        for args in ((False, 500), (73, None), (73, -1), (73, 500)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                play.launch_ppo(*args)
        self.load.assert_not_called()
        self.start.assert_not_called()
        self.assertFalse((self.root / "SpireSlayer").exists())

    def test_audit_requires_support_and_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "decision audits"):
            play._start(417, audit=True)
        self.start.assert_not_called()
        self.manifest.write_text('{"version":"0.4.0"}')
        folder, _, game = play._start(417, audit=True)
        self.assertEqual(self.start.call_args.kwargs["env"]["SPIRE_PILOT_AUDIT"], "1")
        game.poll.return_value = 0
        play.monitor(folder, self.load.return_value, game)
        self.assertEqual(json.loads(folder.with_suffix(".jsonl").read_bytes()),
                         dict(event="session", run_id=11, generation=417, network=35, version="0.4.0"))

    def test_card_purpose_release_is_accepted_by_launcher(self):
        self.manifest.write_text('{"version":"0.6.0"}')
        folder, champion, game = play._start(417, audit=True)
        game.poll.return_value = 0
        play.monitor(folder, champion, game)
        self.assertEqual(json.loads(folder.with_suffix(".jsonl").read_bytes())["version"], "0.6.0")

    def test_planned_audit_launcher_only_replies_with_one_current_command(self):
        self.manifest.write_text('{"version":"0.5.0"}')
        self.load.return_value = Champion(11, 417, 35, act_policy.policy(2, embeddings=True))
        packet = dict(request=str(uuid4()), frame=visible(frame_for()))
        replies = []

        def game_poll():
            folder = self.root / "SpireSlayer/observer" / self.start.call_args.kwargs["env"]["SPIRE_PILOT"]
            request = folder / "request.json"
            if not request.exists():
                request.write_text(json.dumps(packet))
                return None
            if not replies:
                replies.append(json.loads((folder / "reply.json").read_bytes()))
            return 0

        self.start.return_value.poll.side_effect = game_poll
        with patch.object(play.time, "sleep"):
            play.launch(417, audit=True, plan_route=True)
        reply, = replies
        self.assertEqual(set(reply), {"request", "action_id", "label", "route"})
        self.assertEqual(reply["request"], packet["request"])
        col = int(reply["label"].split("\nPath  ")[1].split()[0]) - 1
        self.assertIn(col, (0, 2))
        self.assertEqual(reply["action_id"], f"choose_map:{col}:1")
        self.assertEqual(reply["route"][0], dict(col=col, row=1))
        self.assertEqual(reply["route"][-1], dict(col=6, row=4))

    def test_changed_or_invalid_selection_never_launches(self):
        for selection in ((12, 417, 35), (11, 418, 35), (11, 417, 36),
                          (11, None, 35), (11, 417, 35.0), (False, 417, 35)):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                play.launch_selected(*selection)
        self.start.assert_not_called()
        self.assertFalse((self.root / "SpireSlayer").exists())

    def test_existing_window_or_wrong_mod_never_starts_another_game(self):
        self.open.return_value = True
        with self.assertRaisesRegex(ValueError, "Close"):
            play.launch_selected(11, 417, 35)
        self.open.return_value = False
        for manifest in ('{"version":"0.1.0"}', '{"version":"0.2.0"}', '[]'):
            self.manifest.write_text(manifest)
            with self.assertRaisesRegex(ValueError, "Install"):
                play.launch_selected(11, 417, 35)
        self.start.assert_not_called()

    def test_failed_start_leaves_no_session_and_cli_can_retry_default(self):
        self.start.side_effect = OSError("cannot launch")
        self.manifest.write_text('{"version":"0.4.0"}')
        with self.assertRaisesRegex(OSError, "cannot launch"):
            play._start(417, audit=True)
        with self.assertRaisesRegex(OSError, "cannot launch"):
            play.launch_selected(11, 417, 35)
        self.assertEqual(list((self.root / "SpireSlayer/observer").iterdir()), [])
        self.start.side_effect = None
        with patch.object(play, "monitor") as monitor:
            play.launch()
        self.assertIsNone(self.load.call_args.args[1])
        monitor.assert_called_once()
