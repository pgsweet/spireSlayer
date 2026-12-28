"""Check Punch Off's event-to-combat boundary independently of the simulator."""

from unittest import TestCase

from tests.check_act_pilot import _event_fight


class PunchOffTests(TestCase):
    def test_only_the_acknowledged_act_one_fight_can_enter_combat(self):
        def recognized(*, campaign=True, act=0, node="Unknown", event="PUNCH_OFF",
                       prompt="event_choice", kind="choose_event",
                       key="PUNCH_OFF.pages.I_CAN_TAKE_THEM.options.FIGHT"):
            previous = dict(event=dict(model_id=event), decision=dict(kind=prompt))
            action = dict(kind=kind, parameters=dict(text_key=key))
            route = [] if node is None else [dict(point_type=node)]
            return _event_fight(previous, action, route, campaign=campaign, act_index=act)

        self.assertTrue(recognized())
        for change in (dict(campaign=False), dict(act=1), dict(act=2), dict(node=None),
                       dict(node="Monster"), dict(node="Elite"), dict(event="OTHER"),
                       dict(prompt="event_complete"), dict(kind="leave_event"),
                       dict(key="PUNCH_OFF.pages.INITIAL.options.I_CAN_TAKE_THEM"),
                       dict(key="PUNCH_OFF.pages.INITIAL.options.NAB"),
                       dict(key="DENSE_VEGETATION.pages.REST.options.FIGHT")):
            with self.subTest(**change):
                self.assertFalse(recognized(**change))
