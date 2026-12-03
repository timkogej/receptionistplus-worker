"""Tool fillers when the caller still waits; owner questions only for the service booked."""

import unittest

from agent.booking_extras import BookingExtras
from agent.tools import FILLER_AFTER_SILENCE_SEC, BookingTools
from tests.test_group_booking import COMPANY


class FillerDelay(unittest.TestCase):
    def test_caller_still_waiting_gets_quick_filler(self):
        bt = BookingTools("salon", COMPANY)
        bt.reply_pending = lambda: True
        self.assertEqual(bt._filler_delay(2.5), FILLER_AFTER_SILENCE_SEC)

    def test_after_own_line_delay_stands(self):
        bt = BookingTools("salon", COMPANY)
        bt.reply_pending = lambda: False
        self.assertEqual(bt._filler_delay(4.5), 4.5)

    def test_after_model_spoke_slots_filler_continues(self):
        bt = BookingTools("salon", COMPANY)
        bt.agent_spoke = lambda: True
        self.assertEqual(bt._get_slots_filler("2026-12-04", "2026-12-04"), "Še trenutek, prosim.")
        bt.agent_spoke = lambda: False
        self.assertIn("petek", bt._get_slots_filler("2026-12-04", "2026-12-04"))

    def test_broken_hook_is_harmless(self):
        bt = BookingTools("salon", COMPANY)
        bt.reply_pending = lambda: 1 / 0
        self.assertEqual(bt._filler_delay(2.5), 2.5)


class QuestionsWithSlots(unittest.TestCase):
    def setUp(self):
        self.bt = BookingTools("salon", COMPANY)
        self.bt.set_booking_extras(BookingExtras.from_settings({
            "booking_questions": [
                {"text": "Imate kakšne poškodbe?", "service_ids": ["77"]},
                {"text": "Prvič pri nas?", "service_ids": []},
            ],
        }))

    def test_other_service_gets_only_general(self):
        result = {}
        self.bt._add_questions(result, ["78"])
        self.assertEqual(result["before_booking_questions"], ["Prvič pri nas?"])

    def test_own_service_gets_its_question(self):
        result = {}
        self.bt._add_questions(result, ["77"])
        self.assertIn("Imate kakšne poškodbe?", result["before_booking_questions"])

    def test_no_questions_no_field(self):
        self.bt.set_booking_extras(BookingExtras())
        result = {}
        self.bt._add_questions(result, ["77"])
        self.assertNotIn("before_booking_questions", result)


class SmsSentence(unittest.TestCase):
    def test_caller_line_vs_given_number(self):
        bt = BookingTools("salon", COMPANY)
        bt._caller_phone = "+38641555123"
        self.assertIn("s katere kličete", bt._sms_sentence("041 555 123"))
        self.assertIn("ki ste mi jo povedali", bt._sms_sentence("040 987 654"))

    def test_hidden_number(self):
        bt = BookingTools("salon", COMPANY)
        self.assertIn("ki ste mi jo povedali", bt._sms_sentence("040 987 654"))


if __name__ == "__main__":
    unittest.main()
