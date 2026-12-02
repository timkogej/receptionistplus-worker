"""The read-back decides which group option is booked."""

import types
import unittest

from agent.group_booking import GroupBooking
from agent.spoken_time import lists_times


def confirmed(option, *said):
    g = GroupBooking.__new__(GroupBooking)
    g._options = [{"slots": [{"time": t}, {"time": t}]} for t in ("10:00", "11:00", "13:00")]
    g._bt = types.SimpleNamespace(_language="sl")
    items = [types.SimpleNamespace(type="message", role="assistant", text_content=t) for t in said]
    ctx = types.SimpleNamespace(session=types.SimpleNamespace(history=types.SimpleNamespace(items=items)))
    return g._confirmed_option(ctx, option)


class GroupOption(unittest.TestCase):
    def test_read_back_wins(self):
        read_back = "Torej masaža za oba v petek, ob desetih dopoldan. Je tako prav?"
        self.assertEqual(confirmed(2, read_back, "Kako je ime vašemu možu?"), 0)
        self.assertEqual(confirmed(0, read_back), 0)

    def test_no_single_time_said(self):
        self.assertEqual(confirmed(2, "Prosto je ob desetih ali enajstih."), 2)
        self.assertEqual(confirmed(1, "Kako vam lahko pomagam?"), 1)

    def test_list_detection(self):
        for text in ("Imamo prosto ob dvanajstih, enih ali pól treh.", "ob desetih in enajstih", "ob desetih ali ob enih"):
            self.assertTrue(lists_times(text), text)
        for text in ("Torej masaža v petek, ob desetih dopoldan. Je tako prav?", "v sredo, devetega decembra, ob pól treh popoldan"):
            self.assertFalse(lists_times(text), text)


if __name__ == "__main__":
    unittest.main()
