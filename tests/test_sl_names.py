"""Staff names in the right case, and the owner's questions only for their service."""

import unittest

from agent.booking_extras import BookingExtras
from agent.sl_names import fix_name_cases, name_forms
from agent.spoken_text import OneQuestion, SpokenTextFilter


class Names(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(name_forms("Luka"), {"loc": "Luki", "ins": "Luko"})
        self.assertEqual(name_forms("Maja"), {"loc": "Maji", "ins": "Majo"})
        self.assertEqual(name_forms("Gal"), {"loc": "Galu", "ins": "Galom"})
        self.assertEqual(name_forms("Matej"), {"loc": "Mateju", "ins": "Matejem"})
        self.assertEqual(name_forms("Marko"), {"loc": "Marku", "ins": "Markom"})
        self.assertIsNone(name_forms("Karmen"))

    def test_fix(self):
        names = ["Luka", "Gal", "Maja"]
        self.assertEqual(fix_name_cases("Masaža glave pri Luku v ponedeljek.", names), "Masaža glave pri Luki v ponedeljek.")
        self.assertEqual(fix_name_cases("na voljo pri Gal ali Luka", names), "na voljo pri Galu ali Luka")
        self.assertEqual(fix_name_cases("Termin z Luka je prost, pri Maji tudi.", names), "Termin z Luko je prost, pri Maji tudi.")
        self.assertEqual(fix_name_cases("Luka ima prosto.", names), "Luka ima prosto.")


class OwnerQuestions(unittest.TestCase):
    extras = BookingExtras.from_settings({"booking_questions": [
        {"text": "Imate kakšne poškodbe ali bolečine, na katere naj bomo pozorni?", "service_ids": ["46"]},
        {"text": "Ste že bili pri nas?", "service_ids": []},
    ]})

    def spoken(self, text, service_ids):
        f = OneQuestion(SpokenTextFilter(set(), "sl"), never=self.extras.not_for(service_ids))
        return (f.feed(text) + f.flush()).strip()

    def test_other_service_question_is_dropped(self):
        q = "Hvala. Imate kakšne poškodbe ali bolečine, na katere naj bomo pozorni?"
        self.assertEqual(self.spoken(q, ["77"]), "Hvala.")
        self.assertEqual(self.spoken(q, ["46"]), q)

    def test_unscoped_question_stays(self):
        self.assertEqual(self.extras.not_for(["77"]), ["Imate kakšne poškodbe ali bolečine, na katere naj bomo pozorni?"])
        self.assertEqual(self.spoken("Ste že bili pri nas?", ["77"]), "Ste že bili pri nas?")


if __name__ == "__main__":
    unittest.main()
