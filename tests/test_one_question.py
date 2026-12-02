"""One question per reply (agent/spoken_text.OneQuestion)."""

import unittest

from agent.spoken_text import OneQuestion, SpokenTextFilter


def spoken(text, step):
    f = OneQuestion(SpokenTextFilter(set(), "sl"))
    out = "".join(f.feed(text[i:i + step]) for i in range(0, len(text), step))
    return (out + f.flush()).strip()


class OneQuestionTest(unittest.TestCase):
    def check(self, text, want):
        for step in (1, 4, 11, 500):
            self.assertEqual(spoken(text, step), want, step)

    def test_second_question_is_left_out(self):
        self.check(
            "Prosim! Imate kakšne poškodbe ali bolečine? Pa še, na katero številko vas lahko "
            "kontaktiramo? Kličete s te številke, ali želite drugo?",
            "Prosim! Imate kakšne poškodbe ali bolečine?",
        )

    def test_one_question_and_statements_stay(self):
        for text in (
            "V četrtek imamo prosto. Vam ustreza dopoldan ali popoldan?",
            "Vam to ustreza? Potrdilo dobite po SMS-u.",
            "Hvala za klic in lep dan!",
            "Prosim? Kateri dan ste rekli?",
        ):
            self.check(text, text)


if __name__ == "__main__":
    unittest.main()
