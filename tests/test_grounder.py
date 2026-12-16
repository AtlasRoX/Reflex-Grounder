import unittest

from reflex_grounder import NAMES, SET_ID, Grounder, Query, Scorer, softmax_with_none
from reflex_grounder.concepts import concepts_of as _concepts, opposed
from reflex_grounder.text import normalize


def concepts_of(text):
    return _concepts(normalize(text))


def el(name, bounds, role="Button", clickable=True, editable=False, rid=None, **kw):
    e = {"role": role, "name": name, "bounds": bounds, "resourceId": rid, "clickable": clickable, "editable": editable,
         "scrollable": False, "longClickable": False, "hint": False, "focused": False, "secret": False, "placeholder": None,
         "searchField": False, "states": []}
    e.update(kw)
    return e


DIALOG = [
    el("Do you want to save the changes you made?", [80, 400, 920, 470], role="TextView", clickable=False),
    el("Discard", [500, 520, 700, 580]),
    el("Save", [720, 520, 920, 580]),
]


class GrounderTest(unittest.TestCase):
    def test_bundled_model_matches_the_feature_set(self):
        s = Scorer.bundled()
        self.assertEqual(len(s.weights), len(NAMES))
        self.assertTrue(SET_ID.startswith("g1-"))
        self.assertGreater(s.min_confidence, 0.5)

    def test_softmax_with_none_sums_to_one(self):
        p = softmax_with_none([2.0, -1.0, 0.5])
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertEqual(len(p), 4)

    def test_finds_the_button_not_the_sentence(self):
        g = Grounder().ground(Query("save"), DIALOG)
        self.assertIsNotNone(g.accepted)
        self.assertEqual(g.accepted["name"], "Save")

    def test_discard_is_never_taken_for_save(self):
        g = Grounder().ground(Query("save"), DIALOG[:2])
        self.assertIsNone(g.accepted)

    def test_absent_target_is_not_accepted(self):
        g = Grounder().ground(Query("checkout"), DIALOG)
        self.assertIsNone(g.accepted)

    def test_empty_screen_grounds_nothing(self):
        self.assertIsNone(Grounder().ground(Query("save"), []).accepted)


class MissingWordTest(unittest.TestCase):
    SCREEN = [
        {"name": "Wi-Fi", "role": "Text", "bounds": [0, 100, 999, 160]},
        {"name": "Saved networks", "role": "Button", "clickable": True, "bounds": [400, 170, 600, 230]},
        {"name": "Add network", "role": "Button", "clickable": True, "bounds": [400, 270, 600, 330]},
    ]

    def test_a_shared_verb_is_not_enough_when_the_object_differs(self):
        # seen on a real phone: "Add Alarm" on the Wi-Fi screen landed on "Add network" with v0.1
        for scorer in (Scorer.prior(), Scorer.bundled()):
            g = Grounder(scorer)
            self.assertIsNone(g.ground(Query("Add Alarm"), self.SCREEN).accepted)
            self.assertEqual(g.ground(Query("add network"), self.SCREEN).accepted["name"], "Add network")
            self.assertEqual(g.ground(Query("Add netwrok"), self.SCREEN).accepted["name"], "Add network")

    def test_misspelt_shortened_and_synonym_words_count_as_carried(self):
        from reflex_grounder.features import ElementText, QueryIndex, _missing
        el = lambda n: ElementText({"name": n, "bounds": [0, 0, 10, 10], "clickable": True})
        self.assertEqual(_missing(QueryIndex(Query("Add Alarm")), el("Add network")), 0.5)
        for q, name in [("Add alarm", "New alarm"), ("wifi", "Wi-Fi"), ("log in", "Sign in"), ("Sett", "Settings"), ("Setings", "Settings")]:
            self.assertEqual(_missing(QueryIndex(Query(q)), el(name)), 0.0, (q, name))


class ConceptsTest(unittest.TestCase):
    def test_synonyms_share_a_concept(self):
        self.assertTrue(concepts_of("ok") & concepts_of("okay"))

    def test_negated_words_name_no_concept(self):
        self.assertFalse(concepts_of("don't allow") & concepts_of("allow"))
        self.assertFalse(concepts_of("donwt allow") & concepts_of("allow"))

    def test_opposites(self):
        self.assertTrue(opposed(concepts_of("log out"), concepts_of("sign in")))


if __name__ == "__main__":
    unittest.main()
