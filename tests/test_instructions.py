import unittest

from reflex_grounder.data.instructions import extract


class InstructionTest(unittest.TestCase):
    def q(self, s):
        e = extract(s)
        return (e.query.text, e.query.role) if e.query else e.reason

    def test_verbs_articles_widgets_and_places_are_dropped(self):
        self.assertEqual(("settings", None), self.q("Click on the settings icon at the top right corner"))
        self.assertEqual(("Sign out", None), self.q("Click on the Sign out option "))
        self.assertEqual(("View results", None), self.q("Click on the View results button"))
        self.assertEqual(("search", None), self.q("At the top of the screen, click on the search bar."))
        self.assertEqual(("Login with Fitbit", None), self.q("Click on the Login with Fitbit button at the bottom of the screen"))

    def test_quotes_win(self):
        self.assertEqual(("EMPLOYMENT FAIR EVENT", None), self.q('Open the "EMPLOYMENT FAIR EVENT" meeting tab.'))

    def test_roles_and_owned_controls(self):
        self.assertEqual(("Panther Plus brand", "checkbox"), self.q("Click on the check box of Panther Plus brand"))
        self.assertEqual(("Wi-Fi", "switch"), self.q("Tap the switch next to Wi-Fi"))

    def test_aliases_negation_and_non_targets(self):
        self.assertEqual(("more options", None), self.q("click on three dots at the top right corner of the screen"))
        self.assertEqual(("don't send", None), self.q("click on don't send option"))
        self.assertEqual("positional", self.q("Click on the first result in the list."))
        self.assertEqual("positional", self.q("Click anywhere on the screen to get options."))
        self.assertEqual("navigation", self.q("Go to the previous page "))

    def test_a_verb_that_names_the_control_is_kept(self):
        self.assertEqual(("select", None), self.q("Click on the select button at the top of the screen"))
        self.assertEqual(("close", None), self.q("Click on the cross at the top-right corner of the screen to close the ad."))


if __name__ == "__main__":
    unittest.main()
