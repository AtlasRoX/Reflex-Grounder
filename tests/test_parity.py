"""The Python features and prior must equal the Kotlin reference exactly.

The fixtures hold screens with the feature rows and prior logits that the Eidas (Kotlin) implementation computed for every
candidate: 600 synthetic screens, and 300 real ones from AndroidControl (Google Research, Apache 2.0) with queries taken from
their instructions. Any drift here means a model trained on one side scores differently on the other.
"""
import gzip
import json
import math
import unittest
from pathlib import Path

from reflex_grounder.features import Query, QueryIndex, ScreenIndex, compute
from reflex_grounder.grounder import Scorer

FIXTURES = Path(__file__).parent / "fixtures"


def _query(o: dict) -> Query:
    return Query(o.get("text") or "", o.get("role"), bool(o.get("field")), o.get("near"))


class ParityTest(unittest.TestCase):
    def test_synthetic_screens_match_the_kotlin_reference(self):
        cases, rows = self.check(FIXTURES / "parity-synthetic.jsonl.gz")
        self.assertEqual(cases, 600)
        self.assertGreater(rows, 5000)

    def test_real_screens_match_the_kotlin_reference(self):
        cases, rows = self.check(FIXTURES / "parity-androidcontrol.jsonl.gz")
        self.assertEqual(cases, 300)
        self.assertGreater(rows, 5000)

    def check(self, path: Path) -> tuple[int, int]:
        prior = Scorer.prior()
        cases = rows = 0
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for n, line in enumerate(f):
                o = json.loads(line)
                idx = ScreenIndex(o["elements"])
                q = QueryIndex(_query(o["query"]))
                got = [compute(q, e, idx) for e in idx.candidates]
                self.assertEqual(len(got), len(o["rows"]), f"{path.name} case {n}: candidate count")
                for i, (a, b) in enumerate(zip(got, o["rows"])):
                    for k, (x, y) in enumerate(zip(a, b)):
                        self.assertTrue(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9), f"{path.name} case {n} candidate {i} feature {k}: {x} != {y}")
                    self.assertTrue(math.isclose(prior.logit(a), o["priorLogits"][i], rel_tol=1e-9, abs_tol=1e-9), f"{path.name} case {n} prior logit {i}")
                cases += 1
                rows += len(got)
        return cases, rows


if __name__ == "__main__":
    unittest.main()
