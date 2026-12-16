"""Tests for the trainer on synthetic samples with a known answer. Needs numpy (pip install .[train])."""
import json
import math
import os
import random
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # the grounder itself needs no numpy; only training does
    raise unittest.SkipTest("numpy is not installed")

from reflex_grounder import trainer as tg

FEATURES = ["exact", "noise_a", "noise_b", "actionable"]


def synthetic(path, n=600, apps=8, seed=1):
    """Feature 0 marks the right element (with 5% label noise), feature 3 is actionable, the rest is noise; 20% of screens lack the target."""
    rnd = random.Random(seed)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"featureSet": "test-set", "features": FEATURES, "format": tg.SAMPLE_FORMAT}) + "\n")
        for i in range(n):
            c = rnd.randint(3, 25)
            rows = [[0.0, rnd.random(), rnd.random(), float(rnd.random() < 0.6)] for _ in range(c)]
            label = -1
            if rnd.random() > 0.2:
                label = rnd.randrange(c)
                rows[label][0] = 1.0
                rows[label][3] = 1.0
                if rnd.random() < 0.05:  # a decoy that also looks exact
                    rows[(label + 1) % c][0] = 1.0
            f.write(json.dumps({"featureSet": "test-set", "rows": rows, "label": label,
                                "source": "teacher" if i % 4 == 0 else "reflex", "app": f"app{i % apps}"}) + "\n")


class TrainGrounderTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.samples = os.path.join(self.dir.name, "s.jsonl")
        self.out = os.path.join(self.dir.name, "m.json")
        synthetic(self.samples)

    def tearDown(self):
        self.dir.cleanup()

    def test_learns_the_signal_and_writes_a_device_model(self):
        with open(os.devnull, "w") as null:
            stdout, sys.stdout = sys.stdout, null
            try:
                self.assertEqual(0, tg.main([self.samples, "--out", self.out, "--epochs", "300"]))
            finally:
                sys.stdout = stdout
        with open(self.out, encoding="utf-8") as f:
            m = json.load(f)
        self.assertEqual(tg.FORMAT, m["format"])
        self.assertEqual(FEATURES, m["features"])
        w = dict(zip(m["features"], m["weights"]))
        self.assertGreater(w["exact"], 3.0)
        self.assertGreater(w["exact"], abs(w["noise_a"]) * 5)
        self.assertTrue(0.5 <= m["minConfidence"] <= 0.99)
        self.assertGreater(m["metrics"]["val_top1"], 0.9)
        self.assertGreater(m["metrics"]["val_precision"], 0.95)

    def test_gradient_matches_finite_differences(self):
        d = tg.load([self.samples], 2.0).subset(np.arange(40))
        rng = np.random.default_rng(0)
        w, b = rng.normal(size=len(FEATURES)), 0.3
        _, gw, gb = tg.loss_and_grad(d, w, b, 0.01)
        eps = 1e-6
        for k in range(len(FEATURES)):
            dw = np.zeros_like(w)
            dw[k] = eps
            num = (tg.loss_and_grad(d, w + dw, b, 0.01)[0] - tg.loss_and_grad(d, w - dw, b, 0.01)[0]) / (2 * eps)
            self.assertAlmostEqual(num, gw[k], places=5)
        num_b = (tg.loss_and_grad(d, w, b + eps, 0.01)[0] - tg.loss_and_grad(d, w, b - eps, 0.01)[0]) / (2 * eps)
        self.assertAlmostEqual(num_b, gb, places=5)

    def test_probabilities_include_none_and_sum_to_one(self):
        d = tg.load([self.samples], 1.0)
        p, none = tg.segment_probs(d, np.ones(len(FEATURES)) * 50, 10.0)
        sums = np.add.reduceat(p, d.starts) + none
        self.assertTrue(np.allclose(sums, 1.0))
        self.assertTrue(np.all(np.isfinite(p)))

    def test_validation_holds_out_whole_apps(self):
        d = tg.load([self.samples], 1.0)
        tr, val = tg.split_by_app(d, 0.25, 3)
        self.assertFalse({d.apps[i] for i in tr} & {d.apps[i] for i in val})
        self.assertEqual(d.size, len(tr) + len(val))

    def test_rejects_mismatched_rows(self):
        bad = os.path.join(self.dir.name, "bad.jsonl")
        with open(bad, "w", encoding="utf-8") as f:
            f.write(json.dumps({"featureSet": "x", "features": FEATURES, "format": tg.SAMPLE_FORMAT}) + "\n")
            f.write(json.dumps({"featureSet": "x", "rows": [[0.0, 1.0]], "label": 0, "source": "reflex", "app": "a"}) + "\n")
        with self.assertRaises(SystemExit):
            tg.load([bad], 1.0)

    def test_bounds_hold_after_training(self):
        rng = np.random.default_rng(3)
        feats = ["a", "b"]
        rows, starts, counts, labels = [], [], [], []
        for _ in range(200):
            x = rng.random((3, 2))
            starts.append(len(rows)); counts.append(3); labels.append(int(np.argmax(x[:, 1]))); rows.extend(x.tolist())
        d = tg.Dataset(feats, "g1-test", np.asarray(rows), np.asarray(starts), np.asarray(counts), np.asarray(labels),
                       np.ones(len(labels)), ["app"] * len(labels))
        w, _ = tg.train(d, 1e-3, 200, 0.05, tg.bounds_for(feats, {"b": (-math.inf, 0.5), "a": (1.0, 2.0)}))
        self.assertLessEqual(w[1], 0.5 + 1e-12)  # "b" alone decides the label, so unbounded it would grow well past this
        self.assertTrue(1.0 <= w[0] <= 2.0)


if __name__ == "__main__":
    unittest.main()
