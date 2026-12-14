"""Offline tests. All generated examples are synthetic and excluded from the report."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import torch

from scripts.retrain_lm import Study, Pause, read, ROOT
from src.language_model import CausalLM
from src.torch_backend import model_factory
from scripts.run_language import sha


class ReproductionTests(unittest.TestCase):
    def test_fashion_split_and_code(self):
        parent = ROOT / "results/fashion_stage2_confirm"
        identity = read(parent / "manifest.json")["data_identity"]
        split = read(parent / "split_indices.json")
        digest = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, identity["split_hash"])
        self.assertEqual((len(split["train"]), len(split["val"])), (50000, 10000))
        self.assertEqual(set(split["train"] + split["val"]), set(range(60000)))
        for path, expected in read(ROOT / "configs/fashion_provenance.json")["source_sha256"].items():
            self.assertEqual(sha(ROOT / path), expected)

    def test_parameters(self):
        self.assertEqual(sum(p.numel() for p in model_factory().parameters()), 105866)
        for name, count in (("small", 1858304), ("large", 5289472)):
            cfg = read(ROOT / f"configs/lm_{name}.json")["training"]
            self.assertEqual(sum(p.numel() for p in CausalLM(**cfg["model"]).parameters()), count)

    def test_small_and_large_resume(self):
        torch.set_num_threads(1)
        for size in ("small", "large"):
            with self.subTest(size=size), TemporaryDirectory() as tmp:
                root = Path(tmp)
                for part in ("train", "val"):
                    np.random.default_rng(16).integers(0, 32, 257, dtype=np.uint16).tofile(root / f"{part}.bin")
                dm = dict(vocab_size=32, artifacts_sha256={f"{p}.bin":sha(root / f"{p}.bin") for p in ("train","val")})
                plan = read(ROOT / f"configs/lm_{size}.json")
                cfg = plan["training"]
                cfg.update(model=dict(width=16, heads=2, context=8, layers=1), steps=4, seeds=[3],
                           eval_blocks=2, eval_every=2, checkpoint_every=2, warmup_steps=1)
                for method in cfg["methods"]:
                    if size == "large" and method["kind"] == "ademamix":
                        method["mix_warmup_steps"] = 4
                    plan["search_grid"][method["name"]] = [.001]
                plan.update(confirmation_seeds=[5], full_validation_steps=[4,6,8])
                study = Study(plan, root, root, dm, "cpu", None)
                rates = study.search()
                study.remaining = 5
                with self.assertRaises(Pause):
                    study.confirm(rates)
                study.remaining = 19
                rows = study.confirm(rates)
                self.assertEqual(study.remaining, 0)
                self.assertEqual(len(rows), 9)
                self.assertTrue(all(r["status"] == "complete" for r in rows))
                self.assertEqual(rows, study.confirm(rates))
