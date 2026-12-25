"""Independent numerical controls, runnable without CUDA."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import torch

from .b1 import chosen, dense, patch, person_rows
from .competition import terms
from .protocol import BASE, original
from .queue import reason
from .trim import trim
from .worklist import plan


class Calibration(TestCase):
    def test_rival_gradient(self):
        target = torch.ones(2, 17, 48)
        target[:, :, 0] = 8
        student = target.clone()
        student[:, ::2, 47] = 9
        student[:, 1::2, 1] = 9
        student.requires_grad_(True)
        score = torch.ones(2, 17)
        gap, emphasis = terms(student, target, score)
        self.assertGreater(float(emphasis[0, 0]), float(emphasis[0, 1]))
        self.assertAlmostEqual(float(emphasis.mean()), 1, places=5)
        (gap * emphasis).mean().backward()
        self.assertGreater(student.grad[0, 0, 47], 0)
        self.assertLess(student.grad[0, 0, 0], 0)
        self.assertEqual(student.grad[0, 0, 1], 0)
        same, _ = terms(target, target, score)
        self.assertEqual(same.sum(), 0)
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_thresholds_and_ties(self):
        boxes = torch.arange(304, dtype=torch.int16)[:, None].expand(304, 4)[None]
        score = torch.full((1, 304, 1), 8192, dtype=torch.int16)
        score[0, 12] = 8193
        score[0, 91] = 8191
        result = person_rows(boxes, score)
        self.assertEqual(result.shape, (1, 303, 6))
        self.assertEqual(
            result[0, :, 0].tolist(),
            [12] + [k for k in range(304) if k not in (12, 91)],
        )
        self.assertEqual(person_rows(boxes, score * 0).shape, (1, 0, 6))
        scores = torch.tensor(
            [[[9012, 4916], [9011, 4915], [0, 0], [0, 0]]], dtype=torch.int16
        )
        self.assertEqual(
            [v.tolist() for v in chosen(scores)], [[9012, 4916], [0, 1], [0, 0]]
        )

    def test_borders(self):
        class Stub:
            def cv(self, key, x):
                return (
                    torch.nn.functional.pad(x, (0, 0, 1, 1, 1, 1))
                    .unfold(1, 3, 1)
                    .unfold(2, 3, 1)
                    .sum((-1, -2))
                    + 7
                )

            def linear(self, key, x):
                return x * 7

        z = torch.arange(8 * 9, dtype=torch.int64).reshape(1, 8, 9, 1)
        loc = torch.tensor([0, 1, 8, 9, 15, 21, 63, 71])
        expected = dense(Stub(), z, "p", "k").flatten(1, 2)[0, loc]
        actual = patch(Stub(), z, "p", "k", loc, lambda a, b: (a % b, a // b))
        self.assertTrue(torch.equal(actual, expected))

    def test_packed_rows(self):
        with TemporaryDirectory() as d:
            for name in (BASE, "p6_t4_t6_z1fp", "t7_t4_t7_p7", "t6_n6_l5_j6"):
                src = original("s16") / "packed" / name
                dest = Path(d) / name
                record = trim(src, dest)
                self.assertEqual(record["removed_parameters"], 60909)
                self.assertGreater(record["removed_payload_bytes"], 0)

    def test_workflow(self):
        jobs = plan()
        self.assertEqual([j.tag for j in jobs], sorted(j.tag for j in jobs))
        self.assertFalse(any(not j.outputs and "verify" not in j.cmd for j in jobs))
        self.assertEqual(
            len({o for j in jobs for o in j.outputs}), sum(len(j.outputs) for j in jobs)
        )
        job = next(j for j in jobs if j.name == "m04-fit-vector")
        gpu = {
            "used_MiB": 3000,
            "free_MiB": 29000,
            "disk_GiB": 160,
            "temperature_C": 55,
            "load_pct": 72,
        }
        self.assertTrue(reason(job, gpu, [job.cmd]))
        self.assertTrue(reason(job, dict(gpu, free_MiB=512), []))
        self.assertFalse(reason(job, gpu, []))
        self.assertTrue(reason(next(j for j in jobs if j.quiet), gpu, []))


if __name__ == "__main__":
    main()
