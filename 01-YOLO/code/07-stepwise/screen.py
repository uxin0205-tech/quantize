"""Greedy selection with independent test data kept out of the decision function."""

import gc
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from adaptive.data import CrossDomain
from adaptive.dev import Features
from final06.protocol import BASE, RUN, read, sha, write
from final06.s16_study import reduced
from study27.baseball import locations

from .calibration import LocalBank, register
from .design import (
    ALPHA,
    BITS,
    COLUMNS,
    GROUPS,
    OUT,
    TRACKS,
    VIEWS,
    Z,
    decision,
    physical,
    rank,
    replace,
)


def path(view, key):
    return OUT / view / (key + ".json")


class SharedFeatures(Features):
    """Cache the integer pyramid only when trunk, view and input object are identical."""

    def attach(self, net, key, cache):
        super().attach(net, key, cache)
        if cache and not self.levels:
            self.used = 1
            self.budget = 3200 * (1 << 20)


class Screen:
    def __init__(self):
        self.protocol = register()
        bank = read(OUT / "calibration.json")
        if bank["design"] != self.protocol or set(bank["models"]) != set(BITS) - {"w8"}:
            raise ValueError("Incomplete integer bank")
        self.index = bank["models"]
        self.bank = LocalBank()
        self.data = None
        self.reference = read(RUN / "s16/dev" / (BASE + ".json"))
        self.identity = {
            "design": self.protocol,
            "bank": sha(OUT / "calibration.json"),
            "screen": sha(Path(__file__)),
        }
        write(OUT / "screen.json", self.identity)

    def measure(self, key, view, engine, cap):
        f = path(view, key)
        model = physical(key)
        hashes = {m: self.bank.info(m)["sha256"] for m in model.split("_")}
        for m in key.split("_"):
            if m != "w8" and hashes["v" + m] != self.index[m]["digest"]:
                raise ValueError(f"Calibration changed: {m}")
        if f.is_file():
            row = read(f)
        else:
            if self.data is None:
                self.data = CrossDomain()
                if self.data.data != self.reference["data"]:
                    raise ValueError("Changed development set")
            with TemporaryDirectory(dir=OUT) as tmp:
                net, record, meta = reduced(self.bank, model, Path(tmp))
                engine.attach(net, tuple(model.split("_")[:2]), cap)
                try:
                    result = self.data.score(engine, Path(tmp))
                finally:
                    engine.net = None
                    # reduced() creates a bound hybrid method that otherwise holds a GPU reference.
                    del net.head
                    del net
                row = {
                    "identity": self.identity,
                    "experiment": key,
                    "view": view,
                    "data": self.data.data,
                    "one_class": meta,
                    **record,
                    **result,
                }
            if key == BASE and view == "dev":
                if meta["sha256"] != self.reference["one_class"]["sha256"] or any(
                    abs(v - self.reference["metrics"][k]) > 1e-7
                    for k, v in row["metrics"].items()
                ):
                    raise ValueError(
                        ("Did not reproduce all W8 development scores", row["metrics"])
                    )
            write(f, row)
            print(
                view,
                key,
                "person / ball / MLB F1",
                *(
                    round(row["metrics"][k], 4)
                    for k in ("person_AP", "ball_AP", "mlb_F1")
                ),
                flush=True,
            )
        if (
            row["identity"] != self.identity
            or row["bank_hashes"] != hashes
            or row["key"] != model
            or row["view"] != view
            or row["experiment"] != key
            or row["data"] != self.reference["data"]
            or set(row["metrics"]) != set(COLUMNS)
            or row["one_class"]["removed_parameters"] != 60909
            or not all(
                math.isfinite(x) and 0 <= x <= 100 for x in row["metrics"].values()
            )
        ):
            raise ValueError(("Invalid measured result", key))
        return row

    def step(self, track, i, start, methods):
        keys = [replace(start, i, m) for m in methods]
        if start.split("_")[i:] != ["w8"] * (4 - i):
            raise ValueError("Unvisited regions must remain W8")
        print("begin", track, Z[i], start, len(keys), flush=True)
        results = {}
        for view in VIEWS:
            engine = SharedFeatures(view == "mirror")
            for key in dict.fromkeys([BASE, start, *keys]):
                item = self.measure(key, view, engine, i >= 2 and key != BASE)
                results.setdefault(key, {})[view] = item
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        rows = []
        for k in [start, *keys]:
            a, b = (results[k][v] for v in VIEWS)
            if (
                a["one_class"] != b["one_class"]
                or a["payload_sha256"] != b["payload_sha256"]
            ):
                raise ValueError("Two views used different weights")
            scores = {}
            for v in VIEWS:
                metrics = results[k][v]["metrics"]
                if i >= 2:
                    fixed = [c for c in COLUMNS if (c == "person_AP") == (i == 3)]
                    if any(
                        metrics[c] != results[start][v]["metrics"][c] for c in fixed
                    ):
                        raise ValueError(("Other branch changed", k, v))
                scores[v] = decision(metrics, i, results[BASE][v]["metrics"])
            method = k.split("_")[i]
            rows.append(
                {
                    "method": method,
                    "key": k,
                    "bits": BITS[method],
                    "model_bytes": a["one_class"]["model_bytes"],
                    "payload": a["one_class"]["sha256"],
                    "raw": {v: sha(path(v, k)) for v in VIEWS},
                    **scores,
                    "score": ALPHA * scores["dev"] + (1 - ALPHA) * scores["mirror"],
                }
            )
        candidates = sorted(rows[1:], key=rank)
        best = candidates[0]
        out = {
            "track": track,
            "stage": i + 1,
            "zone": Z[i],
            "start": start,
            "control": rows[0],
            "ranking": candidates,
            "winner": best["key"],
            "identity": self.identity,
        }
        write(OUT / "decisions" / f"{track}-{i + 1}.json", out)
        print("FROZEN", track, Z[i], best["key"], best["score"], flush=True)
        return out

    @torch.inference_mode()
    def run(self):
        finals = {}
        for track, widths in TRACKS.items():
            current = BASE
            stages = []
            for i in range(4):
                methods = (
                    GROUPS[widths[i]] if widths else [m for m in BITS if m != "w8"]
                )
                out = self.step(track, i, current, methods)
                current = out["winner"]
                stages.append(sha(OUT / "decisions" / f"{track}-{i + 1}.json"))
            finals[track] = {"selected": current, "stages": stages}
        write(OUT / "locked.json", {"identity": self.identity, "finals": finals})
        print("Completed all development comparisons", finals, flush=True)


if __name__ == "__main__":
    with locations():
        Screen().run()
