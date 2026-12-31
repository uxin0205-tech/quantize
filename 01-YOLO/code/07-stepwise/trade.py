"""Predeclare cost constraints and rank by delivered bytes. Development scores only."""

VIEWS = ("dev", "mirror")
FREE = "free"
PREFIX_LIMITS = (0.5, 1.0, 2.0, 3.0)
COST_LIMITS = ((2, 3), (3, 4))
SLACK = 0.1
SYSTEM_AP = 70.941
POSE_LIMITS = (0.25, 0.50, 0.75, 1.0)
TASK_LIMITS = (0.5, 1.0, 1.5, 2.0, 3.0)
REFERENCE_LIMIT = (0.5, 1.5)


def criterion():
    return {
        "trunk": "backbone 4..7 winners and cheapest within 0.10, neck 3..6 top two plus T and best uniform-grid family, include existing neck screens",
        "backbone_slack": SLACK,
        "prefix_and_final_limits": PREFIX_LIMITS,
        "cost_limits": COST_LIMITS,
        "heads": "at 3..7 use winner, T or runner-up, plus W8, Aware, Quad and fixed-track winners",
        "primary": "smallest QMS at worst weighted positive dev loss <= 1.0 point",
        "worst": "max over eight metrics of 0.65*positive dev drop + 0.35*positive mirror drop",
        "system_reference": SYSTEM_AP,
        "pose_limits": POSE_LIMITS,
        "task_limits": TASK_LIMITS,
        "deployment_example": REFERENCE_LIMIT,
        "use": "lock development results first, separately compare formal operating points without retuning any weights",
    }


def evaluate(metrics, baseline):
    """A gain in one task or view cannot cancel a shortfall in another."""
    levels = {}
    for v in VIEWS:
        if set(metrics[v]) != set(baseline[v]) or len(metrics[v]) != 8:
            raise ValueError("Need all eight metrics")
        levels[v] = {k: max(0.0, r - metrics[v][k]) for k, r in baseline[v].items()}
    risk = {
        k: 0.65 * levels["dev"][k] + 0.35 * levels["mirror"][k] for k in levels["dev"]
    }
    k = max(risk, key=risk.get)
    score = sum(
        a * (sum(levels[v].values()) / 8 + 0.35 * max(levels[v].values()))
        for a, v in zip((0.65, 0.35), VIEWS, strict=True)
    )
    return {"peak": risk[k], "weak": k, "score": score}


def order(r):
    return r["bytes"], r["peak"], r["score"], r["key"]


def frontier(rows):
    """Strict frontier in bytes and worst drop, resolving equal coordinates deterministically."""
    best = float("inf")
    kept = []
    for r in sorted(rows, key=order):
        if r["peak"] < best:
            kept.append(r["key"])
            best = r["peak"]
    return kept


def select(rows, full_bytes=None):
    points = []
    for limit in PREFIX_LIMITS:
        valid = [r for r in rows if r["peak"] <= limit]
        key = min(valid, key=order)["key"] if valid else None
        points.append(
            {
                "id": "risk" + str(int(10 * limit)),
                "peak": limit,
                "key": key,
                "feasible": len(valid),
            }
        )
    if full_bytes:
        for a, b in COST_LIMITS:
            limit = (full_bytes * a) // b
            valid = [r for r in rows if r["bytes"] <= limit]
            winner = (
                min(valid, key=lambda r: (r["peak"], r["bytes"], r["score"], r["key"]))
                if valid
                else None
            )
            points.append(
                {
                    "id": f"size{a}{b}",
                    "bytes": limit,
                    "key": winner["key"] if winner else None,
                    "feasible": len(valid),
                }
            )
    return points


def candidates(steps, sizes):
    first, neck, people, sport = steps[FREE]

    def bucket(step, b):
        return [r for r in step["ranking"] if r["bits"] == b]

    backbones = set()
    for b in range(4, 8):
        options = bucket(first, b)
        near = [r for r in options if r["score"] <= options[0]["score"] + SLACK]
        lean = min(
            near, key=lambda x: (sizes[x["key"]]["bytes"], x["score"], x["method"])
        )
        backbones.update((options[0]["method"], lean["method"]))
    joints = set()
    for b in range(3, 7):
        group = bucket(neck, b)
        joint = [r["method"] for r in group]
        linear = next(n for n in joint if n[0] in "wgfjhp")
        joints.update([*joint[:2], "t" + str(b), linear])
    trunks = {u + "_" + v + "_w8_w8" for u in backbones for v in joints}
    for seq in steps.values():
        trunks.update(r["key"] for r in seq[1]["ranking"] if r["bits"] >= 3)
    ends = []
    for i, step in enumerate((people, sport), 2):
        heads = {"aware", "quad", "w8"}
        for b in range(3, 8):
            group = bucket(step, b)
            top, t = group[0]["method"], "t" + str(b)
            heads.update([top, t if top != t else group[1]["method"]])
        heads.update(seq[i]["winner"].split("_")[i] for seq in steps.values())
        ends.append(sorted(heads))
    return {
        "backbones": sorted(backbones),
        "neck": sorted(joints),
        "trunks": sorted(trunks),
        "heads": ends,
        "forced": [steps[t][1]["winner"] for t in ("balanced", "compact")],
        "routes": [seq[3]["winner"] for seq in steps.values()],
    }


def axes(layout, trunks):
    choices = select(trunks)
    start = sorted({r["key"] for r in choices if r["key"]} | set(layout["forced"]))
    plans = []
    for k in start:
        # Measure both independent outputs on the same inputs. Equal-length
        # lists are unnecessary. Measurements of repeated arms must agree.
        p, q = layout["heads"]
        a = k.split("_")[:2]
        pairs = [
            "_".join([*a, p[i % len(p)], q[i % len(q)]])
            for i in range(max(len(p), len(q)))
        ]
        plans.append({"prefix": k, "pairs": pairs})
    return {"constraints": choices, "selected": plans}


def sources(layout, chosen):
    """The first arm contributes person_AP only. The other supplies all seven sports metrics."""
    pairs = {}
    for plan in chosen["selected"]:
        p, q = layout["heads"]
        keys = plan["pairs"]
        a = plan["prefix"].split("_")[:2]
        for i, m in enumerate(p):
            for j, n in enumerate(q):
                pairs["_".join([*a, m, n])] = [keys[i], keys[j]]
    for k in layout["routes"]:
        pairs.setdefault(k, [k, k])
    return pairs


def combine(a, b):
    return {v: {**b[v], "person_AP": a[v]["person_AP"]} for v in VIEWS}


def operating_points(results, labels):
    """Exploratory holdout comparisons, never used for calibration or shortlist formation."""
    base = results["w8"]
    rows = []
    # Compare actual deployments, including prior benchmarks and controls.
    # A smaller model must also pass the sport/person limits.
    for tag, r in results.items():
        if r["mode"] != "original":
            continue
        loss = {k: max(0, base[k] - r[k]) for k in labels}
        k = max(loss, key=loss.get)
        rows.append(
            dict(
                tag=tag,
                bytes=r["bytes"],
                peak=loss[k],
                weak=k,
                pose_drop=SYSTEM_AP - r["pose_AP"],
                pose_AP=r["pose_AP"],
            )
        )
    rows.sort(key=lambda x: (x["bytes"], x["peak"], x["pose_drop"], x["tag"]))
    for r in rows:
        r["efficient"] = not any(
            all(q[k] <= r[k] for k in ("bytes", "peak", "pose_drop"))
            and any(q[k] < r[k] for k in ("bytes", "peak", "pose_drop"))
            for q in rows
        )
    picks = []
    for pose in POSE_LIMITS:
        for task in TASK_LIMITS:
            feasible = [r for r in rows if r["peak"] <= task and r["pose_drop"] <= pose]
            if feasible and not feasible[0]["efficient"]:
                raise ValueError("A smaller or more capable deployment is available")
            picks.append(
                dict(
                    pose=pose,
                    task=task,
                    tag=feasible[0]["tag"] if feasible else None,
                    feasible=len(feasible),
                )
            )
    return {
        "rows": rows,
        "picks": picks,
        "target": next(r for r in picks if (r["pose"], r["task"]) == REFERENCE_LIMIT),
    }
