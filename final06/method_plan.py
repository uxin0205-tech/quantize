"""Fixed follow-up of group 06. No decisions are made using the official AP."""

from .method_sweep import LAB, M0, MTRAIN, YCOMPACT, M, Y, change
from .protocol import RUN, read
from .worklist import Job

SYSTEM = RUN / "system"
YNECK = {"yn" + m: change(YCOMPACT, 1, m) for m in ("w4", "lsq4", "sd4", "lssd4", "f4")}
YLOCAL = {"ygate": "gate-box", "yequal": "equal-box", "yroll": "rolled-box"}
YPROFILES = (*YLOCAL, "yfour", "ylut", *YNECK)
MCONTROLS = {
    "msd4": "sd4_sd4_sd4_w8",
    "mlssd4": "lssd4_lssd4_lssd4_w8",
    "mscan": "t4_sd4_t4_w8",
    "mscanls": "t4_lssd4_t4_w8",
    "mstart": MTRAIN,
    "mlut": M0,
}
MFITS = {"mvector": "vector", "mspatial": "spatial", "mroll": "rolled"}
MPROFILES = (*MCONTROLS, "mchoice", *MFITS)
INTEGRATED = (
    ("ylut", "mlut"),
    ("ygate", "mstart"),
    ("ygate", "mvector"),
    ("ygate", "mspatial"),
    ("yfour", "mchoice"),
)
CONTROLS = (
    "compact-w6467",
    "compact-uniform4",
    "compact-lsq4",
    "compact-table4",
    "compact-feature4",
    "compact-bit-combined",
)
PAIRS = [
    ("ynlsq4-w6467", "ynw4-w6467"),
    ("ynlssd4-w6467", "ynsd4-w6467"),
    ("compact-w6467", "ynlsq4-w6467"),
    ("compact-w6467", "ynsd4-w6467"),
    ("ygate-w6467", "compact-w6467"),
    ("ygate-w6467", "yequal-w6467"),
    ("ygate-w6467", "yroll-w6467"),
    ("compact-mlssd4", "compact-msd4"),
    ("compact-mscanls", "compact-mscan"),
    ("compact-mscan", "compact-table4"),
    ("compact-msd4", "compact-lsq4"),
    ("compact-mvector", "compact-mstart"),
    ("compact-mspatial", "compact-mvector"),
    ("compact-mspatial", "compact-mroll"),
    ("ylut-mlut", "compact-table4"),
    ("ygate-mvector", "compact-mvector"),
    ("ygate-mspatial", "compact-mspatial"),
    ("yfour-mchoice", "yfour-w6467"),
]


def config(name):
    if name in YNECK:
        return YNECK[name]
    if name in YLOCAL:
        return read(Y / "local.json")["methods"][YLOCAL[name]]
    if name == "yfour":
        return read(Y / "sweep.json")["mixed"]
    if name == "ylut":
        return YCOMPACT
    if name in MCONTROLS:
        return MCONTROLS[name]
    if name in MFITS:
        return read(M / "fit" / (MFITS[name] + ".json"))["key"]
    if name == "mchoice":
        sweep = read(M / "sweep.json")
        # One distinct nomination, in addition to all planned and historical controls.
        banned = (
            set(MCONTROLS.values())
            | {"_".join([m] * 3 + ["w8"]) for m in ("w4", "lsq4", "t4", "f4", "w8")}
            | {"t4_m4_t4_w8"}
        )
        rows = sweep["results"]
        return min(
            set(rows) - banned,
            key=lambda k: (-rows[k]["metrics"]["AP"], rows[k]["model_bytes"], k),
        )
    raise ValueError(name)


def plan():
    jobs = []

    def add(tag, name, cmd, path, after=(), mem=0):
        seen = {j.name for j in jobs}
        if name in seen or set(after) - seen:
            raise ValueError((name, after))
        jobs.append(Job(tag, name, "final06." + cmd, (path,), mem, tuple(after)))

    def package(tag, profile, after):
        add(
            tag,
            "pack-" + profile,
            "method_package pack " + profile,
            LAB / "models" / profile / "model.json",
            after,
            6400,
        )

    def score(det, pose):
        name = det + "-" + pose
        after = []
        if det in YPROFILES:
            after.append("crops-" + det)
        if pose in MPROFILES:
            after.append("pack-" + pose)
        add(
            "m04",
            "score-" + name,
            f"method_package score {det} {pose}",
            SYSTEM / "scores" / name / "proof.json",
            after,
            5600,
        )

    add("s16", "s16-sweep", "method_sweep s16", Y / "sweep.json", mem=12000)
    add("s16", "s16-fit", "method_fit person", Y / "fit.json", mem=11500)
    add("s16", "s16-local", "method_local", Y / "local.json", ["s16-fit"], 11500)
    add("s16", "s16-tables", "method_tables s16", Y / "tables.json", mem=10500)
    add(
        "s16",
        "s16-formal",
        "method_package bbat",
        Y / "bbat.json",
        ["s16-sweep"],
        12000,
    )
    # The detector phase has no dependency on the M04 alternatives.
    for name in YPROFILES:
        after = ["s16-local"] if name in YLOCAL else ["s16-sweep"]
        package("s16", name, after)
        add(
            "s16",
            "detect-" + name,
            "method_package detect " + name,
            SYSTEM / "detections" / name / "proof.json",
            ["pack-" + name],
            7800,
        )
        add(
            "m04",
            "crops-" + name,
            "method_package crops " + name,
            SYSTEM / "crops" / name / "proof.json",
            ["detect-" + name],
        )
        if name != "ylut":
            score(name, "w6467")

    add("m04", "m04-sweep", "method_sweep m04", M / "sweep.json", mem=10500)
    add("m04", "m04-tables", "method_tables m04", M / "tables.json", mem=10500)
    for name in MPROFILES:
        if name in MFITS:
            mode = MFITS[name]
            add(
                "m04",
                "fit-" + mode,
                "method_fit " + mode,
                M / "fit" / (mode + ".json"),
                mem=19000,
            )
            deps = ["fit-" + mode]
        else:
            deps = ["m04-sweep"] if name == "mchoice" else []
        package("m04", name, deps)
        if name != "mlut":
            score("compact", name)
    for d, m in INTEGRATED:
        score(d, m)
    add("system", "paired", "method_results paired", LAB / "paired.json")
    return jobs
