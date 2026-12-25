"""Fixed workflow. A job can only invoke a checked-in Python module or a release verifier."""

from dataclasses import dataclass
from pathlib import Path

from .protocol import OLD, PUB, ROOT, RUN, original, read

DOC = ROOT / "docs"
M = original("m04")
S = original("s16")
M04 = RUN / "m04/study"
S16 = RUN / "s16"


@dataclass(frozen=True)
class Job:
    tag: str
    name: str
    cmd: str
    outputs: tuple[Path, ...]
    mem: int = 0
    after: tuple[str, ...] = ()
    quiet: bool = False

    def ready(self):
        return bool(self.outputs) and all(
            p.is_file() and p.stat().st_size > 0 for p in self.outputs
        )


def plan():
    jobs = []

    def add(name, cmd, outputs, mem=0, after=(), quiet=False):
        if isinstance(outputs, Path):
            outputs = (outputs,)
        prev = {j.name for j in jobs}
        if name in prev or set(after) - prev:
            raise ValueError((name, set(after) - prev))
        if not cmd.startswith(("adaptive.", "final06.", "release_adaptive/", "runs/")):
            raise ValueError(cmd)
        jobs.append(Job(tag, name, cmd, tuple(outputs), mem, tuple(after), quiet))

    tag = "m04"
    add("m04-screen", "final06.m04_study nominate", M04 / "start.json", 3500)
    variants = ("vector", "plain", "spatial", "rolled")
    trained = []
    for mode in variants:
        name = "m04-fit-" + mode
        add(
            name,
            "final06.m04_study " + mode,
            M04 / "training" / (mode + ".json"),
            7100,
            ["m04-screen"],
        )
        trained.append(name)
    add("m04-select", "final06.m04_study decide", M04 / "decision.json", 4000, trained)
    add(
        "m04-assemble",
        "final06.pose_bundle build",
        M04 / "runtime/SHA256SUMS",
        3400,
        ["m04-select"],
    )
    add(
        "m04-machine",
        "runs/final06/m04/study/runtime/stream_infer.py --verify-all --machine --report runs/final06/m04/study/machine.json",
        M04 / "machine.json",
        3500,
        ["m04-assemble"],
    )
    add(
        "m04-publish",
        "final06.pose_bundle publish",
        [M04 / "published.json", PUB / "06-m04-qat.zip"],
        0,
        ["m04-machine"],
    )
    add("m04-video", "final06.pose_video", M04 / "video.json", 3600, ["m04-publish"])

    audits = []
    for profile in ("spatial", "plain", "vector", "rolled", "parent", "previous"):
        name = "m04-coco-" + profile
        add(
            name,
            "final06.pose_formal " + profile,
            M04 / "evidence" / (profile + ".json"),
            4600,
            ["m04-publish"],
        )
        audits.append(name)
    add("m04-paired", "final06.pose_formal compare", M04 / "paired.json", 0, audits)

    # Complete prior experiments, including any inherited workers that lose their terminal.
    legacy(add)
    tag = "s16"
    add(
        "s16-screen",
        "final06.s16_study screen",
        S16 / "screen.json",
        6000,
        ["m04-publish"],
    )
    sessions = []
    for mode in ("uniform", "boundary", "occupancy", "rolled"):
        name = "s16-fit-" + mode
        add(
            name,
            "final06.s16_study " + mode,
            S16 / "training" / (mode + ".json"),
            9000,
            ["s16-screen"],
        )
        sessions.append(name)
    add("s16-select", "final06.s16_study decide", S16 / "decision.json", 6000, sessions)
    add(
        "s16-formal",
        "final06.s16_study formal",
        S16 / "formal.json",
        5500,
        ["s16-select"],
    )
    add("s16-trim", "final06.person build", S16 / "reduction.json", 0, ["s16-select"])
    add(
        "s16-equivalence",
        "final06.person verify",
        S16 / "equivalence.json",
        5000,
        ["s16-trim"],
    )
    s16_legacy(add)
    add(
        "s16-assemble",
        "final06.person_bundle build",
        S16 / "runtime/SHA256SUMS",
        4000,
        ["s16-equivalence", "s16-stream-publish"],
    )
    add(
        "s16-machine",
        "runs/final06/s16/runtime/stream_infer.py --verify-all --machine --report runs/final06/s16/machine.json",
        S16 / "machine.json",
        5000,
        ["s16-assemble"],
    )
    add(
        "s16-publish",
        "final06.person_bundle publish",
        [S16 / "published.json", PUB / "06-s16.zip"],
        5000,
        ["s16-machine"],
    )
    add("s16-video", "final06.person_video", S16 / "video.json", 5000, ["s16-publish"])
    tag = "system"
    add(
        "pipeline",
        "final06.pipeline",
        RUN / "pipeline.json",
        4000,
        ["s16-video", "m04-video"],
    )
    add(
        "summary",
        "final06.report",
        RUN / "results.md",
        0,
        ["pipeline", "s16-formal", "m04-paired"],
    )
    return jobs


def legacy(add):
    # Re-read each frozen roster rather than assuming an expected number of COCO scores.
    demand = {
        "main": ("formal m04 --batch 5", ""),
        "combined": ("combined_study formal --batch 3", "combined"),
    }
    for study, batch in [
        ("six", 5),
        ("routing", 5),
        ("levels", 3),
        ("switch", 5),
        ("scale6", 4),
    ]:
        demand[study] = (f"formal_checkpoint {study} --batch {batch}", study)
    for name, (cmd, sub) in demand.items():
        folder = M / sub
        keys = read(folder / "locked.json")["formal_keys"]
        add(
            "coco-" + name,
            "adaptive." + cmd,
            [folder / "formal" / k / "coco/scores.json" for k in keys],
            4800,
        )
    for part in ("low", "extension", "combined", "routing", "levels", "switch", "six"):
        folder = {"low": "low_transfer", "extension": "extension"}.get(
            part, part + "/transfer"
        )
        splits = ("video", "val", "test")
        add(
            "transfer-" + part,
            f"adaptive.{part}_transfer video val test",
            [M / folder / k / "results.json" for k in splits],
            6500,
        )
    for name, sub in [
        ("m04", ""),
        ("two", "two_bit"),
        ("scale6", "scale6"),
        ("mirror", "mirror"),
        ("combined", "combined"),
        ("routing", "routing"),
        ("levels", "levels"),
        ("switch", "switch"),
        ("six", "six"),
    ]:
        add("paired-" + name, f"adaptive.{name}_paired", M / sub / "paired.json")
    strict = []
    for name in (
        "w6467",
        "w6467_feature",
        "w5447_both",
        "w3338",
        "w5447",
        "w8",
        "w4447",
        "pair2228",
        "half2228",
        "large3338",
        "switch2228",
        "w2338",
    ):
        add(
            "strict-coco-" + name,
            "adaptive.stream_coco run " + name,
            M / "stream/coco" / name / "proof.json",
            4500,
        )
        strict.append("strict-coco-" + name)
    add(
        "strict-coco-report",
        "adaptive.stream_coco report",
        DOC / "m04-stream-coco.json",
        0,
        strict,
    )
    for name, sub, module in [
        ("inputs", "activation", "act_bench"),
        ("resident", "resident", "resident_measure m04 bench"),
        ("two", "two_bit", "two_measure bench"),
        ("scale6", "scale6", "scale6_measure bench"),
        ("narrow", "narrow", "narrow_bench"),
        ("twin", "twin", "twin_measure bench"),
        ("combined", "combined", "combined_bench"),
        ("routing", "routing", "routing_measure bench"),
        ("levels", "levels", "levels_measure bench"),
        ("switch", "switch", "switch_measure bench"),
        ("six", "six", "six_measure bench"),
        ("strict", "strict", "strict_audit m04 bench"),
        ("oriented", "mirror/stream", "oriented_measure bench"),
    ]:
        add(
            "bench-" + name,
            "adaptive." + module,
            M / sub / "benchmark.json",
            5500,
            quiet=True,
        )
    add(
        "bench-graph",
        "adaptive.graph_measure m04 bench",
        M / "strict/graph/timing.json",
        6000,
        quiet=True,
    )
    add("bench-unpack", "adaptive.stream_report m04 --bench", M / "stream/timing.json")
    add("bench-5mb", "adaptive.five_mb bench", DOC / "m04-directory-timing.json")
    for module, file in [
        ("report m04", "adaptive-results.json"),
        ("act_report", "activation-results.json"),
        ("resident_report m04", "resident.json"),
        ("two_report", "two-bit-results.json"),
        ("scale6_report", "scale6-results.json"),
        ("twin_report", "twin-results.json"),
        ("narrow_report", "narrow-results.json"),
        ("low_report", "low-transfer.json"),
        ("extension_report", "extension-transfer.json"),
        ("combined_report", "combined-results.json"),
        ("routing_report", "routing-cross-transfer.json"),
        ("levels_report", "levels-cross-transfer.json"),
        ("switch_report", "switch-cross-transfer.json"),
        ("six_report", "six-cross-transfer.json"),
        ("integer_report m04", "integer.json"),
        ("graph_report m04", "graph.json"),
        ("stream_report m04", "stream.json"),
        ("mirror_report", "mirror-results.json"),
        ("oriented_report", "mirror-device.json"),
        ("six_atlas", "atlas.html"),
        ("deployment_report", "deployment.html"),
    ]:
        after = (
            ["report-two_report", "report-scale6_report"]
            if module == "low_report"
            else []
        )
        add(
            "report-" + module.split()[0],
            "adaptive." + module,
            DOC / ("m04-" + file),
            after=after,
        )


def s16_legacy(add):
    # Each published artifact is a dependency only for the jobs that actually use it.
    def job(label, cmd, output, mem=0, after=(), quiet=False):
        add("s16-" + label, cmd, output, mem, ["s16-" + a for a in after], quiet)

    cases = ("w8", "balanced", "compact", "research")
    job(
        "entropy",
        "adaptive.ans_fit s16",
        [S / "ans" / n / "scores.json" for n in cases],
    )
    job("ans", "adaptive.ans_package s16", OLD / "s16-ans/SHA256SUMS", 0, ["entropy"])
    job("ans-report", "adaptive.ans_report s16", DOC / "s16-storage.json", 0, ["ans"])
    job("ans-check", "release_adaptive/s16-ans/ans_verify.py", [], 4300, ["ans"])
    job("precision", "adaptive.precision s16", S / "precision.json", 4600)
    job(
        "resident",
        "adaptive.resident_build s16 stage",
        S / "resident/runtime/SHA256SUMS",
        0,
        ["ans-check"],
    )
    job(
        "resident-check",
        "runs/s16/adaptive/resident/runtime/ans_verify.py",
        [],
        4300,
        ["resident"],
    )
    job(
        "resident-audit",
        "adaptive.resident_measure s16 audit",
        S / "resident/verified.json",
        5600,
        ["resident-check"],
    )
    job(
        "resident-publish",
        "adaptive.resident_build s16 publish",
        OLD / "s16-resident/SHA256SUMS",
        0,
        ["resident-audit"],
    )
    job(
        "strict-audit",
        "adaptive.strict_audit s16 audit",
        S / "strict/verified.json",
        5700,
        ["resident-publish"],
    )
    job(
        "strict-publish",
        "adaptive.strict_source s16 publish",
        OLD / "s16-strict/SHA256SUMS",
        0,
        ["strict-audit"],
    )
    job(
        "strict-check",
        "release_adaptive/s16-strict/ans_verify.py",
        [],
        4600,
        ["strict-publish"],
    )
    job(
        "independent",
        "release_adaptive/s16-strict/strict_check.py --out runs/s16/adaptive/strict/independent.json",
        S / "strict/independent.json",
        5800,
        ["strict-check"],
    )
    job(
        "graph",
        "adaptive.graph_measure s16 verify",
        S / "strict/graph/checks.json",
        5800,
        ["strict-publish"],
    )
    job(
        "stream",
        "adaptive.stream_fit s16",
        [S / "stream" / n / "score.json" for n in cases],
        0,
        ["strict-publish"],
    )
    job(
        "stream-stage",
        "adaptive.stream_package s16 stage",
        S / "stream/runtime/SHA256SUMS",
        0,
        ["stream"],
    )
    job(
        "stream-check",
        "runs/s16/adaptive/stream/runtime/stream_infer.py --verify-all --machine --report runs/s16/adaptive/stream/verified.json",
        S / "stream/verified.json",
        5400,
        ["stream-stage"],
    )
    job(
        "stream-publish",
        "adaptive.stream_package s16 publish",
        OLD / "s16-stream/SHA256SUMS",
        0,
        ["stream-check"],
    )
    job(
        "delivery",
        "adaptive.profile_delivery s16",
        ROOT / "deploy/s16/verified.json",
        6700,
        ["stream-publish"],
    )
    for n, cmd, proof in [
        ("resident", "resident_measure", "resident/benchmark"),
        ("strict", "strict_audit", "strict/benchmark"),
        ("graph", "graph_measure", "strict/graph/timing"),
    ]:
        job(
            "bench-" + n,
            f"adaptive.{cmd} s16 bench",
            S / (proof + ".json"),
            6500,
            after=[
                {
                    "resident": "resident-publish",
                    "strict": "strict-publish",
                    "graph": "graph",
                }[n]
            ],
            quiet=True,
        )
    job(
        "machine-archive",
        "adaptive.machine runs/s16/adaptive/precision.json runs/s16/adaptive/resident/verified.json --out runs/s16/adaptive/machine.json",
        S / "machine.json",
        0,
        ["precision", "resident-audit"],
    )
    job(
        "bench-unpack",
        "adaptive.stream_report s16 --bench",
        S / "stream/timing.json",
        0,
        ["stream-publish"],
    )
    for n, required in {
        "resident": ["bench-resident"],
        "integer": ["bench-strict", "independent", "machine-archive"],
        "graph": ["bench-graph", "bench-strict"],
        "stream": ["bench-unpack", "stream-publish"],
    }.items():
        job(
            "report-" + n,
            "adaptive." + n + "_report s16",
            DOC / ("s16-" + n + ".json"),
            after=required,
        )
