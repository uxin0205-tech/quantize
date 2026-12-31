"""Standalone local HTML viewer. Data rows and all Python graphs are embedded."""

import base64
import json

import act_plan as p
from activation_plots import DETECT

VIEWS = {
    "pose_ap": "Pose AP",
    "pose_ap50": "Pose AP50",
    "pose_ap75": "Pose AP75",
    "pose_policies": "量化範圍",
    "step_range": "步階範圍",
    "group_costs": "通道分組",
    "arms": "手腕與手肘",
    **{k: t for k, (t, _) in DETECT.items()},
}


def number(row):
    result = {}
    for key, s in row.items():
        try:
            result[key] = float(s)
        except ValueError:
            result[key] = s
    return result


def main():
    meta = p.read(p.OUT / "experiment.json")
    payload = {"meta": meta}
    for tbl in (
        "equal_width",
        "detectors",
        "factorial",
        "sports_frames",
        "detector_intervals",
        "sports_intervals",
        "group_costs",
        "range_check",
    ):
        payload[tbl] = [number(r) for r in p.rows(p.OUT / f"tables/{tbl}.csv")]
    payload["plots"] = [
        {
            "key": k,
            "title": label,
            "png": base64.b64encode((p.OUT / f"figures/{k}.png").read_bytes()).decode(),
        }
        for k, label in VIEWS.items()
    ]
    raw = json.dumps(
        payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("</", "<\\/")
    template = (p.CODE / "viewer.html.in").read_text(encoding="utf-8")
    assert template.count("{{DATA}}") == 1
    (p.OUT / "index.html").write_text(
        template.replace("{{DATA}}", raw), encoding="utf-8"
    )
    print(
        "Embedded", len(VIEWS), "plots and", len(payload["factorial"]), "pair entries"
    )


if __name__ == "__main__":
    main()
