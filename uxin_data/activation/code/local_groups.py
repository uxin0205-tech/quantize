"""Same activation alphabet everywhere. Adjust only grouping and step range.

The Transformer passes early tokens through attention and residual sums. One
output also goes to the cell projection, whose original input quantizer is
retained if the feature layout changes. No matrix or other weight is modified.
"""

import act_plan as p
import variants as v

ROOT = p.WORK / "grouping"
CHOICE = ROOT / "selection.json"
TP = "model.model.base.head.tokenpose."
PATCH = "model.model.base.backbone.patch_embed.5"
CELLS = TP + "transformer.layers.1.0.fn.mlp.skip"
PICKS = (
    TP + "patch_to_embedding",
    "joint_and_visual1",
    TP + "transformer.layers.0.0.fn.fn.to_out.0",
    TP + "transformer.layers.0.0.fn.attn.skip",
    CELLS,
)


def stream(depth):
    keys = [TP + "patch_to_embedding", "joint_and_visual1"]
    for n in range(depth):
        prefix = TP + f"transformer.layers.{n}."
        keys.extend(
            [
                prefix + "0.fn.fn.to_out.0",
                prefix + "0.fn.attn.skip",
                prefix + "0.fn.mlp.skip",
            ]
        )
        if n < 3:
            keys.append(prefix + "1.fn.fn.net.3")
        if n == 0:
            keys.append("joint_and_visual0")
    return tuple(keys)


def specifications():
    # Ranges are fixed before scoring the independent seed. Each candidate
    # shares the same layout across all widths and every image.
    profiles = {"scaled": {"group": 16, "small": [], "extra": []}}
    for name, keys in (("focus", PICKS), ("early", stream(2)), ("residual", stream(4))):
        for g in (16, 8, 4, 2):
            for wide in (False, True):
                if (g == 16 and not wide) or (g == 8 and not wide):
                    continue
                k = name + str(g) + ("w" if wide else "")
                profiles[k] = {
                    "group": g,
                    "small": list(keys) if g < 16 else [],
                    "extra": list(keys) if wide else [],
                }
    for g in (16, 4, 2):
        keys = list(stream(4))
        profiles[f"patch{g}w"] = {
            "group": g,
            "small": keys if g < 16 else [],
            "extra": [PATCH] + keys,
        }
    return profiles


def costs(config):
    inv = v.inventory()
    n = sum(r["values"] for r in inv)
    used = set(config["small"] + config["extra"])
    original = set(v.PRE_NORM)
    names = {r["site"] for r in inv if r["kind"] == "feature"}
    assert used <= names and not used.intersection(original)
    affected = sum(r["values"] for r in inv if r["site"] in used)
    count = sum(r["values"] for r in inv if r["site"] in used | original)
    delta = 0
    for r in inv:
        if r["site"] in used:
            assert r["kind"] == "feature" and r["step_bits"] == r["group"] == 16
            step = 32 if r["site"] in config["extra"] else 16
            g = config["group"] if r["site"] in config["small"] else 16
            delta += (step // g - 1) * r["values"]
    # Include the extra encoding at project_cell if its input cannot be reused.
    extra = 12288 if CELLS in used else 0
    return {
        "changed_sites": len(used),
        "changed_values": affected,
        "changed_share": affected / n,
        "total_share": count / n,
        "extra_step_bpv": delta / n,
        "extra_input_values": extra,
        "extra_bpv_at_8": (delta + 9 * extra) / n,
    }


def install(base, b, config):
    import act_ops
    from boundaries import Feature, FullPose

    net, policy = act_ops.install(base, "m04", f"uniform{b}")
    small = set(config["small"])
    extra = set(config["extra"]) | set(v.PRE_NORM)

    class Groups(FullPose):
        def save(self, region, key, x, *, wide=False):
            extended = wide or key in extra
            if key not in small:
                return super().save(region, key, x, wide=extended)
            g = config["group"]
            assert x.shape[-1] % g == 0
            q, s = self.aq.compress(region, key, x, g, "feature", extended)
            return Feature(q, s, g, self.aq.bits[region])

    return Groups(net.net, policy, False), policy


def validate(report, b, config):
    rec = {v.sid(r): r for r in v.unique_sites(report)}
    assert len(report) == 215 and sum(r["kind"] == "input" for r in report) == 63
    assert {r["bits"] for r in report} == {b}
    inv = v.inventory()
    key = "input/model.project_cell"
    extra = key in rec
    assert extra == (CELLS in set(config["small"] + config["extra"]))
    assert set(rec) == set(map(v.sid, inv)) | ({key} if extra else set())
    for old in inv:
        r = rec[v.sid(old)]
        k = r["site"]
        assert r["group"] == (config["group"] if k in config["small"] else old["group"])
        assert r["step_bits"] == (
            32 if k in config["extra"] or k in v.PRE_NORM else old["step_bits"]
        )
        if r["step_bits"] == 32:
            assert r["clipped"] == 0
    if extra:
        assert rec[key]["group"] == rec[key]["step_bits"] == 16
    return rec
