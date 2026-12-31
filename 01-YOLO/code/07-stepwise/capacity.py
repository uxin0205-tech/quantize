"""Losslessly pack each measured detector once on CPU. Exclude package code and LUTs."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from final06.pose_bundle import pack_model
from final06.protocol import BASE, read, sha, write
from final06.trim import trim

from .calibration import LocalBank
from .design import OUT, physical
from .validate import codec, det_path


def measure(bank, key):
    f = OUT / "dev" / (key + ".json")
    if not f.is_file():
        f = OUT / "matched/dev" / f.name
    row = read(f)
    out = OUT / "capacity" / f.name
    if out.is_file():
        entry = read(out)
        if entry["input"] != sha(f) or entry["payload"] != row["one_class"]["sha256"]:
            raise ValueError(("Capacity cache changed", key))
        return entry
    entry = package(bank, key)
    if (
        entry["payload"] != row["one_class"]["sha256"]
        or entry["raw"] != row["one_class"]["model_bytes"]
        or entry["source"] != row["payload_sha256"]
        or row["key"] != physical(key)
        or row["bank_hashes"] != entry["bank"]
    ):
        raise ValueError(("Deployed weights differ from evaluated model", key))
    entry = {k: v for k, v in entry.items() if k not in ("source", "bank")}
    entry["input"] = sha(f)
    if key == BASE:
        ref = read(det_path("w8"))
        if entry["bytes"] != ref["bytes"] or entry["qms"] != ref["qms"]:
            raise ValueError("Reference compression changed")
    write(out, entry)
    print(key, entry["raw"], entry["bytes"], flush=True)
    return entry


def package(bank, key):
    """Build a complete QMS and check every decompressed byte, even for a new pair of heads."""
    model = physical(key)
    with TemporaryDirectory(dir=OUT) as temp, codec(key):
        raw = Path(temp) / "full"
        one = Path(temp) / "person"
        original = bank.export(model, raw)
        bank.verify_file(model, raw)
        report = trim(raw, one)
        if (
            report["source_sha256"] != original["payload_sha256"]
            or report["removed_parameters"] != 60909
        ):
            raise ValueError(("One-class detector reduction failed", key))
        # pack_model performs a full byte-for-byte independent decode.
        blob, _ = pack_model(one)
    return {
        "source": original["payload_sha256"],
        "bank": original["bank_hashes"],
        "key": key,
        "payload": report["sha256"],
        "raw": report["model_bytes"],
        "bytes": len(blob),
        "qms": hashlib.sha256(blob).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--available",
        action="store_true",
        help="Only pack the currently completed measurements",
    )
    args = parser.parse_args()
    if not args.available and not (OUT / "matched/complete.json").is_file():
        raise ValueError("Incomplete screen")
    bank = LocalBank()

    def inventory(view):
        return {
            f.stem for d in (OUT, OUT / "matched") for f in (d / view).glob("*.json")
        }

    names = inventory("dev")
    packed = {k: measure(bank, k) for k in [BASE, *sorted(names - {BASE})]}
    if not args.available:
        if names != inventory("mirror"):
            raise ValueError("View coverage mismatch")
        write(OUT / "sizes.json", packed)
    print(len(packed), "verified archives")


if __name__ == "__main__":
    main()
