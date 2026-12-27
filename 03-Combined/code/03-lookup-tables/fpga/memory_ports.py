"""Count port widths in the implemented lookup core, excluding the surrounding test logic."""

import re
from collections import Counter
from pathlib import Path

from final06.protocol import read, sha, write

from ..share import DATA, save_table
from .ports import FOLDER


def widths(file):
    text = file.read_text()
    first, last = (
        re.findall(r"^module lookup\s*$", text, re.MULTILINE),
        text.split("module lookup\n"),
    )
    if len(first) != 1 or len(last) != 2:
        raise ValueError("Missing lookup module")
    body = last[-1].split("endmodule", 1)[0]
    starts = list(re.finditer(r"\bRAMB(18|36)E2 #\(", body))
    counts = Counter()
    for i, match in enumerate(starts):
        # Stay within a single RAM instance even if parameter names change.
        piece = body[
            match.end() : starts[i + 1].start() if i + 1 < len(starts) else None
        ].split(";", 1)[0]
        pairs = re.findall(r"\.READ_WIDTH_([AB])\((\d+)\)", piece)
        if len(pairs) != 2 or set(dict(pairs)) != {"A", "B"}:
            raise ValueError("Malformed RAM port record")
        w = dict(pairs)
        counts[int(match[1]), int(w["A"]), int(w["B"])] += 1
    return counts


def main():
    source = DATA / "ports.json"
    results = read(source)["cases"]
    rows = []
    assigned = {}
    for case in results:
        n, s, m = (case[k] for k in ("ports", "ports_per_copy", "mode"))
        net = FOLDER / f"n{n}s{s}" / m / "mapped.v"
        if sha(net) != case["hashes"]["mapped.v"]:
            raise ValueError("Mapped design no longer matches the record")
        stats = widths(net)
        for k in (18, 36):
            if (
                sum(cnt for (size, _, _), cnt in stats.items() if size == k)
                != case[f"bram{k}"]
            ):
                raise ValueError("Primitive total differs from the area report")
        for (size, a, b), count in sorted(stats.items()):
            if not a or (b > 0) != (n > 1):
                raise ValueError("Port configuration differs")
            rows.append(
                {
                    "ports": n,
                    "ports_per_copy": s,
                    "mode": m,
                    "size_kbit": size,
                    "read_width_a": a,
                    "read_width_b": b,
                    "blocks": count,
                }
            )
        if stats != assigned.setdefault((n, m), stats):
            raise ValueError("Different mapping for shared versus replicated RTL")
    if len(results) != 10:
        raise ValueError("Multiport experiment incomplete")
    output = DATA / "memory-ports.csv"
    save_table(output, rows)
    write(
        output.with_suffix(".json"),
        {
            "table": sha(output),
            "source": sha(source),
            "script": sha(Path(__file__)),
            "cases": len(results),
        },
    )
    print(
        "Verified RAMB18 and RAMB36 read ports",
        len(results),
        "cases",
        len(rows),
        "width groups",
    )


if __name__ == "__main__":
    main()
