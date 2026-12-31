"""Extend the local QMS reader for plain signed ternary and four-level W2 fields.

Mamba's paired and selector encodings have other tags. Leave their interpretation
alone. Training and all scores continue to use independent signed code checks.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from adaptive import stream_decode
from adaptive.resident_build import edit


def plain(key, bits, mult, side):
    if bits == 2 and side[key + "_codec"][0] in (2, 34):
        return mult, np.zeros(len(mult), dtype=np.uint8)
    return original(key, bits, mult, side)


original = stream_decode.multiplier_info


def runtime_scripts(scripts):
    files = dict(scripts)
    files["stream_decode.py"] = edit(
        files["stream_decode.py"].decode(),
        "    if tag == 98:",
        """    if tag in (2, 34):
        return m, np.zeros(len(m), dtype=np.uint8)
    if tag == 98:""",
    ).encode()
    files["resident_codec.py"] = edit(
        files["resident_codec.py"].decode(),
        "bits not in (3, 4, 5, 6, 7)",
        "bits not in (2, 3, 4, 5, 6, 7)",
    ).encode()
    return files


@contextmanager
def allow_plain():
    """Apply narrowly inside one packaging or independent replay operation."""
    from final06 import person_bundle

    builder = person_bundle.scripts
    with (
        patch.object(stream_decode, "multiplier_info", plain),
        patch.object(
            person_bundle, "scripts", lambda parent: runtime_scripts(builder(parent))
        ),
    ):
        yield
