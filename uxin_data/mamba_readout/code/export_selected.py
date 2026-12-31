"""Keep the evaluated four-region MambaPose model for the selected Readout."""

from pathlib import Path
from tempfile import TemporaryDirectory

import readout_study as study
from run_readout import export


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    plan, previous = study.reference()
    from final06.protocol import read, sha

    selection = read(study.DEST / "selected.json")
    proof = read(study.DEST / "provenance.json")
    assert proof["transformer_report_sha256"] == sha(study.REF / "provenance.json")
    assert proof["detector"] == previous["detector"]
    assert selection["detector"] == proof["detector"]["profile"] == study.PROFILE
    assert (
        sha(study.DEST / selection["detector_weights"]) == proof["detector"]["sha256"]
    )
    tag = selection["policy"]["readout"]
    result = proof["results"][tag]
    assert selection["policy"] == result["model"]["policy"]
    assert selection["model_dir"] == f"models/{study.key(tag)}"
    dest = study.DEST / selection["model_dir"]
    dest.parent.mkdir(exist_ok=True)
    source = study.bank(plan, previous)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "model"
        model = export(source, tag, folder, proof["w8"])
        assert model == result["model"]
        if dest.exists():
            # Keep a previous export only if all files still match the evaluated model.
            def checksums(path):
                return {p.name: sha(p) for p in path.iterdir()}

            if checksums(dest) != checksums(folder):
                raise ValueError(
                    f"Existing model differs from the evaluated one: {dest}"
                )
        else:
            folder.rename(dest)
    print(model["key"], model["model_bytes"], model["payload_sha256"])


if __name__ == "__main__":
    main()
