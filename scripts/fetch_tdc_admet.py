"""One-off fetch of the TDC hERG + DILI toxicity datasets into data/external/.

    uv run python scripts/fetch_tdc_admet.py

Why this does not import PyTDC
------------------------------
`PyTDC` (both the 0.4.x and 1.x lines) depends on `tiledbsoma`, which ships no
Windows wheel and fails to build from source on this machine. Pulling in a
C++/CMake storage engine in order to read two files of a few hundred rows each
is the wrong trade anyway, so this script fetches the same files straight from
the Harvard Dataverse records that TDC itself points at.

The file IDs below are the ones in TDC's own `tdc/metadata.py` (`name2id`), so
the data is byte-identical to what `tdc.single_pred.Tox(name=...)` would hand
back - without the dependency, and reproducibly offline once committed.

Label convention: **1 = TOXIC** (hERG blocker / DILI positive).
`src/scoring/admet.py` converts this to `P(safe)` so that higher is always
better throughout the scorer.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/{file_id}"

# name -> (Harvard Dataverse file id, output filename, expected RAW row count)
# The counts act as a tripwire: if Dataverse ever serves a different revision,
# the mismatch is reported rather than silently retraining the safety models on
# different data. Note these are the raw row counts, which for hERG is 655 -
# TDC's published "648" is the count *after* de-duplication.
DATASETS = {
    "hERG": (4259588, "tdc_herg.csv", 655),
    "DILI": (4259585, "tdc_dili.csv", 475),
}


# Dataverse (and at least one transparent HTTP proxy on the way out of this
# network) answers 403 to the default `Python-urllib/3.x` User-Agent. A plain
# descriptive client name is enough; nothing identifying is sent.
_USER_AGENT = "egfr-denovo-dataset-fetch/1.0"


def fetch_one(name: str, file_id: int, timeout: int) -> pd.DataFrame:
    url = DATAVERSE.format(file_id=file_id)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        payload = response.read()
    frame = pd.read_csv(io.BytesIO(payload), sep="\t")
    missing = {"Drug_ID", "Drug", "Y"} - set(frame.columns)
    if missing:
        raise ValueError(f"{name}: unexpected columns {sorted(frame.columns)}, missing {sorted(missing)}")
    return frame.rename(columns={"Drug_ID": "drug_id", "Drug": "smiles", "Y": "label"})[
        ["drug_id", "smiles", "label"]
    ]


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Collapse repeated molecules and drop the ones whose labels disagree.

    The raw hERG file lists 655 rows for 648 distinct molecules, and three of
    those molecules appear twice *with opposite labels* - the same structure
    entered once from a medicinal-chemistry paper as a blocker and once from a
    drug list as a non-blocker (the sertindole analogues, for instance).

    TDC resolves this with a plain `drop_duplicates`, which keeps whichever row
    happens to come first; that is a coin flip on the label. A molecule whose
    toxicity the source data cannot agree on is not training signal, so it is
    removed and the removal is counted. Consistent repeats are simply collapsed.
    """
    n_raw = len(frame)
    label_spread = frame.groupby("smiles")["label"].nunique()
    contradictory = set(label_spread[label_spread > 1].index)
    cleaned = frame[~frame["smiles"].isin(contradictory)].drop_duplicates(
        subset=["smiles"], keep="first"
    )
    return cleaned.reset_index(drop=True), n_raw, len(contradictory)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "external")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exit_code = 0
    provenance: dict[str, dict[str, object]] = {}
    for name, (file_id, filename, expected_rows) in DATASETS.items():
        raw = fetch_one(name, file_id, args.timeout)
        raw["label"] = raw["label"].astype(int)
        frame, n_raw, n_contradictory = deduplicate(raw)

        dest = out_dir / filename
        frame.to_csv(dest, index=False)

        positives = int(frame["label"].sum())
        flag = ""
        if n_raw != expected_rows:
            flag = f"  [UYARI: ham veride {expected_rows} satir bekleniyordu]"
            exit_code = 1
        print(
            f"{name:<6} ham={n_raw:<5} -> n={len(frame):<5} "
            f"(celiskili etiketli {n_contradictory} molekul atildi, "
            f"{n_raw - len(frame) - n_contradictory * 2} tutarli kopya birlestirildi)  "
            f"toxic={positives} ({100 * positives / len(frame):.1f}%)"
            f" -> {dest.relative_to(PROJECT_ROOT)}{flag}"
        )
        provenance[name] = {
            "dataverse_file_id": file_id,
            "raw_rows": n_raw,
            "contradictory_molecules_dropped": n_contradictory,
            "final_rows": len(frame),
            "toxic_rows": positives,
            "csv": filename,
        }

    (out_dir / "tdc_provenance.json").write_text(
        json.dumps(
            {
                "source": "Harvard Dataverse, file ids taken from TDC tdc/metadata.py name2id",
                "label_convention": "1 = toxic (hERG blocker / DILI positive)",
                "datasets": provenance,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if exit_code:
        print(
            "\nRaw row counts drifted from the recorded values. Inspect the files "
            "before training anything on them.",
            file=sys.stderr,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
