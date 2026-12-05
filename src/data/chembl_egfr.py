"""Step 4 (Phase 1): ChEMBL EGFR bioactivity retrieval and curation.

Produces the single supervised dataset that the Step 5 potency ensemble, the
Step 6 multi-objective scorer and the B0 virtual-screening baseline all read.

Design decisions worth defending at a thesis viva
-------------------------------------------------
* **Only two filters are pushed to the ChEMBL server** (`target_chembl_id` and
  `standard_type`). Every other rule runs locally so that `CurationAudit` can
  report how many records each individual rule removed. A reviewer asking "how
  did 26600 activities become N molecules?" gets a line-by-line answer instead
  of a number that has to be taken on trust.

* **Mutant assays are excluded.** PDB 1M17 is wild-type EGFR. Roughly a quarter
  of EGFR IC50 records in ChEMBL come from L858R / T790M / L861Q assays. Keeping
  them would train the 2D potency surrogate on mutant structure-activity
  relationships while the 3D oracle docks into a wild-type pocket - the two
  oracles would then disagree by construction, which is exactly the kind of
  silent inconsistency the uncertainty penalty cannot detect.

* **pIC50 is recomputed, not copied.** ChEMBL ships `pchembl_value`, but we
  derive `pIC50 = 9 - log10(IC50_nM)` ourselves and cross-check against
  ChEMBL's value in the test suite. Copying a precomputed label would hide unit
  errors.

* **Replicates are merged by median, and contradictory ones are dropped.** If
  independent measurements of the same structure disagree by more than
  `dataset.duplicate_max_std_pic50`, the true value is unknown and the molecule
  is removed rather than averaged into a plausible-looking lie.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import QED, FilterCatalog
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.utils.config import load_config
from src.utils.paths import PROCESSED_DATA_DIR, RAW_DATA_DIR

RDLogger.DisableLog("rdApp.*")

# Ertl & Schuffenhauer synthetic accessibility score ships inside RDKit's
# Contrib tree rather than the importable package, so the path is added once.
_SA_SCORE_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_SCORE_DIR not in sys.path:
    sys.path.append(_SA_SCORE_DIR)
import sascorer  # noqa: E402  (requires the sys.path mutation above)

# Fields requested from the API. Trimming the payload turns a ~27 page download
# from tens of megabytes into something that fits comfortably in memory.
_ACTIVITY_FIELDS = (
    "activity_id",
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_value",
    "standard_units",
    "standard_relation",
    "standard_flag",
    "assay_type",
    "assay_chembl_id",
    "assay_variant_mutation",
    "data_validity_comment",
    "potential_duplicate",
    "pchembl_value",
    "target_organism",
    "document_chembl_id",
    "document_year",
)


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------
@dataclass
class CurationAudit:
    """Record-level bookkeeping for every curation rule, in application order."""

    steps: list[dict[str, Any]] = field(default_factory=list)

    def log(self, rule: str, kept: int, dropped: int, note: str = "") -> None:
        self.steps.append({"rule": rule, "kept": kept, "dropped": dropped, "note": note})

    def to_list(self) -> list[dict[str, Any]]:
        return list(self.steps)

    def render(self) -> str:
        width = max((len(s["rule"]) for s in self.steps), default=10)
        lines = [f"{'rule'.ljust(width)}  {'kept':>7}  {'dropped':>7}"]
        for s in self.steps:
            lines.append(f"{s['rule'].ljust(width)}  {s['kept']:>7}  {s['dropped']:>7}")
        return "\n".join(lines)


@dataclass(frozen=True)
class CurationResult:
    """Outcome of the full Step 4 curation run."""

    dataset_csv: str
    raw_cache: str
    n_raw_activities: int
    n_curated_activities: int
    n_unique_molecules: int
    n_unique_scaffolds: int
    audit: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def _activity_cache_path(target_id: str, standard_type: str) -> Path:
    return RAW_DATA_DIR / f"chembl_{target_id}_{standard_type}_activities.json.gz"


def fetch_activities(
    config: dict[str, Any] | None = None,
    force: bool = False,
    progress: bool = True,
) -> tuple[list[dict[str, Any]], Path]:
    """Download every ChEMBL activity for the target, caching the raw payload.

    The cache is gzipped JSON under `data/raw/` so repeated runs - and the 15
    ablation runs of Step 10 - never re-hit the EBI servers.
    """
    cfg = config if config is not None else load_config()
    ds = cfg["dataset"]
    target_id = str(cfg["target"]["chembl_target_id"])
    standard_type = str(ds["bioactivity_types"][0])

    cache = _activity_cache_path(target_id, standard_type)
    if cache.exists() and not force:
        with gzip.open(cache, "rt", encoding="utf-8") as fh:
            return json.load(fh), cache

    base = str(ds["chembl_api_base"]).rstrip("/")
    page_size = int(ds["chembl_page_size"])
    max_retries = int(ds["chembl_max_retries"])
    url = f"{base}/activity.json"

    session = requests.Session()
    session.headers.update({"Accept": "application/json"})

    records: list[dict[str, Any]] = []
    offset = 0
    total: int | None = None

    while True:
        params = {
            "target_chembl_id": target_id,
            "standard_type": standard_type,
            "limit": page_size,
            "offset": offset,
            "only": ",".join(_ACTIVITY_FIELDS),
        }

        payload = None
        for attempt in range(max_retries):
            try:
                response = session.get(url, params=params, timeout=180)
                response.raise_for_status()
                payload = response.json()
                break
            except (requests.RequestException, ValueError) as exc:
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"ChEMBL request failed after {max_retries} attempts "
                        f"(offset={offset}): {exc}"
                    ) from exc
                time.sleep(2.0 * (attempt + 1))

        assert payload is not None
        page = payload.get("activities", [])
        records.extend(page)

        if total is None:
            total = payload.get("page_meta", {}).get("total_count")
            if progress:
                print(f"ChEMBL {target_id} {standard_type}: {total} activities to download")

        if progress and total:
            print(f"  {len(records)}/{total}", end="\r", flush=True)

        if not payload.get("page_meta", {}).get("next"):
            break
        offset += page_size

    if progress:
        print(f"  {len(records)} activities downloaded" + " " * 20)

    if total is not None and len(records) != total:
        raise RuntimeError(
            f"Incomplete download: got {len(records)} records but the API reported {total}"
        )

    cache.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache, "wt", encoding="utf-8") as fh:
        json.dump(records, fh)
    return records, cache


# ---------------------------------------------------------------------------
# Structure standardisation
# ---------------------------------------------------------------------------
_normalizer = rdMolStandardize.Normalizer()
_fragment_chooser = rdMolStandardize.LargestFragmentChooser()
_uncharger = rdMolStandardize.Uncharger()


def standardize_smiles(smiles: str, allowed_elements: set[str]) -> str | None:
    """Normalise, desalt and neutralise a SMILES string.

    Returns the canonical SMILES of the largest organic fragment, or None when
    the structure is unparseable or contains elements outside the organic set
    (organometallics cannot be docked or featurised meaningfully here).
    """
    if not smiles:
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Element screening happens on the largest *already disconnected* fragment,
    # before `rdMolStandardize.Cleanup` runs.
    #
    # Why the order matters: Cleanup breaks covalent metal-ligand bonds, after
    # which LargestFragmentChooser returns one of the leftover ligands. A
    # cisplatin-like "[Pt](Cl)(Cl)(N)N" would therefore be standardised to plain
    # ammonia and pass a post-hoc element check, carrying a real IC50 label with
    # it. Screening the largest input fragment instead distinguishes the two
    # cases correctly: a sodium salt has the organic acid as its largest
    # fragment (counter-ion stripped, molecule kept), whereas a metal complex is
    # a single fragment containing the metal (molecule rejected).
    try:
        fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    except Exception:  # noqa: BLE001
        return None
    if not fragments:
        return None

    largest = max(fragments, key=lambda frag: frag.GetNumHeavyAtoms())
    for atom in largest.GetAtoms():
        if atom.GetSymbol() not in allowed_elements:
            return None

    try:
        mol = rdMolStandardize.Cleanup(largest)
        mol = _normalizer.normalize(mol)
        mol = _fragment_chooser.choose(mol)
        mol = _uncharger.uncharge(mol)
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001 - RDKit raises a variety of C++ exceptions
        return None

    if mol.GetNumAtoms() == 0:
        return None

    # Cheap invariant: standardisation must not have introduced a new element.
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in allowed_elements:
            return None

    return Chem.MolToSmiles(mol)


def pic50_from_nm(value_nm: float) -> float:
    """Convert IC50 in nanomolar to pIC50.

    pIC50 = -log10(IC50 in M) = -log10(value_nm * 1e-9) = 9 - log10(value_nm)
    """
    if value_nm <= 0:
        raise ValueError(f"IC50 must be positive, got {value_nm}")
    return 9.0 - math.log10(value_nm)


# ---------------------------------------------------------------------------
# Curation
# ---------------------------------------------------------------------------
def curate_activities(
    records: Iterable[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, CurationAudit]:
    """Apply every curation rule in order, recording what each one removed."""
    cfg = config if config is not None else load_config()
    ds = cfg["dataset"]
    audit = CurationAudit()

    rows = list(records)
    audit.log("0. downloaded", kept=len(rows), dropped=0, note="raw ChEMBL activities")

    def keep(predicate, rule: str, note: str = "") -> None:
        nonlocal rows
        before = len(rows)
        rows = [r for r in rows if predicate(r)]
        audit.log(rule, kept=len(rows), dropped=before - len(rows), note=note)

    allowed_types = {str(t) for t in ds["bioactivity_types"]}
    keep(lambda r: r.get("standard_type") in allowed_types, "1. standard_type", str(allowed_types))

    keep(
        lambda r: r.get("assay_type") == str(ds["assay_type"]),
        "2. assay_type",
        f"only '{ds['assay_type']}' (binding assays)",
    )

    keep(
        lambda r: r.get("standard_units") == str(ds["standard_units"]),
        "3. standard_units",
        str(ds["standard_units"]),
    )

    allowed_relations = {str(x) for x in ds["standard_relations"]}
    keep(
        lambda r: r.get("standard_relation") in allowed_relations,
        "4. standard_relation",
        "censored values ('>' / '<') are not usable as regression targets",
    )

    if ds.get("require_standard_flag", False):
        keep(lambda r: int(r.get("standard_flag") or 0) == 1, "5. standard_flag", "ChEMBL-curated")

    if ds.get("require_target_organism"):
        organism = str(ds["require_target_organism"])
        keep(lambda r: r.get("target_organism") == organism, "6. target_organism", organism)

    if ds.get("require_empty_data_validity_comment", False):
        keep(
            lambda r: not r.get("data_validity_comment"),
            "7. data_validity_comment",
            "drops 'Outside typical range' and similar warnings",
        )

    if ds.get("exclude_mutant_assays", False):
        keep(
            lambda r: not r.get("assay_variant_mutation"),
            "8. wild-type only",
            "1M17 is wild-type EGFR; mutant assays (L858R/T790M/...) removed",
        )

    if ds.get("exclude_potential_duplicates", False):
        keep(
            lambda r: int(r.get("potential_duplicate") or 0) == 0,
            "9. potential_duplicate",
            "ChEMBL-flagged intra-document duplicates",
        )

    keep(
        lambda r: r.get("standard_value") not in (None, "")
        and _safe_float(r.get("standard_value")) is not None
        and _safe_float(r.get("standard_value")) > 0,
        "10. positive IC50",
        "zero / missing / non-numeric values",
    )

    keep(lambda r: bool(r.get("canonical_smiles")), "11. has SMILES", "")

    # --- structure standardisation ---
    allowed_elements = {str(e) for e in ds["allowed_elements"]}
    standardised: list[dict[str, Any]] = []
    for r in rows:
        smiles = standardize_smiles(str(r["canonical_smiles"]), allowed_elements)
        if smiles is None:
            continue
        value = float(r["standard_value"])
        standardised.append(
            {
                "activity_id": r.get("activity_id"),
                "molecule_chembl_id": r.get("molecule_chembl_id"),
                "smiles_original": r["canonical_smiles"],
                "smiles": smiles,
                "ic50_nm": value,
                "pic50": pic50_from_nm(value),
                "pchembl_value_chembl": _safe_float(r.get("pchembl_value")),
                "assay_chembl_id": r.get("assay_chembl_id"),
                "document_chembl_id": r.get("document_chembl_id"),
                "document_year": r.get("document_year"),
            }
        )
    audit.log(
        "12. standardisation",
        kept=len(standardised),
        dropped=len(rows) - len(standardised),
        note="desalt + neutralise + canonicalise; organometallics removed",
    )

    df = pd.DataFrame(standardised)
    if df.empty:
        raise RuntimeError("Curation removed every record - check configs/experiment.yaml")

    # --- label sanity window ---
    before = len(df)
    lo, hi = float(ds["pic50_min"]), float(ds["pic50_max"])
    df = df[(df["pic50"] >= lo) & (df["pic50"] <= hi)].copy()
    audit.log("13. pIC50 window", kept=len(df), dropped=before - len(df), note=f"[{lo}, {hi}]")

    # --- heavy-atom window ---
    before = len(df)
    heavy = df["smiles"].map(_heavy_atom_count)
    min_ha, max_ha = int(ds["min_heavy_atoms"]), int(ds["max_heavy_atoms"])
    df = df[(heavy >= min_ha) & (heavy <= max_ha)].copy()
    audit.log(
        "14. heavy atoms", kept=len(df), dropped=before - len(df), note=f"[{min_ha}, {max_ha}]"
    )

    return df.reset_index(drop=True), audit


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _heavy_atom_count(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    return 0 if mol is None else mol.GetNumHeavyAtoms()


# ---------------------------------------------------------------------------
# Replicate merging
# ---------------------------------------------------------------------------
def merge_replicates(
    df: pd.DataFrame,
    max_std_pic50: float,
    outlier_max_deviation: float = 1.5,
    min_measurements_for_trimming: int = 3,
    audit: CurationAudit | None = None,
) -> pd.DataFrame:
    """Collapse repeated measurements of one structure into a single label.

    Two-stage aggregation:

    1. **Outlier trimming.** Measurements further than `outlier_max_deviation`
       log units from the group median are discarded. These are not noise around
       a common value, they are results from incompatible assay formats, and
       they dominate the standard deviation of exactly the compounds that have
       been measured most often.

    2. **Consistency threshold.** What remains must agree to within
       `max_std_pic50`; otherwise the molecule is dropped, because the true
       potency is genuinely unknown and averaging would write a fabricated label
       into the training set.

    Trimming is skipped for groups with fewer than
    `min_measurements_for_trimming` values: with two disagreeing measurements
    there is no basis for deciding which one is wrong, so both are kept and the
    threshold decides.

    The median is used throughout rather than the mean because IC50 replicates
    are log-normal.
    """
    records: list[dict[str, Any]] = []
    n_groups = 0
    n_outliers_total = 0

    for smiles, group in df.groupby("smiles", sort=True):
        n_groups += 1
        values = group["pic50"].astype(float)
        n_raw = int(values.size)

        if n_raw >= min_measurements_for_trimming:
            raw_median = float(values.median())
            mask = (values - raw_median).abs() <= outlier_max_deviation
            trimmed = values[mask]
            if trimmed.empty:  # cannot happen (median is at distance 0), but be safe
                trimmed = values
        else:
            trimmed = values

        n_used = int(trimmed.size)
        n_outliers_total += n_raw - n_used

        records.append(
            {
                "smiles": smiles,
                "pic50": round(float(trimmed.median()), 4),
                "pic50_std": round(float(trimmed.std(ddof=0)) if n_used > 1 else 0.0, 4),
                "pic50_min": round(float(trimmed.min()), 4),
                "pic50_max": round(float(trimmed.max()), 4),
                "n_measurements": n_used,
                "n_measurements_raw": n_raw,
                "n_outliers_trimmed": n_raw - n_used,
                "molecule_chembl_id": group["molecule_chembl_id"].iloc[0],
                "n_documents": int(group["document_chembl_id"].nunique()),
            }
        )

    merged = pd.DataFrame(records)
    before = len(merged)
    consistent = merged[merged["pic50_std"] <= max_std_pic50].copy()

    if audit is not None:
        audit.log(
            "15. outlier trimming",
            kept=len(df) - n_outliers_total,
            dropped=n_outliers_total,
            note=(
                f"measurements further than {outlier_max_deviation} log units from "
                f"their group median, for groups of >= {min_measurements_for_trimming}"
            ),
        )
        audit.log(
            "16. replicate merge",
            kept=len(consistent),
            dropped=before - len(consistent),
            note=(
                f"{n_groups} unique structures; dropped those whose trimmed "
                f"replicates still disagree by sigma(pIC50) > {max_std_pic50}"
            ),
        )

    return consistent.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Molecular descriptors
# ---------------------------------------------------------------------------
def _pains_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES; empty string for acyclic molecules."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except Exception:  # noqa: BLE001
        return ""


def compute_descriptors(df: pd.DataFrame, progress: bool = True) -> pd.DataFrame:
    """Add Murcko scaffold, QED, SA-Score and the PAINS flag to each row."""
    catalog = _pains_catalog()

    scaffolds: list[str] = []
    qeds: list[float] = []
    sas: list[float] = []
    pains: list[bool] = []
    heavy: list[int] = []

    iterator: Iterable[str] = df["smiles"]
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(df["smiles"], desc="descriptors", unit="mol")
        except ImportError:
            pass

    for smiles in iterator:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            scaffolds.append("")
            qeds.append(float("nan"))
            sas.append(float("nan"))
            pains.append(False)
            heavy.append(0)
            continue

        try:
            scaffold = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
        except Exception:  # noqa: BLE001
            scaffold = ""
        scaffolds.append(scaffold)

        try:
            qeds.append(float(QED.qed(mol)))
        except Exception:  # noqa: BLE001
            qeds.append(float("nan"))

        try:
            sas.append(float(sascorer.calculateScore(mol)))
        except Exception:  # noqa: BLE001
            sas.append(float("nan"))

        pains.append(bool(catalog.HasMatch(mol)))
        heavy.append(mol.GetNumHeavyAtoms())

    out = df.copy()
    out["scaffold"] = scaffolds
    out["qed"] = [round(v, 4) if v == v else v for v in qeds]
    out["sa_score"] = [round(v, 4) if v == v else v for v in sas]
    out["pains"] = pains
    out["heavy_atoms"] = heavy
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build_dataset(
    config: dict[str, Any] | None = None,
    force_download: bool = False,
    output_dir: Path | None = None,
    progress: bool = True,
) -> tuple[pd.DataFrame, CurationResult]:
    """Run retrieval, curation, replicate merging and descriptors end to end."""
    cfg = config if config is not None else load_config()
    out_dir = Path(output_dir) if output_dir is not None else PROCESSED_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = cfg["dataset"]
    records, cache = fetch_activities(cfg, force=force_download, progress=progress)
    activities, audit = curate_activities(records, cfg)
    merged = merge_replicates(
        activities,
        max_std_pic50=float(ds["duplicate_max_std_pic50"]),
        outlier_max_deviation=float(ds["outlier_max_deviation_pic50"]),
        min_measurements_for_trimming=int(ds["min_measurements_for_trimming"]),
        audit=audit,
    )
    dataset = compute_descriptors(merged, progress=progress)

    columns = [
        "smiles",
        "molecule_chembl_id",
        "pic50",
        "pic50_std",
        "pic50_min",
        "pic50_max",
        "n_measurements",
        "n_measurements_raw",
        "n_outliers_trimmed",
        "n_documents",
        "scaffold",
        "qed",
        "sa_score",
        "pains",
        "heavy_atoms",
    ]
    dataset = dataset[columns].sort_values("smiles").reset_index(drop=True)

    csv_path = out_dir / "egfr_ic50_curated.csv"
    dataset.to_csv(csv_path, index=False)

    audit_path = out_dir / "egfr_curation_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "target_chembl_id": cfg["target"]["chembl_target_id"],
                "raw_cache": str(cache),
                "steps": audit.to_list(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    result = CurationResult(
        dataset_csv=str(csv_path),
        raw_cache=str(cache),
        n_raw_activities=len(records),
        n_curated_activities=len(activities),
        n_unique_molecules=len(dataset),
        n_unique_scaffolds=int(dataset["scaffold"].nunique()),
        audit=audit.to_list(),
    )
    return dataset, result


def load_curated_dataset(path: Path | None = None) -> pd.DataFrame:
    """Read back the curated dataset. Steps 5, 6 and 10 should use this.

    Acyclic molecules have an empty Bemis-Murcko scaffold, which pandas would
    otherwise read back from CSV as NaN. That silently turned one molecule's
    scaffold into a missing value and made scaffold counts disagree between
    modules, so the column is normalised to the empty string here.
    """
    target = Path(path) if path is not None else PROCESSED_DATA_DIR / "egfr_ic50_curated.csv"
    if not target.exists():
        raise FileNotFoundError(
            f"Curated dataset not found: {target}. Run `python -m src.data.chembl_egfr` first."
        )
    df = pd.read_csv(target)
    if "scaffold" in df.columns:
        df["scaffold"] = df["scaffold"].fillna("").astype(str)
    return df


def main() -> int:
    dataset, result = build_dataset()
    print()
    print(CurationAudit(steps=result.audit).render())
    print()
    print(f"unique molecules : {result.n_unique_molecules}")
    print(f"unique scaffolds : {result.n_unique_scaffolds}")
    print(f"pIC50            : min {dataset['pic50'].min():.2f}  "
          f"median {dataset['pic50'].median():.2f}  max {dataset['pic50'].max():.2f}")
    print(f"PAINS flagged    : {int(dataset['pains'].sum())}")
    print(f"written          : {result.dataset_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
