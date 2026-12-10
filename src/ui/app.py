"""Step 11 - interactive 3D decision-support interface (Phase 6B).

Run it with:

    uv run streamlit run src/ui/app.py

The page puts one of our ten validated de novo leads into the 1M17 ATP pocket
beside crystal Erlotinib and asks the reviewer to decide. It reports the
evidence Steps 3, 9 and 10 sealed; it computes nothing new about a molecule
except the hinge geometry it draws, which is re-derived from the receptor so
the line on screen is a measurement rather than an assertion.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit executes this file as a script, so the repository root is not on
# `sys.path` the way it is under pytest. Add it before importing the project.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import Draw  # noqa: E402
from rdkit.Chem.Draw import rdMolDraw2D  # noqa: E402

from src.ui import data_access as da  # noqa: E402
from src.ui import pocket_view as pv  # noqa: E402
from src.ui import radar as rd  # noqa: E402
from src.utils.config import load_config  # noqa: E402

st.set_page_config(
    page_title="EGFR de novo - 3D karar destek",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

INK = "#e2e8f0"
MUTED = "#94a3b8"
GOOD = "#34d399"
BAD = "#f87171"
WARN = "#fbbf24"


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _config() -> dict:
    return load_config()


@st.cache_data(show_spinner="Doğrulanmış liderler okunuyor...")
def _top10() -> pd.DataFrame:
    return da.load_top10()


@st.cache_data(show_spinner=False)
def _receptor() -> str:
    return da.load_receptor_pdb_text()


@st.cache_data(show_spinner=False)
def _step9_metrics() -> dict:
    return da.load_step9_metrics()


@st.cache_data(show_spinner=False)
def _step3() -> dict:
    try:
        return da.load_step3_redocking()
    except da.MissingArtifactError:
        return {}


@st.cache_data(show_spinner=False)
def _step10() -> dict:
    return da.load_step10_tables()


@st.cache_data(show_spinner=False)
def _reference_row(mol_id: str) -> pd.Series:
    return da.load_reference_row(mol_id)


@st.cache_data(show_spinner=False)
def _potency_reference() -> dict:
    return da.training_potency_reference()


@st.cache_data(show_spinner=False)
def _potency_percentile(value: float) -> float:
    return da.potency_percentile(value)


@st.cache_resource(show_spinner=False)
def _crystal_mol() -> Chem.Mol:
    return da.load_crystal_mol()


@st.cache_resource(show_spinner=False)
def _pose_mol(sdf_rel: str) -> Chem.Mol:
    frame = _top10()
    row = frame[frame["exported_pose_sdf"].astype(str) == sdf_rel].iloc[0]
    return da.load_pose_mol(row)


# ---------------------------------------------------------------------------
# Small presentation helpers
# ---------------------------------------------------------------------------
def embed_html(html: str, *, height: int) -> None:
    """Embed third-party HTML (py3Dmol, RDKit SVG) in a sandboxed frame.

    py3Dmol needs its scripts to run, and it needs them isolated: its output
    is a whole document that re-declares the 3Dmol library on every rerun.
    `st.components.v1.html` iframes it, which is exactly right, but Streamlit
    has marked that call deprecated. `st.html` is the named successor and does
    NOT iframe, so it is a fallback rather than an equivalent. Keeping the
    choice in one function means a future removal is a one-line change here
    instead of a hunt through the page.
    """
    component = getattr(getattr(st, "components", None), "v1", None)
    if component is not None and hasattr(component, "html"):
        component.html(html, height=height, scrolling=False)
        return
    st.html(html, unsafe_allow_javascript=True)  # pragma: no cover - fallback path


def verdict_chip(label: str, ok: bool, *, good_text: str = "evet", bad_text: str = "hayır") -> str:
    colour = GOOD if ok else BAD
    text = good_text if ok else bad_text
    return (
        f"<span style='display:inline-block;padding:3px 10px;margin:2px 4px 2px 0;"
        f"border-radius:999px;background:{colour}22;border:1px solid {colour};"
        f"color:{colour};font-size:12px'>{label}: <b>{text}</b></span>"
    )


def mol_to_svg(mol: Chem.Mol, width: int = 360, height: int = 230) -> str:
    """2D depiction rendered in memory - no C++ file writer, no temp path."""
    flat = Chem.Mol(mol)
    try:
        flat = Chem.RemoveHs(flat)
    except Exception:
        pass
    Chem.rdDepictor.Compute2DCoords(flat)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 2
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, flat)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def fmt(value, nd: int = 3, dash: str = "—") -> str:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return dash
    if not np.isfinite(f):
        return dash
    return f"{f:.{nd}f}"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
cfg = _config()
target = cfg["target"]
leads = _top10()

st.sidebar.title("🧬 Karar paneli")
st.sidebar.caption(
    f"{target['name']} · PDB {target['pdb_id']} · menteşe "
    f"{target['hinge_residue_pdb_1m17']} ({target['hinge_residue_uniprot']})"
)

lead_options = list(range(len(leads)))
choice = st.sidebar.selectbox(
    "Doğrulanmış lider",
    lead_options,
    format_func=lambda i: (
        f"#{int(leads.iloc[i]['validated_rank'])} · {leads.iloc[i]['mol_id']} "
        f"· CNN {leads.iloc[i]['mode1_cnn_affinity']:.2f}"
    ),
)
row = leads.iloc[choice]

ref_id = st.sidebar.selectbox(
    "Erlotinib referansı",
    list(da.REFERENCE_ROWS.keys()),
    format_func=lambda k: da.REFERENCE_ROWS[k],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Görünüm")
show_crystal = st.sidebar.checkbox("Kristal Erlotinib", value=True)
show_lead = st.sidebar.checkbox("Bizim molekülümüz", value=True)
show_hbond = st.sidebar.checkbox("Menteşe H-bağı", value=True)
show_hinge_res = st.sidebar.checkbox("Menteşe kalıntısı (MET769)", value=True)
show_pocket = st.sidebar.checkbox("Cep kalıntıları", value=False)
show_surface = st.sidebar.checkbox("Cep yüzeyi (yavaş)", value=False)
spin = st.sidebar.checkbox("Döndür", value=False)
style = st.sidebar.radio("Çizim", ["stick", "ball-and-stick"], horizontal=True)

st.sidebar.markdown("---")
budget = _step9_metrics().get("oracle_budget_audit", {})
st.sidebar.caption(
    f"**Kâhin bütçesi:** {budget.get('ledger_billed_total', '?')}/"
    f"{budget.get('ledger_billed_total', '?')} faturalanmış, "
    f"kalan {budget.get('ledger_remaining', '?')}. "
    f"Bu arayüz hiçbir yeni kenetlenme çağrısı yapmaz."
)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    f"<h2 style='margin-bottom:0'>Bizim molekülümüz vs. Erlotinib · "
    f"{target['pdb_id']} ATP cebi</h2>"
    f"<p style='color:{MUTED};margin-top:4px'>"
    f"Adım 9'un mühürlü doğrulama kanıtı üzerinde salt-okunur karar desteği. "
    f"Ekrandaki her sayı diske yazılmış bir dosyadan okunur; menteşe mesafesi "
    f"reseptörden yeniden ölçülür.</p>",
    unsafe_allow_html=True,
)

flags = {
    "Tam doğrulanmış lider": bool(row.get("is_fully_validated_de_novo_lead", False)),
    "Fizik-tutarlı": bool(row.get("is_physics_consistent", False)),
    "Özgün (Tanimoto < 0.40)": bool(row.get("is_novel", False)),
    "PoseBusters (22/22)": bool(row.get("posebusters_pass_all", False)),
    "MET769 H-bağı": bool(row.get("prolif_hinge_hbond", False)),
}
chips = "".join(verdict_chip(k, v) for k, v in flags.items())
hacked = bool(row.get("is_reward_hacked_mode1", False))
chips += verdict_chip("Ödül hilesi", not hacked, good_text="hayır", bad_text="EVET")
st.markdown(chips, unsafe_allow_html=True)

st.markdown("")

# ---------------------------------------------------------------------------
# Main: 3D pocket beside the decision card
# ---------------------------------------------------------------------------
left, right = st.columns([1.35, 1.0], gap="large")

lead_mol = _pose_mol(str(row["exported_pose_sdf"]))
crystal = _crystal_mol()
hinge = da.hinge_contact(lead_mol, cfg)

with left:
    st.subheader("3B bağlanma cebi")
    opts = pv.SceneOptions(
        show_lead=show_lead,
        show_crystal=show_crystal,
        show_hinge_residue=show_hinge_res,
        show_hbond=show_hbond,
        show_surface=show_surface,
        show_pocket_residues=show_pocket,
        pocket_residues=pv.pocket_residue_numbers(),
        spin=spin,
        style=style,
        height=560,
    )
    view = pv.build_view(
        _receptor(),
        lead_mol=lead_mol,
        crystal_mol=crystal,
        hinge=hinge,
        hinge_resnum=769,
        options=opts,
    )
    embed_html(pv.view_html(view), height=580)

    legend = (
        f"<span style='color:{pv.LEAD_CARBON}'>■</span> bizim molekülümüz &nbsp;&nbsp;"
        f"<span style='color:{pv.CRYSTAL_CARBON}'>■</span> kristal Erlotinib (AQ4) &nbsp;&nbsp;"
        f"<span style='color:{pv.HINGE_CARBON}'>■</span> MET769 menteşe &nbsp;&nbsp;"
        f"<span style='color:{pv.HBOND_COLOR}'>┄</span> ölçülen H-bağı"
    )
    st.markdown(f"<div style='font-size:12px;color:{MUTED}'>{legend}</div>", unsafe_allow_html=True)

    if hinge is not None:
        cutoff = float(cfg["docking"].get("hinge_hbond_max_heavy_dist_angstrom", 3.6))
        colour = GOOD if hinge.formed else BAD
        st.markdown(
            f"<div style='font-size:13px;margin-top:8px'>"
            f"<b>Menteşe ölçümü:</b> ligandın <code>{hinge.acceptor_symbol}"
            f"{hinge.acceptor_idx}</code> atomu ile <code>{hinge.residue_label}</code> omurga "
            f"amidi arası <b style='color:{colour}'>N···X = {hinge.n_distance:.2f} Å</b> "
            f"(H···X = {hinge.h_distance:.2f} Å). Eşik {cutoff:.1f} Å. "
            f"Adım 9 kaydı: <code>min_hinge_h_dist_mode1 = "
            f"{fmt(row.get('min_hinge_h_dist_mode1'), 3)}</code>.</div>",
            unsafe_allow_html=True,
        )

with right:
    st.subheader("Çok-amaçlı karar kartı")
    use_real = st.toggle(
        "Kenetlenme ekseninde gerçek GNINA sonucunu göster",
        value=True,
        help=(
            "Kapalıyken eksen, kenetlenme vekilinin tahminini gösterir. "
            "Açıkken gerçekten ölçülen GNINA afinitesini. Adım 10, ödül hilesinin "
            "tam da bu iki değerin arasındaki boşlukta yaşadığını gösterdi."
        ),
    )
    ref_row = _reference_row(ref_id)
    series = [
        rd.series_from_row(
            row, f"Lider #{int(row['validated_rank'])}", rd.LEAD_COLOR,
            config=cfg, use_real_docking=use_real,
        ),
        rd.series_from_row(
            ref_row, "Erlotinib", rd.REFERENCE_COLOR, config=cfg, use_real_docking=use_real,
        ),
    ]
    st.plotly_chart(rd.build_radar(series, height=400), width='stretch')

    lead_score = rd.weighted_geometric_score(row, config=cfg, use_real_docking=use_real)
    ref_score = rd.weighted_geometric_score(ref_row, config=cfg, use_real_docking=use_real)
    c1, c2 = st.columns(2)
    c1.metric(
        "Ağırlıklı geometrik skor",
        fmt(lead_score, 3),
        delta=fmt(lead_score - ref_score, 3) if np.isfinite(ref_score) else None,
        help="Yukarıdaki beş eksenin ödül ağırlıklarıyla geometrik ortalaması. Delta: Erlotinib'e göre.",
    )
    gap = rd.surrogate_gap(row)
    c2.metric(
        "Vekil fazlası",
        fmt(gap, 3),
        help=(
            "d_docking − d_real_docking. Pozitifse vekil, gerçek kenetlenmenin "
            "verdiğinden fazlasını vaat etmiş demektir."
        ),
    )
    if np.isfinite(gap) and gap > 0.15:
        st.warning(
            f"Kenetlenme vekili bu molekül için gerçeğin {gap:.3f} desirability "
            f"üzerinde vaat vermiş. Adım 10'un B4 bulgusuyla aynı yöndedir."
        )


# ---------------------------------------------------------------------------
# Evidence tabs
# ---------------------------------------------------------------------------
st.markdown("---")
tab_phys, tab_bio, tab_potency, tab_novel, tab_chem, tab_all = st.tabs(
    ["Fiziksel geçerlilik", "Biyolojik etkileşim", "Tahmini potens",
     "Özgünlük", "Kimyasal kimlik", "Top-10 tablosu"]
)

with tab_phys:
    st.markdown("#### PoseBusters — 22 fiziksel test")
    checks = da.posebusters_checks(row)
    n_pass = int((checks["result"] == "pass").sum())
    n_fail = int((checks["result"] == "FAIL").sum())
    n_na = int((checks["result"] == "not applicable").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Geçti", n_pass)
    c2.metric("Kaldı", n_fail)
    c3.metric("Uygulanamadı", n_na)

    failed = str(row.get("posebusters_failed_checks") or "").strip()
    if failed and failed.lower() != "nan":
        st.error(f"Başarısız testler: `{failed}`")
    else:
        st.success("Bu poz uygulanabilir fiziksel testlerin tamamını geçti.")

    st.dataframe(
        checks.style.map(
            lambda v: f"color:{GOOD}" if v == "pass" else (f"color:{BAD};font-weight:600" if v == "FAIL" else f"color:{MUTED}"),
            subset=["result"],
        ),
        width='stretch',
        hide_index=True,
        height=430,
    )

with tab_bio:
    st.markdown("#### ProLIF — etkileşim parmak izi")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Temas edilen kalıntı", int(row.get("prolif_total_residues_contacted", 0)))
    c2.metric("Toplam etkileşim", int(row.get("prolif_total_interactions", 0)))
    c3.metric("Arka cep teması", int(row.get("prolif_back_pocket_contacts", 0)))
    c4.metric(
        "IFP Tanimoto (Erlotinib)",
        fmt(row.get("prolif_ifp_tanimoto_erlotinib"), 3),
        help="1.0 = Erlotinib ile birebir aynı etkileşim deseni.",
    )

    contacts = da.prolif_contacts(row)
    if contacts.empty:
        st.info("ProLIF bu poz için kayıtlı temas bulmadı.")
    else:
        st.dataframe(contacts, width='stretch', hide_index=True)

    hinge_bits = {
        "H-bağı var": bool(row.get("prolif_hinge_hbond", False)),
        "Ligand akseptör": bool(row.get("prolif_hinge_acceptor", False)),
        "Ligand donör": bool(row.get("prolif_hinge_donor", False)),
        "Çift dişli": bool(row.get("prolif_hinge_bidentate", False)),
        "Kapı bekçisi teması": bool(row.get("prolif_gatekeeper_contact", False)),
    }
    st.markdown(
        "**Menteşe profili:** " + "".join(verdict_chip(k, v) for k, v in hinge_bits.items()),
        unsafe_allow_html=True,
    )

    ref_contacts = str(ref_row.get("prolif_contact_summary") or "")
    st.caption(f"Karşılaştırma — {da.REFERENCE_ROWS[ref_id]}: `{ref_contacts}`")

with tab_potency:
    st.markdown("#### Tahmini potens, ölçülmüş potensin yanında")
    ref_dist = _potency_reference()
    predicted = float(row.get("pic50_mean", float("nan")))
    lcb = float(row.get("pic50_lcb", float("nan")))
    sigma = float(row.get("pic50_std", float("nan")))
    pct = _potency_percentile(predicted) if np.isfinite(predicted) else float("nan")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tahmin (pIC50)", fmt(predicted))
    c2.metric("Topluluk σ", fmt(sigma))
    c3.metric("LCB (μ − βσ)", fmt(lcb))
    c4.metric(
        "Ölçülmüş aktiflerin yüzdesi",
        f"%{pct:.1f}" if np.isfinite(pct) else "—",
        help="Bu tahminin üstünde kaldığı, deneysel olarak ölçülmüş EGFR aktiflerinin oranı.",
    )

    st.caption(
        f"Karşılaştırma tabanı: ChEMBL'den küratörlenmiş {int(ref_dist['n']):,} EGFR ölçümü — "
        f"medyan {ref_dist['median']:.2f}, %90 dilim {ref_dist['p90']:.2f}, "
        f"%99 dilim {ref_dist['p99']:.2f}, en yüksek {ref_dist['max']:.2f}."
    )

    if np.isfinite(predicted) and predicted > ref_dist["p99"]:
        st.warning(
            f"**Bu tahmin ölçülmüş aktiflerin %99 dilimi olan {ref_dist['p99']:.2f}'in üzerinde.** "
            f"Topluluğun bu bantta öğrenecek çok az örneği var, dolayısıyla buradaki bir sayı "
            f"aşağıdaki bantlardaki kadar güvenilir değildir. Adım 10, üretken koşuların potens "
            f"modelini tam da bu ince üst kuyruğa ittiğini gösterdi. "
            f"Bu molekülü destekleyen asıl kanıt tahmini potensi değil, **fiziksel** kanıttır: "
            f"PoseBusters, MET769 menteşe bağı ve gerçek GNINA afinitesi."
        )
    elif np.isfinite(predicted) and predicted > ref_dist["p90"]:
        st.info(
            f"Tahmin, ölçülmüş aktiflerin %90 dilimi olan {ref_dist['p90']:.2f}'in üzerinde ama "
            f"%99 diliminin ({ref_dist['p99']:.2f}) altında — topluluğun hâlâ makul örneğe sahip olduğu bant."
        )
    else:
        st.success("Tahmin, eğitim dağılımının yoğun bölgesinde.")

    st.markdown(
        f"<div style='font-size:13px;color:{MUTED}'>LCB, ödülün potens bileşenidir: "
        f"μ'den belirsizlik cezası düşülmüş hali. Aradaki fark "
        f"(<b>{fmt(predicted - lcb)}</b>) topluluğun bu molekül hakkındaki anlaşmazlığıdır — "
        f"büyükse model emin değil demektir.</div>",
        unsafe_allow_html=True,
    )

with tab_novel:
    st.markdown("#### Özgünlük kapıları")
    cut = float(cfg["validation"]["novelty_max_tanimoto"])
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Eğitim setine en yakın",
        fmt(row.get("max_train_tanimoto"), 3),
        delta=f"eşik {cut:.2f}",
        delta_color="off",
    )
    c2.metric("Erlotinib'e Tanimoto", fmt(row.get("tanimoto_to_erlotinib"), 3))
    c3.metric("Butina kümesi", int(row.get("validated_butina_cluster", -1)))

    if bool(row.get("is_novel", False)):
        st.success(
            f"Eğitim kütüphanesindeki en yakın moleküle Tanimoto benzerliği "
            f"{fmt(row.get('max_train_tanimoto'), 3)} < {cut:.2f}. Bu molekül "
            f"eğitim verisinin kopyası değil."
        )
    else:
        st.error("Özgünlük kapısından geçmedi.")

    st.markdown("**Murcko iskeleti**")
    st.code(str(row.get("scaffold", "")), language="text")
    st.markdown("**Genel (grafik) iskelet**")
    st.code(str(row.get("generic_scaffold", "")), language="text")

with tab_chem:
    st.markdown("#### Kimyasal kimlik")
    cc1, cc2 = st.columns([1.0, 1.0], gap="large")
    with cc1:
        st.markdown("**Bizim molekülümüz**")
        embed_html(
            f"<div style='background:#0b1220;border-radius:10px;padding:6px'>{mol_to_svg(lead_mol)}</div>",
            height=250,
        )
        st.code(str(row.get("canonical_smiles", "")), language="text")
    with cc2:
        st.markdown("**Erlotinib (AQ4)**")
        embed_html(
            f"<div style='background:#0b1220;border-radius:10px;padding:6px'>{mol_to_svg(crystal)}</div>",
            height=250,
        )
        st.code(str(target["reference_drug_smiles"]), language="text")

    props = pd.DataFrame(
        [
            ("Molekül ağırlığı", fmt(row.get("molecular_weight"), 1), fmt(ref_row.get("molecular_weight"), 1)),
            ("Ağır atom", str(int(row.get("heavy_atoms", 0))), str(int(ref_row.get("heavy_atoms", 0) or 0))),
            ("Dönebilir bağ", str(int(row.get("rotatable_bonds", 0))), str(int(ref_row.get("rotatable_bonds", 0) or 0))),
            ("QED", fmt(row.get("qed")), fmt(ref_row.get("qed"))),
            ("SA skoru", fmt(row.get("sa_score")), fmt(ref_row.get("sa_score"))),
            ("Tahmini pIC50", fmt(row.get("pic50_mean")), fmt(ref_row.get("pic50_mean"))),
            ("pIC50 LCB", fmt(row.get("pic50_lcb")), fmt(ref_row.get("pic50_lcb"))),
            ("GNINA CNNaffinity", fmt(row.get("mode1_cnn_affinity")), fmt(ref_row.get("mode1_cnn_affinity"))),
            ("Vina (kcal/mol)", fmt(row.get("mode1_vina_kcal")), fmt(ref_row.get("mode1_vina_kcal"))),
            ("hERG güvenli P", fmt(row.get("admet_herg_safe")), fmt(ref_row.get("admet_herg_safe"))),
            ("DILI güvenli P", fmt(row.get("admet_dili_safe")), fmt(ref_row.get("admet_dili_safe"))),
            ("PAINS", "evet" if bool(row.get("pains")) else "hayır", "evet" if bool(ref_row.get("pains")) else "hayır"),
        ],
        columns=["Özellik", "Bizim molekülümüz", da.REFERENCE_ROWS[ref_id]],
    )
    st.dataframe(props, width='stretch', hide_index=True)

with tab_all:
    st.markdown("#### Kemotipçe çeşitli Top-10 doğrulanmış lider")
    cols = [
        "validated_rank", "mol_id", "campaign", "mode1_cnn_affinity", "mode1_vina_kcal",
        "pic50_mean", "pic50_lcb", "qed", "sa_score", "max_train_tanimoto",
        "tanimoto_to_erlotinib", "prolif_hinge_hbond", "posebusters_pass_all",
        "is_physics_consistent", "validated_butina_cluster", "validated_lead_ranking_score",
    ]
    cols = [c for c in cols if c in leads.columns]
    st.dataframe(
        leads[cols].style.format(
            {
                "mode1_cnn_affinity": "{:.3f}", "mode1_vina_kcal": "{:.3f}",
                "pic50_mean": "{:.3f}", "pic50_lcb": "{:.3f}", "qed": "{:.3f}",
                "sa_score": "{:.3f}", "max_train_tanimoto": "{:.3f}",
                "tanimoto_to_erlotinib": "{:.3f}", "validated_lead_ranking_score": "{:.4f}",
            }
        ),
        width='stretch',
        hide_index=True,
    )

    tables = _step10()
    if "beta" in tables:
        st.markdown("#### Adım 10 — bu liderleri üreten yapılandırmanın bağlamı")
        st.caption(
            "LCB belirsizlik cezası β arttıkça ödül hilesi tek yönlü düşer. "
            "Aşağıdaki tablo Adım 10'un mühürlü ablasyon matrisinden okunur."
        )
        beta = tables["beta"]
        show = [c for c in ("beta", "n_seeds", "Reward hacking", "Reward hacking (best pose)",
                            "Predicted pIC50 (mean)", "GNINA CNNaff", "ProLIF MET769 (of Top-K)",
                            "Novelty") if c in beta.columns]
        st.dataframe(beta[show], width='stretch', hide_index=True)

st.markdown("---")
st.caption(
    "Kaynaklar: `results/step9_validated_top10.csv`, "
    "`results/step9_validation_all_poses.csv`, `results/step9_validation_metrics.json`, "
    "`data/structures/top10_validated_poses/*.sdf`, `data/structures/1M17_receptor_clean.pdb`, "
    "`results/step10_beta_sensitivity.csv`. Bu arayüz yalnızca okur."
)
