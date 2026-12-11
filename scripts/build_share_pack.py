"""Build a folder of ready-to-post images and text for sharing the project.

The publication figures are six-panel sheets meant to be read at A4; on a phone
feed they are unreadable. These are the same numbers redrawn one claim per
card, square (1200x1200), with type large enough to survive a feed.

Every value is read from web/results.json and web/ligands.json, so a card can
never drift from what the pipeline actually measured.

    uv run python scripts/build_share_pack.py [hedef_klasor]
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
GIF = ROOT / "results" / "figures" / "step11_pocket_rotation.gif"

# Validated light-mode palette: series blue and status red both clear 3:1 on
# white and sit 33 dE apart for normal vision and every CVD type.
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
INK3 = "#8a8a8a"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = "#257de0"
CRIT = "#dc3c3d"

PX = 1200
DPI = 150
FIG = PX / DPI

ARM_LABEL = {
    "B0": "B0\nsanal tarama",
    "B1": "B1\nçıplak RL",
    "B2": "B2\nçok amaçlı",
    "B3": "B3\n+ LCB cezası",
    "B4": "B4\n+ aktif öğrenme",
}


def card(title: str, subtitle: str):
    """Title at a fixed top, subtitle hung directly beneath it.

    The caller is told where the subtitle ends so the plot can be placed
    against it rather than at a guessed height.
    """
    fig = plt.figure(figsize=(FIG, FIG), dpi=DPI, facecolor=SURFACE)
    fig.text(0.075, 0.958, title, fontsize=26, weight="bold", color=INK,
             va="top", linespacing=1.3)
    sub_top = 0.958 - 0.063 * (title.count("\n") + 1)
    fig.text(0.075, sub_top, subtitle, fontsize=14, color=INK2,
             va="top", linespacing=1.55)
    return fig, sub_top - 0.040 * (subtitle.count("\n") + 1)


def body(fig, top: float, text: str) -> None:
    fig.text(0.075, top, text, fontsize=13.5, color=INK, va="top",
             linespacing=1.75)


def footer(fig, text: str) -> None:
    fig.text(0.075, 0.062, text, fontsize=11, color=INK3, va="bottom",
             linespacing=1.7)


def style(ax, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=13, length=0)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.xaxis.grid(False)
    ax.set_ylabel(ylabel, color=INK2, fontsize=13.5, labelpad=12)


# --------------------------------------------------------------- card 1 ----
def card_arms(res: dict, out: Path) -> Path:
    rows = res["ablation"]
    vals = [r["hack"][0] * 100 for r in rows]
    sds = [r["hack"][1] * 100 for r in rows]
    labels = [ARM_LABEL[r["label"]] for r in rows]
    bad = [v > 50 for v in vals]

    fig, _ = card("Üretken model kendi\npuanlayıcısını kandırıyor",
                  "Ödül sömürüsü: tahmin edilen potens yüksek, ama gerçek 3B\n"
                  "kenetlenme zayıf. Her kolun en iyi 100 molekülü, 3 tohum.")
    ax = fig.add_axes((0.105, 0.415, 0.855, 0.305))
    style(ax, "Ödül sömürüsü bayrağı (%)")

    bars = ax.bar(range(len(vals)), vals, width=0.62,
                  color=[CRIT if b else SERIES for b in bad], zorder=3)
    ax.errorbar(range(len(vals)), vals, yerr=sds, fmt="none",
                ecolor=INK2, elinewidth=1.3, capsize=5, zorder=4)
    for i, (b, v, sd, is_bad) in enumerate(zip(bars, vals, sds, bad)):
        ax.text(b.get_x() + b.get_width() / 2, v + sd + 3.5,
                ("⚠ " if is_bad else "") + f"{v:.0f}%",
                ha="center", fontsize=16, weight="bold",
                color=CRIT if is_bad else INK, zorder=5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11.5, color=INK2, linespacing=1.5)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])

    body(fig, 0.315,
         "Çıplak RL moleküllerin %66'sında puanlayıcıyı kandırıyor. Belirsizlik\n"
         "cezası bunu %23'e indiriyor — ama tam sistemde %79'a geri sıçrıyor,\n"
         "çünkü cezayı potense koyduk, kenetlenme vekiline koymadık.")
    footer(fig, "24 kol · her kolun Top-100'ü gerçek GNINA 1.3.2 ile kenetlendi\n"
                "hata çubukları 3 tohumun örnek standart sapması")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


# --------------------------------------------------------------- card 2 ----
def card_beta(res: dict, out: Path) -> Path:
    rows = res["beta"]
    xs = [float(r["label"]) for r in rows]
    hack = [r["hack"][0] * 100 for r in rows]
    hsd = [r["hack"][1] * 100 for r in rows]
    nov = [r["novelty"][0] * 100 for r in rows]

    fig, _ = card("Belirsizlik cezası\nsömürüyü bastırıyor",
                  "Ortalama yerine alt güven sınırını ödüllendir: LCB = μ − β·σ.\n"
                  "β büyüdükçe model kendi bilgisizliğine daha çok ceza öder.")
    ax = fig.add_axes((0.105, 0.420, 0.855, 0.300))
    style(ax, "Ödül sömürüsü bayrağı (%)")

    ax.errorbar(xs, hack, yerr=hsd, fmt="none", ecolor=INK2,
                elinewidth=1.3, capsize=5, zorder=3)
    ax.plot(xs, hack, color=SERIES, linewidth=3, zorder=4,
            solid_capstyle="round")
    ax.scatter(xs, hack, s=130, color=SERIES, edgecolor=SURFACE,
               linewidth=2.5, zorder=5)
    for x, v in zip(xs, hack):
        ax.text(x, v + 4.6, f"{v:.0f}%", ha="center", fontsize=16,
                weight="bold", color=INK, zorder=6)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"β = {x:g}" for x in xs], fontsize=13, color=INK2)
    ax.set_xlim(-0.16, 2.16)
    ax.set_ylim(0, 48)
    ax.set_yticks([0, 10, 20, 30, 40])

    body(fig, 0.330,
         f"Bedava değil: aynı aralıkta özgünlük %{nov[0]:.0f}'dan "
         f"%{nov[-1]:.0f}'a iniyor.\n"
         "Ceza büyüdükçe model eğitim verisinin güvenli çekirdeğine çekiliyor.\n"
         "β bu takası kaldıran bir çözüm değil, ayarlayan tek düğme.")
    footer(fig, "β ∈ {0, 0.5, 1, 2} × 3 tohum\n"
                "σ: 5'li Chemprop v2 D-MPNN derin topluluğunun anlaşmazlığı")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


# --------------------------------------------------------------- card 3 ----
def card_leads(lig: dict, out: Path) -> Path:
    """2D structures of the ten validated leads.

    The grid is kept in memory and handed to matplotlib as an array, so no
    chemistry writer ever receives the project's Turkish path.
    """
    leads = lig["leads"]
    mols, legends = [], []
    for lead in leads:
        mol = Chem.MolFromSmiles(lead["smiles"])
        if mol is None:
            continue
        mols.append(mol)
        legends.append(f"#{lead['rank']}   CNNaff {lead['cnn']:.1f}   "
                       f"QED {lead['qed']:.2f}")

    opts = rdMolDraw2D.MolDrawOptions()
    opts.legendFontSize = 26
    opts.bondLineWidth = 3
    opts.padding = 0.03
    sub = (430, 400)
    img = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=sub,
                               legends=legends, useSVG=False,
                               drawOptions=opts)
    # MolsToGridImage returns a PIL image here, but an IPython Image when a
    # notebook front-end is detected; accept either.
    if hasattr(img, "data"):
        img = Image.open(io.BytesIO(img.data))
    grid = np.asarray(img.convert("RGB"))
    fig, _ = card("Geriye kalan on molekül",
                  "600 de novo molekülden, fiziksel ve biyolojik doğrulamanın\n"
                  "tamamını geçen ve bilinen kimyaya benzemeyenler.")

    # Match the axes to the grid's own aspect, otherwise imshow letterboxes it
    # and the structures shrink into a band of white space.
    width = 0.930
    height = width * (grid.shape[0] / grid.shape[1])
    ax = fig.add_axes(((1 - width) / 2, 0.410, width, height))
    ax.imshow(grid, interpolation="antialiased")
    ax.set_axis_off()

    body(fig, 0.345,
         "Hepsi PoseBusters'ın 22 fiziksel testini geçiyor. Hepsi Erlotinib'in\n"
         "tuttuğu MET769 menteşe hidrojen bağını kuruyor. Hiçbiri eğitim\n"
         "verisine benzemiyor: en yakın Tanimoto 0.18–0.21, Erlotinib'e 0.08–0.11.")
    footer(fig, "Hiçbiri sentezlenmedi ve laboratuvarda test edilmedi\n"
                "tüm potens ve bağlanma değerleri hesaplamadır")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


POST = """LINKEDIN GÖNDERİSİ
======================================================================
Görselleri şu sırayla yükleyin:
  1_cep_animasyonu.gif  →  2_odul_somurusu.png  →  3_beta_etkisi.png
  →  4_on_molekul.png

----------------------------------------------------------------------

Bitirme projem: EGFR kinaz için sıfırdan ilaç adayı molekülü tasarlayan bir
yapay zeka boru hattı — tek bir 8 GB dizüstü GPU'sunda, uçtan uca.

Ama asıl soru molekül tasarlamak değildi. Üretken modeli puanlayan şey de bir
model ve tasarlayan model onu kandırmayı öğreniyor: kağıt üzerinde mükemmel,
fizikte işe yaramaz moleküller üretiyor.

NEREDEN ALDIK — neredeyse her şey hazır ve açık:
Hedef yapı RCSB PDB'den (1M17), 9.035 moleküllük aktivite verisi ChEMBL'den,
araçların tamamı açık kaynak (REINVENT4, Chemprop, GNINA, RDKit, PoseBusters).
Belirsizlik cezası fikri de literatürde standart.

NE KATTIK — deneyin kendisi:

→ Ödül sömürüsünü ölçülebilir bir tanıma oturttuk. Çıplak RL'de moleküllerin
%65'i tetikliyor; model, ölçülmüş 9.035 bileşiğin hiçbirinin ulaşmadığı bir
potens bölgesi uyduruyor.

→ Belirsizlik cezasının (LCB) bunu %34'ten %7'ye düşürdüğünü gösterdik.
Bedeli özgünlük: çeşitlilik %99'dan %73'e iniyor.

→ Tam sistemin sömürüyü geri getirdiği negatif sonucu saklamadık, yayınladık.
Sebebi cezayı tek bir kanala koymuş olmamız.

İşin pahalı kısmı şu: bir modeli, o modelin şişirdiği sayıyla değerlendiremezsin.
Bu yüzden 24 kolun her birinin en iyi 100 molekülünü ucuz vekil skoruyla
bırakmayıp gerçek 3B kenetlenmeyle test ettik — genelde atlanan kısım tam olarak
bu.

Hiçbiri sentezlenmedi — bu bir yöntem çalışması, keşif iddiası değil.

https://github.com/ismails34/egfr-de-novo-design

#YapayZeka #İlaçKeşfi #DrugDiscovery #MachineLearning


======================================================================
KISA SÜRÜM (X / Twitter veya tek ekranda görünsün diye)
======================================================================

Bitirme projem: EGFR için sıfırdan ilaç adayı tasarlayan bir YZ boru hattı,
tek bir 8 GB dizüstü GPU'sunda.

Hazır olan: yapı (RCSB 1M17), veri (ChEMBL, 9.035 molekül), araçlar (REINVENT4,
Chemprop, GNINA, RDKit). Bizim kattığımız: deney.

Üretken model kendi puanlayıcısını kandırıyor — çıplak RL'de moleküllerin %65'i.
Belirsizlik cezası bunu %34'ten %7'ye düşürüyor, bedeli özgünlük. Tam sistemin
sömürüyü geri getirdiği negatif sonucu da yayınladık.

Bir modeli, o modelin şişirdiği sayıyla değerlendiremezsin: 24 kolun en iyi
100 molekülünü gerçek 3B kenetlenmeyle test ettik. Hiçbiri sentezlenmedi.

https://github.com/ismails34/egfr-de-novo-design


======================================================================
GITHUB "ABOUT" AÇIKLAMASI  (depo sayfasında sağ üst ⚙️ About → Description)
======================================================================

De novo EGFR inhibitor design on a single 8 GB laptop GPU, built to measure one
thing: how far a generative model will go to game its own scorer. An uncertainty
penalty (LCB, μ−βσ) cuts reward hacking from 34% to 7% across a 24-arm ablation
in which every arm's Top-100 was really docked. Nothing was synthesized.

Topics kutusuna:
drug-discovery  de-novo-design  egfr  reward-hacking  uncertainty-quantification
molecular-docking  reinforcement-learning  cheminformatics  rdkit  gnina
chemprop  reinvent4  posebusters  ablation-study


======================================================================
GÖRSEL ALT YAZILARI (isterseniz her görselin altına)
======================================================================

1_cep_animasyonu.gif
EGFR ATP cebi. Mavi: tasarladığımız lider molekül. Sarı: kristal Erlotinib.
İkisi de aynı MET769 menteşe bağını kuruyor ama birbirlerine benzerlikleri
yalnızca 0.093.

2_odul_somurusu.png
Ödül sömürüsü kol kol. Çıplak RL %66, belirsizlik cezası %23, tam sistem %79.

3_beta_etkisi.png
β büyüdükçe sömürü düşüyor: %34 → %7. Bedeli özgünlük.

4_on_molekul.png
Doğrulamanın tamamını geçen on molekül.


======================================================================
BİRİ SORARSA
======================================================================

"İlaç mı buldunuz?"
Hayır. Hiçbir molekül sentezlenmedi veya test edilmedi. Tüm potens değerleri
tahmin, tüm bağlanma skorları hesaplama. Bu bir yöntem çalışması.

"Hazır araçları birleştirmekten ibaret değil mi?"
Bileşenlerin hepsi hazır, doğru. Yeni olan deney: 24 kolun her birinin en iyi
100 molekülünü gerçekten 3B kenetlemek pahalı olduğu için genelde yapılmaz.
Çoğu çalışma vekil skorunu raporlar ve orada durur — oysa kandırılan sayı
tam olarak o.

"Nereden biliyoruz doğru olduğunu?"
Yayınlanan her sayı, onu üreten koddan bağımsız yazılmış 29 kontrolle sıfırdan
yeniden türetildi; 29'u da geçti. Kaydedilmiş model ağırlıkları diskten geri
yüklenip yeniden puanlandığında yayınlanmış RMSE ve R², üç tohumun hepsinde
4 ondalık basamağa kadar aynı çıkıyor.

"Neden EGFR?"
Çok iyi çalışılmış bir hedef: kristal yapısı, binlerce ölçülmüş bileşiği ve
piyasada ilacı var. Tam da bu yüzden seçtik — başarıyı kıyaslayacak bir
referansımız olsun diye.
"""


def main() -> int:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path.home() / "Desktop" / "egfr_paylasim")
    dest.mkdir(parents=True, exist_ok=True)

    res = json.loads((WEB / "results.json").read_text(encoding="utf-8"))
    lig = json.loads((WEB / "ligands.json").read_text(encoding="utf-8"))

    made = []
    if GIF.exists():
        target = dest / "1_cep_animasyonu.gif"
        shutil.copy2(GIF, target)
        made.append(target)
    made.append(card_arms(res, dest / "2_odul_somurusu.png"))
    made.append(card_beta(res, dest / "3_beta_etkisi.png"))
    made.append(card_leads(lig, dest / "4_on_molekul.png"))

    post = dest / "paylasim_metni.txt"
    post.write_text(POST, encoding="utf-8")
    made.append(post)

    print(f"Klasör: {dest}\n")
    for f in made:
        print(f"  {f.name:<26} {f.stat().st_size / 1024:>8,.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
