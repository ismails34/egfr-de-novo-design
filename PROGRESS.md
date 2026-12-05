# Proje İlerleme ve Devir Teslim Tablosu (`PROGRESS.md`)

**Güncel Durum:** `Adım 1` tamamlandı -> **Sıradaki: `Adım 2` (Claude Code)**

| Adım | Sorumlu | Durum | Özet / Çıktılar |
| :--- | :--- | :--- | :--- |
| **Adım 1** | Antigravity | `[x]` Tamamlandı | Proje klasör iskeleti, `configs/experiment.yaml`, `src/utils/paths.py` (ASCII köprüsü), `src/utils/config.py`, `CLAUDE.md`, `AGENTS.md`, birim test şablonu ve `git` başlatıldı. |
| **Adım 2** | Claude Code | `[ ]` **SIRADAKİ** | Python/`uv` ortam kurulumu (`pyproject.toml`, `pytest` çalıştırma) + `PDB: 1M17` indirme, temizleme, `AQ4` (Erlotinib) ayırma, `MET769` kontrolü ve `data/structures/1M17_box.json` üretimi. |
| **Adım 3** | Antigravity | `[ ]` Bekliyor | 3B kenetlenme motoru (`GNINA` WSL2 / `Vina` fallback) + `1M17` Erlotinib Redocking testi (`RMSD < 2.0 Å`). |
| **Adım 4** | Claude Code | `[ ]` Bekliyor | `ChEMBL` EGFR (`CHEMBL203`) veri çekme, kürasyon, `Bemis-Murcko` iskelet bölme (3 seed) ve `B0` baseline. |
| **Adım 5** | Antigravity | `[ ]` Bekliyor | 5'li `Chemprop v2` D-MPNN Ensemble eğitimi, belirsizlik kalibrasyonu ve `LCB` çıkarım modülü. |
| **Adım 6** | Claude Code | `[ ]` Bekliyor | Çok-amaçlı skorlayıcı (`QED + SA + ADMET + PAINS`) + başlangıç 400 molekül kenetlenmesi ve Kenetlenme Vekili eğitimi. |
| **Adım 7** | Antigravity | `[ ]` Bekliyor | `REINVENT4` üretken RL + Murcko çeşitlilik hafızası + özel ödül köprüsü (`B1`, `B2`, `B3`) + VRAM telemetrisi. |
| **Adım 8** | Claude Code | `[ ]` Bekliyor | 3-Turlu Aktif Öğrenme Köprüsü (`400 + 3x200 = 1.000` bütçe; Tam Sistem `B4`). |
| **Adım 9** | Antigravity | `[ ]` Bekliyor | `PoseBusters` (18 fiziksel test) + `ProLIF` (`MET769` H-bağı) + Tanimoto `< 0.40` yenilik doğrulaması. |
| **Adım 10** | Claude Code | `[ ]` Bekliyor | Tam Ablasyon Matrisi (`B0–B4 x 3 Seed`) + `beta` duyarlılık analizi ve karşılaştırma grafikleri. |
| **Adım 11** | Antigravity | `[ ]` Bekliyor | İnteraktif 3B Karar Destek Arayüzü (`Streamlit` + `Py3Dmol`: Erlotinib vs. Top-10 yeni molekül). |
| **Adım 12** | Claude Code | `[ ]` Bekliyor | Bağımsız tekrarlanabilirlik denetimi, istatistiksel özet (`mean ± std`), `README.md` ve tez/makale raporu. |

---

## Adım Günlüğü (Changelog)

### Adım 1 — Antigravity (2026-12-06)
- **Yapılanlar:**
  - `configs/experiment.yaml` oluşturuldu (`1M17`, `AQ4`, `MET769`/`MET793`, `CHEMBL203`, `seeds=[42, 1337, 2026]`, `beta=[0.0, 0.5, 1.0, 2.0]`, `N=1000` kenetlenme bütçesi, `B0..B4` ablasyon tanımları).
  - `src/utils/paths.py` ile Türkçe karakterli/boşluklu Windows yollarını (`C:\Users\VİCTUS\Desktop\ilaç keşfi projesi`) C++ kimya araçları için güvenli `C:/Users/Public/egfr_de_novo_work` dizinine köprüleyen yardımcı fonksiyonlar (`stage_to_ascii`, `sync_from_ascii`, `to_wsl_path`) yazıldı.
  - `src/utils/config.py` merkezi YAML yükleyicisi ve `tests/test_config_and_paths.py` birim testleri eklendi.
  - Modüler dizin iskeleti (`src/{data,docking,models,scoring,rl,active_learning,validation,ui}`, `data/{raw,processed,structures}`, `results`) kuruldu.
  - `CLAUDE.md` ve `AGENTS.md` ile iki yapay zekanın çakışmasız çalışma anayasası tanımlandı.
- **Claude Code İçin Notlar (`Adım 2`):**
  - Sistemde şu an henüz `uv` / `conda` / gerçek Python kurulu değil (yalnızca Windows Store `python.exe` taslağı var) ve WSL2 henüz yüklü değil.
  - `Adım 2`'de `uv` kurup (`pyproject.toml` + `.venv` veya `uv run`) temel bilimsel paketleri (`pyyaml`, `pytest`, `requests`, `numpy`, `pandas`, `rdkit`, `biopython` / `pdbfixer`) kurarak başlayabilir, önce `tests/test_config_and_paths.py` testlerini çalıştırıp doğrulayabilir, ardından `1M17` PDB indirme/temizleme, `AQ4` referans ligand ayırma ve `data/structures/1M17_box.json` üretimi adımını tamamlayabilirsin.
  - C++ tabanlı `RDKit` dosya yazma/okuma çağrılarında mutlaka `src/utils/paths.py` içindeki `ASCII_WORK_DIR` köprüsünü kullan!
