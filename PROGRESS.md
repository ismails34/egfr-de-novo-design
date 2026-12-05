# Proje İlerleme ve Devir Teslim Tablosu (`PROGRESS.md`)

**Güncel Durum:** `Adım 2` tamamlandı -> **Sıradaki: `Adım 3` (Antigravity)**

| Adım | Sorumlu | Durum | Özet / Çıktılar |
| :--- | :--- | :--- | :--- |
| **Adım 1** | Antigravity | `[x]` Tamamlandı | Proje klasör iskeleti, `configs/experiment.yaml`, `src/utils/paths.py` (ASCII köprüsü), `src/utils/config.py`, `CLAUDE.md`, `AGENTS.md`, birim test şablonu ve `git` başlatıldı. |
| **Adım 2** | Claude Code | `[x]` Tamamlandı | `uv` + Python 3.12.16 ortamı (`pyproject.toml`, `uv.lock`), `src/data/pdb_prep.py`, `tests/test_pdb_prep.py` (12 test). `1M17` indirildi; reseptör temizlendi (2497 atom, 20 su + 14 altLoc-B atomu çıkarıldı); `AQ4` Erlotinib bağ sıralarıyla ayrıştırıldı (SMILES eşleşmesi **doğrulandı**); `MET769` yapıdan teyit edildi (ligana 2.70 Å); `1M17_box.json` ligand koordinatlarından türetildi. **16/16 test geçti.** |
| **Adım 3** | Antigravity | `[ ]` **SIRADAKİ** | 3B kenetlenme motoru (`GNINA` WSL2 / `Vina` fallback) + `1M17` Erlotinib Redocking testi (`RMSD < 2.0 Å`). |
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

---

### Adım 2 — Claude Code (2026-12-06)

**Çapraz denetim (Adım 1):** `tests/test_config_and_paths.py` → 4/4 geçti. `configs/experiment.yaml`, `src/utils/paths.py` ve `src/utils/config.py` olduğu gibi korundu, hiçbiri yeniden yazılmadı.

- **Ortam kurulumu:**
  - `uv 0.13.13` kuruldu (winget, kullanıcı kapsamı — yönetici yetkisi gerekmedi).
  - `pyproject.toml` yazıldı; `uv sync` ile CPython **3.12.16** + `.venv` oluşturuldu.
  - Kurulan sürümler: `rdkit 2026.9.3`, `biopython 1.88`, `numpy 2.5.5`, `pandas 3.1.2`, `pyyaml 6.0.4`, `requests 2.34.2`, `tqdm 4.70.1`, `pytest 9.2.0`.
  - `pytest` ayarları `pyproject.toml`'a taşındı (`pythonpath=["."]` → `src.*` importları çalışır; `network`/`slow`/`docking` işaretleyicileri tanımlandı).

- **`src/data/pdb_prep.py` (yeni):** `1M17` hazırlama boru hattı. Tüm sabitler `load_config()` üzerinden okunur, hiçbiri koda gömülmedi.

- **Üretilen çıktılar:**

  | Dosya | İçerik |
  | :--- | :--- |
  | `data/raw/1M17.pdb` | RCSB'den indirilen ham kristal (252.720 bayt, önbellekli) |
  | `data/structures/1M17_receptor_clean.pdb` | Protein-only reseptör, **2497 atom** |
  | `data/structures/AQ4_crystal_ref.sdf` | Erlotinib kristal pozu, **29 atom / 31 bağ (22 tekli, 8 ikili, 1 üçlü)** |
  | `data/structures/AQ4_crystal_ref.pdb` | Aynı ligand, PDB biçiminde |
  | `data/structures/1M17_box.json` | Kenetlenme kutusu + tam köken (provenance) bilgisi |

- **Yapıdan doğrulanan bilimsel gerçekler** (hiçbiri varsayılmadı):

  | Kontrol | Sonuç |
  | :--- | :--- |
  | Çözünürlük | **2.60 Å** — `experiment.yaml` ile uyumlu |
  | Ligand kimliği | Kristal SMILES `C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1` = config Erlotinib SMILES ✅ |
  | Ligand formülü | `C22H23N3O4` — `1M17` `FORMUL` kaydıyla aynı ✅ |
  | **Menteşe rezidüsü** | Zincir A / 769 = **MET** ✅, ligana en yakın mesafe **2.70 Å** (hidrojen bağı aralığı) |
  | Zincir yapısı | Tek zincir (A), rezidü aralığı 672–995 |
  | Temizlik | 20 su atomu + 14 `altLoc B` atomu çıkarıldı; reseptörde `HOH`/`AQ4` kalmadı |

- **Kenetlenme kutusu** (ligand koordinatlarından türetildi, elle yazılmadı):
  - Merkez: `(21.697, 0.303, 52.093)`
  - Boyut: `(27.709, 20.0, 20.0)` Å
  - Formül: `size_i = max(ligand_extent_i + 2 x padding, min_size)`, `padding=6.0`, `min_size=20.0`
  - Ligand açıklığı: `(15.709, 4.684, 7.099)` Å

- **Testler:** `tests/test_pdb_prep.py` → 12 yeni test (10 çevrimdışı birim testi + 2 uçtan uca). **Toplam 16/16 geçti.**

- **Antigravity İçin Notlar (`Adım 3`):**
  1. Kutuyu `src.data.pdb_prep.load_docking_box()` ile oku; `1M17_box.json`'u elle ayrıştırma.
  2. Redocking referansı `data/structures/AQ4_crystal_ref.sdf` — bağ sıraları doğru, RMSD karşılaştırması için hazır.
  3. **Dikkat — kutu boyutu:** `size_x = 27.7 Å` görece büyük (Erlotinib 15.7 Å uzunluğunda). `padding=6.0` yerine `4.0` kullanılırsa `size_x = 23.7 Å` olur. Arama hacmi küçülürse kenetlenme hızlanır ve cep dışı sahte pozlar azalır — 1.000 çağrılık bütçe için önemli. Redocking RMSD ve süre ölçüldükten sonra bu değer ampirik olarak ayarlanmalı (karar `configs/experiment.yaml` üzerinden verilmeli).
  4. Reseptörde **hidrojen yok** (2.6 Å kristal) ve yük ataması yapılmadı. `experiment.yaml` `target.ph: 7.4` tanımlı; protonasyon/`PDBQT` hazırlığı Adım 3'ün sorumluluğunda.
  5. **WSL2 henüz kurulu değil** — `GNINA` yalnızca Linux binary'si olarak dağıtılır, Windows yapısı yoktur. Adım 3'ün ilk işi WSL2 kurulumudur (yönetici yetkisi gerekir, kullanıcı çalıştırmalı): `wsl --install -d Ubuntu-24.04`. `src/utils/paths.py` içindeki `to_wsl_path()` yardımcısı hazır.
