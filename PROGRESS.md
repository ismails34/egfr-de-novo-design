# Proje İlerleme ve Devir Teslim Tablosu (`PROGRESS.md`)

**Güncel Durum:** `Adım 12` tamamlandı -> **PROJE TAMAMLANDI (12/12)**

> Bağımsız tekrarlanabilirlik denetimi: **29/29 kontrol geçti**. Test paketi: **213/213**. Kâhin bütçesi: **1.000/1.000** mühürlü. Son rapor: `results/step12_final_report.md`.

| Adım | Sorumlu | Durum | Özet / Çıktılar |
| :--- | :--- | :--- | :--- |
| **Adım 1** | Antigravity | `[x]` Tamamlandı | Proje klasör iskeleti, `configs/experiment.yaml`, `src/utils/paths.py` (ASCII köprüsü), `src/utils/config.py`, `CLAUDE.md`, `AGENTS.md`, birim test şablonu ve `git` başlatıldı. |
| **Adım 2** | Claude Code | `[x]` Tamamlandı | `uv` + Python 3.12.16 ortamı (`pyproject.toml`, `uv.lock`), `src/data/pdb_prep.py`, `tests/test_pdb_prep.py` (12 test). `1M17` indirildi; reseptör temizlendi (2497 atom, 20 su + 14 altLoc-B atomu çıkarıldı); `AQ4` Erlotinib bağ sıralarıyla ayrıştırıldı (SMILES eşleşmesi **doğrulandı**); `MET769` yapıdan teyit edildi (ligana 2.70 Å); `1M17_box.json` ligand koordinatlarından türetildi. **16/16 test geçti.** |
| **Adım 3** | Antigravity | `[x]` Tamamlandı | `src/docking/receptor_prep.py` (`pH 7.4` protonasyon + kalıntı-gruplu `PDBQT`), `src/docking/gnina_runner.py` (`GNINA` WSL2 + `AutoDock Vina v1.2.7` fallback + bütçe koruması), `scripts/setup_wsl_gnina.sh`, kutu kalibrasyonu (`padding=4.0 Å` -> `23.709x20x20 Å`) ve 3-seed sıfırdan **Erlotinib Redocking** (`mean RMSD = 1.491 Å < 2.0 Å`, `mean Vina = -7.264 kcal/mol`, `3/3 PASS`). **24/24 test geçti.** |
| **Adım 4** | Claude Code | `[x]` Tamamlandı | `ChEMBL203` → 26.600 ham aktivite → **9.035 benzersiz molekül / 3.307 iskelet**. 16 aşamalı denetim izi, mutant tahlil ayıklama (−4.227), aykırı değer kırpma + kopya birleştirme, `QED`/`SA`/`PAINS`, 3 tohumlu `Bemis-Murcko` bölmesi (**sıfır sızıntı**) ve `B0` baseline. **51/51 test geçti.** |
| **Adım 5** | Antigravity | `[x]` Tamamlandı | `PyTorch 2.11+cu128` + `Chemprop 2.3.1` kuruldu. `src/models/potency_ensemble.py` ile ters-varyans etiket ağırlıklı **3 iskelet tohumu × 5 D-MPNN üye = 15 model** RTX 4060'ta eğitildi (`Tepe VRAM = 0.108 GB`). Sızıntısız test `RMSE = 0.7914 ± 0.0395` (`Seed 42: 0.7379`), `R² = 0.6306`, `Spearman = 0.7977`; epistemik OOD $\sigma$ artışı **`3.57x`** (`0.168 -> 0.598`). **57/57 test geçti.** |
| **Adım 6** | Claude Code | `[x]` Tamamlandı | `GNINA 1.3.2` WSL2/CUDA'da devreye alındı. `src/scoring/multi_objective.py` (5 bileşenli ağırlıklı **geometrik** istenirlik), `src/scoring/admet.py` (`hERG` ROC-AUC **0.7653** / `DILI` **0.8146**), `src/docking/campaign.py` (kesintiye dayanıklı kâhin defteri), `src/models/docking_surrogate.py`. **400/400 iskeleti farklı** molekül gerçekten kenetlendi (396 başarılı, bütçe **400/1000**, 3.4 saat); vekil D-MPNN test `RMSE = 0.4384` vs trivial `0.6753` (**beats_trivial ✅**), `Spearman = 0.7821`. **91/91 test geçti.** |
| **Adım 7** | Antigravity | `[x]` Tamamlandı | Resmi AstraZeneca `REINVENT4` + Zenodo `reinvent_pubchem.prior` (`22.4 MB`), `src/rl/reinvent_env.py`, `src/rl/reinvent_driver.py` (`IdenticalMurckoScaffold` + `_CudaSafeInception` + çok-turlu `resume_from_dir` + `MultiObjectiveScorer` köprüsü) ve `gnina_runner.py` sülfoksit SDF kurtarıcısı. `B1/B2/B3` 30-adım RL doğrulamasında `B3` skoru `0.525 -> 0.648 -> 0.693` çıkarken OOD $\sigma(x)$ `0.685 -> 0.602 -> 0.546` düştü (`Tepe VRAM = 0.606 GB`, `~0.95 sn/adım`). **96/96 test geçti.** |
| **Adım 8** | Claude Code | `[x]` Tamamlandı | `src/active_learning/al_loop.py` (3 turlu `B4` köprüsü), `src/active_learning/plot_step8.py`, `configs/experiment.yaml::active_learning` bloğu. Kâhin bütçesi **tam `1.000/1.000`** harcandı (`400` başlangıç + `3x200`), kalan **`0`**, yapısal kopya **`0`**, toplam **`2 sa 3 dk`**. Vekil tahmini ile gerçek `GNINA` arasındaki iyimserlik farkı `-2.99 -> -1.68 -> -0.74`; gerçek `CNNaffinity` `5.904 -> 7.081 -> 7.523`; menteşe H-bağı `%7.0 -> %99.5 -> %98.0`. Vekil test `RMSE` `0.4319 -> 0.3765 -> 0.3497` (`R² 0.821 -> 0.839`). **121/121 test geçti.** |
| **Adım 9** | Antigravity | `[x]` Tamamlandı | `PoseBusters 0.6.5` + `ProLIF 2.2.3` kuruldu; `src/validation/` ile **999 adet 3B kompleks** (`0` yeni kâhin çağrısı, bütçe `1000/1000` kilitli) denetlendi. `B4` pozlarının **`%97.0`**'si (`582/600`) tüm `PoseBusters` fiziksel testlerini geçti (`%0` sterik protein çarpışması; 18 başarısızlık gergin köprülü halka iç enerjisi). `ProLIF` yönlü `MET769.A` H-bağı: `%2.5` (Tur 1) -> **`%96.0`** (Tur 2) -> **`%80.5`** (Tur 3); `%100` yenilik (`Tanimoto ~0.19 < 0.40`). `CNN` vs `Vina` ayrışması nicel olarak çözüldü (`r(CNN, nitril)=+0.604`, `r(Vina, arka-cep)=-0.398`; `200` Murcko iskeletin `73` Butina kümesine daralması). **351** tam doğrulanmış özgün aday (**68**'i `Vina <= -6.5 kcal/mol` fizik-tutarlı) ve kemotipçe çeşitli **Top-10** 3B poz SDF (`data/structures/top10_validated_poses/`) üretildi. **128/128 test geçti.** |
| **Adım 10** | Claude Code | `[x]` Tamamlandı | Kesintiye dayanıklı ablasyon koşucusu (`src/ablation/`) ile **24 kol** (`B0–B4 x 3 tohum` + `beta in {0, 0.5, 1, 2} x 3 tohum`) uçtan uca koşuldu; her kolun **Top-100**'ü gerçek `GNINA` ile kenetlenip `PoseBusters` + `ProLIF` ile denetlendi (**2.289 poz**, `11.1` sa kayıtlı hesap). **Ana bulgu:** ödül hilesi `beta` ile tek yönlü düşüyor — **`%34.1` -> `%24.3` -> `%23.0` -> `%7.3`**; `beta=2`'de en iyi poz kriterine göre **`%0.0`** ve potens tahmini gerçekçi banda dönüyor (`pIC50` ort. `9.19 -> 8.22`, `B0` gerçek aktifleri `9.01`). `beta=2` afiniteden **ödün vermiyor** (`CNNaff 6.45 -> 7.00`, menteşe H-bağı `%19 -> %48`); bedeli **özgünlükte** (`%99 -> %73`). **Negatif sonuç:** `B4` (tam sistem) hile direncinde `B3`'ü **geçemiyor** (`%79.0 ± 21.7`) — `LCB` yalnızca potens topluluğunu koruyor, kenetlenme vekilinde belirsizlik cezası yok. Antigravity'nin Adım 9 modülüne **isteğe bağlı** `PoseBusters` zaman sınırı eklendi (varsayılan kapalı; Adım 9 sonuçları bire bir yeniden üretilebilir). **158/158 test geçti.** |
| **Adım 11** | Antigravity → **Claude Code** | `[x]` Tamamlandı | *(Antigravity kotası tükendiği için kullanıcı talimatıyla Claude Code tarafından yapıldı.)* İnteraktif 3B karar destek arayüzü (`src/ui/`, `Streamlit 1.68` + `py3Dmol 3.0` + `Plotly`): `1M17` ATP cebinde **kristal Erlotinib vs. Top-10 özgün molekülümüz**, reseptörden **yeniden ölçülen** `MET769` menteşe H-bağı (Adım 9 kaydıyla birebir uyumlu, ±0.005 Å), ödül ağırlıklarını taşıyan **çok-amaçlı radar kartı** (Adım 9'un mühürlü agrega skorlarını birebir yeniden üretir), 22 testlik `PoseBusters` dökümü, `ProLIF` temas tablosu, özgünlük kapıları ve **potens kalibrasyon sekmesi** (tahmini `pIC50`'yi 9.035 ölçülmüş aktifin dağılımına yerleştirir; `%99` dilimin üstünde uyarır). Arayüz **salt okunurdur** — test bunu dosya düzeyinde zorlar. `scripts/run_ui.py` ön denetim yapar ve varsayılan olarak yalnızca `localhost`'a bağlanır. **196/196 test geçti** (Adım 11: 38 yeni test). |
| **Adım 12** | Claude Code | `[x]` Tamamlandı | **Bağımsız** tekrarlanabilirlik denetimi (`src/audit/`): **29 kontrolün 29'u geçti**, 25'i yayımlanmış bir sayıyı kaynak dosyadan **bağımsız mantıkla** yeniden hesaplıyor (iskeletler SMILES'ten yeniden türetildi, özgünlük Morgan/Tanimoto ile sıfırdan, RMSD poz SDF'lerinden simetri-duyarlı, bütçe ham JSONL'den, kol agregaları `report.py` atlanarak). **Kayıtlı topluluk ağırlıkları Adım 5'in test RMSE ve R²'sini üç tohumda da 4 ondalık basamağa kadar yeniden üretti.** Denetim önceden bilinmeyen bir kusur buldu — Adım 4'ün iskelet tanımı stereokimyayı koruyor, konvansiyonel tanımda test bölmesinin %7,2–13,9'u eğitimle kemotip paylaşıyor — ve etkisini **ölçerek sınırladı** (+0,015 ortalama RMSE, tohumlar arası ±0,0395 saçılmanın içinde). İstatistiksel özet (`mean ± örneklem std`), `README.md` kullanım kılavuzu ve akademik sonuç raporu üretildi. **213/213 test geçti** (Adım 12: 17 yeni test). |

---

## Adım Günlüğü (Changelog)

### Adım 1 — Antigravity (2026-12-06)
- **Yapılanlar:**
  - `configs/experiment.yaml` oluşturuldu (`1M17`, `AQ4`, `MET769`/`MET793`, `CHEMBL203`, `seeds=[42, 1337, 2026]`, `beta=[0.0, 0.5, 1.0, 2.0]`, `N=1000` kenetlenme bütçesi, `B0..B4` ablasyon tanımları).
  - `src/utils/paths.py` ile Türkçe karakterli/boşluklu Windows yollarını (`C:\Users\<kullanıcı>\Desktop\ilaç keşfi projesi`) C++ kimya araçları için güvenli `C:/Users/Public/egfr_de_novo_work` dizinine köprüleyen yardımcı fonksiyonlar (`stage_to_ascii`, `sync_from_ascii`, `to_wsl_path`) yazıldı.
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

---

### Adım 3 — Antigravity (2026-12-06)

**Çapraz denetim (Adım 2):** `uv run pytest` ile Adım 1 + Adım 2 testleri (`16/16`) çalıştırıldı ve eksiksiz geçti. `src/data/pdb_prep.py` değiştirilmeden korundu ve doğrudan `load_docking_box()` / `prepare_target()` üzerinden kullanıldı.

- **Bağımlılık ve Kenetlenme Motoru Kurulumu:**
  - `pyproject.toml` / `uv.lock` içine `meeko 0.8.0`, `scipy 1.18.1` ve `gemmi 0.7.5` eklendi.
  - WSL2 şu an Windows makinede henüz etkin olmadığı için (yönetici yetkili `wsl --install` + yeniden başlatma gerektirir), mimari dokümandaki **Risk 1 B-Planı** uyarınca resmi Scripps/Forli Lab **`AutoDock Vina v1.2.7`** (`vina_1.2.7_win.exe`) `ASCII_WORK_DIR/bin/vina.exe` altına otomatik önyüklemeli (*auto-bootstrap*) olarak kuruldu.
  - Kullanıcı dilediği an WSL2 kurduğunda tek komutla GPU `GNINA v1.3.2` devreye girecek şekilde `scripts/setup_wsl_gnina.sh` ve `gnina_runner.py` içinde otomatik WSL2 `GNINA` algılama (`--no_gpu` yedekli) hazırlandı.

- **Yeni Modüller:**
  - `src/docking/receptor_prep.py`: `1M17_receptor_clean.pdb` yapısını `target.ph = 7.4` fizyolojik yük durumlarıyla (`ASP-`, `GLU-`, `LYS+`, `ARG+`, nötr `HIE`) protone eder (`5037` toplam atom); polar hidrojen vericilerini (`HD`) **ilgili kalıntı bloklarının hemen içine** yerleştirerek `data/structures/1M17_receptor_pH74.pdb` ve `data/structures/1M17_receptor.pdbqt` üretir (`MET769` amid `H` atomunun kristal `AQ4` kinazolin azotuna mesafesi: **`1.680 Å`**).
  - `src/docking/gnina_runner.py`: Sıfırdan 1B `SMILES` -> `ETKDGv3` + `MMFF94s`/`UFF` 3B konformer -> `Meeko` esnek `PDBQT` -> `GNINA`/`Vina` kenetlenme -> çok-pozlu açıklamalı `.sdf` ve `DockingResult` dönüşümü; ayrıca `dock_smiles_batch()` içinde `1.000` çağrılık PMO bütçe kilidi ve üst üste çakıştırma yapmayan (*in-place*, simetri düzeltmeli) `compute_inplace_heavy_rmsd()` doğrulaması.

- **Ampirik Kutu Kalibrasyonu (Adım 2 Not 3 Doğrulaması):**
  - `padding = 6.0 Å` (`size_x = 27.709 Å`) ile `exhaustiveness = 16` koşusunda cep dışı sahte modlar nedeniyle en iyi RMSD `5.895 Å`'da kaldı; `padding = 4.0 Å` (`size_x = 23.709 Å`) ile kristal poz **`1.345 Å` (Mod #1)** hassasiyetle geri kazanıldı. `configs/experiment.yaml` içinde `box_padding_angstrom: 4.0` olarak güncellendi ve `1M17_box.json` yeniden üretildi.

- **3-Tohumlu (`42, 1337, 2026`) Sıfırdan Erlotinib (`AQ4`) Redocking Sonuçları (`results/step3_redocking_validation.json`):**
  - `Seed 42`   : **PASS** — `best_RMSD = 1.345 Å` (**Mod #1**, `top1 = 1.345 Å`, `hinge_RMSD = 1.345 Å`), `Vina = -7.388 kcal/mol`, `11.79 s`
  - `Seed 1337` : **PASS** — `best_RMSD = 1.714 Å` (**Mod #1**, `top1 = 1.714 Å`, `hinge_RMSD = 1.714 Å`), `Vina = -7.350 kcal/mol`, `12.03 s`
  - `Seed 2026` : **PASS** — `best_RMSD = 1.415 Å` (Mod #2, `hinge_RMSD = 1.415 Å`), `Vina = -7.054 kcal/mol`, `11.41 s`
  - **Ortalama:** `mean_best_RMSD = 1.491 Å` (hedef `< 2.0 Å` ✅), `mean_Vina = -7.264 kcal/mol` (`B0` yapısal referans çıpası).

- **Testler:** `tests/test_docking_redock.py` (8 yeni test) -> **Toplam `24/24` geçti (`14.95 s`).**

- **Claude Code İçin Notlar (`Adım 4`):**
  1. `ChEMBL` hedef kimliği `configs/experiment.yaml` içinde `target.chembl_target_id: "CHEMBL203"` (Human EGFR) ve filtre kuralları `dataset.*` altında tanımlıdır (`IC50`, `nM`, `standard_relations: ["="]`, `assay_type: "B"`, `duplicate_max_std_pic50: 0.5`).
  2. Kürasyon sırasında tuz/çözücü temizliği, kanonik `SMILES`, duplikatlar için medyan `pIC50` (standart sapması `> 0.5` olan çelişkili kayıtların elenmesi), `RDKit` `FilterCatalog` ile `PAINS` bayrağı, `QED` ve Ertl `SA-Score` (`rdkit.Contrib.SA_Score.sascorer`) hesaplarını ekle.
  3. Veri bölme işlemini `reproducibility.seeds` (`[42, 1337, 2026]`) için **Bemis-Murcko İskelet Bölmesi (`80/10/10`)** ile sızıntısız yap (aynı Murcko iskeleti asla hem `train` hem `val`/`test` içinde bulunmamalı — bunu birim testiyle kilitle!).
  4. **`B0` (Virtual Screening Baseline)** özetini `results/step4_b0_baseline.json` (veya benzeri izlenebilir JSON) içine kaydet; `results/step3_redocking_validation.json` içindeki Erlotinib referans kenetlenme skorunu da `B0` tablosuna referans olarak bağlayabilirsin.
  5. Büyük CSV/Parquet dosyaları `.gitignore` gereği `data/raw/` ve `data/processed/` altında yerel kalır; küçük özet istatistik/metrik JSON dosyalarını `results/` altında repoda izleyebilirsin.

---

### Adım 4 — Claude Code (2026-12-06)

**Çapraz denetim (Adım 3):** `uv run pytest` → 24/24 geçti. `src/docking/`, `src/utils/` ve `src/data/pdb_prep.py` değiştirilmedi. Adım 3'ün `results/step3_redocking_validation.json` çıktısı `B0` raporuna referans olarak bağlandı.

#### Üretilen dosyalar

| Dosya | İçerik |
| :--- | :--- |
| `src/data/chembl_egfr.py` | ChEMBL çekme + 16 aşamalı kürasyon + kopya birleştirme + tanımlayıcılar |
| `src/data/scaffold_split.py` | Bemis-Murcko dengeli iskelet bölmesi (Chemprop/MoleculeNet protokolü) |
| `src/data/b0_baseline.py` | `B0` sanal tarama baseline raporu |
| `tests/test_step4_data.py` | 27 yeni test |
| `data/raw/chembl_CHEMBL203_IC50_activities.json.gz` | Ham API önbelleği (26.600 kayıt, `.gitignore`'da) |
| `data/processed/egfr_ic50_curated.csv` | **9.035 molekül** (ana veri seti) |
| `data/processed/egfr_curation_audit.json` | Aşama aşama kaç kayıt düştüğü |
| `data/processed/egfr_scaffold_splits.csv` | 3 tohum için train/val/test ataması |
| `data/processed/egfr_scaffold_splits_summary.json` | Bölme istatistikleri + sızıntı doğrulaması |
| `results/step4_b0_baseline.json` | `B0` tam raporu |

#### Kürasyon denetim izi (26.600 → 9.035)

| Aşama | Kalan | Düşen |
| :--- | ---: | ---: |
| 0. İndirilen ham aktivite | 26600 | 0 |
| 2. `assay_type == B` | 24925 | 1675 |
| 3. `standard_units == nM` | 23615 | 1310 |
| 4. `standard_relation == "="` | 18381 | 5234 |
| 5. `standard_flag == 1` | 18380 | 1 |
| 7. `data_validity_comment` boş | 18123 | 257 |
| **8. Yabani tip (mutant ayıklama)** | **13896** | **4227** |
| 9. `potential_duplicate == 0` | 12288 | 1608 |
| 11–12. SMILES + standardizasyon | 12271 | 17 |
| 14. Ağır atom penceresi [10, 70] | 12094 | 177 |
| 15. Aykırı değer kırpma (ölçüm) | 11874 | 220 |
| 16. Kopya birleştirme (molekül) | **9035** | 104 |

#### `configs/experiment.yaml`'da yapılan değişiklikler

1. **`dataset.*` altına Adım 4 kürasyon kuralları eklendi** (API tabanı, sayfa boyutu, mutant ayıklama, geçerlilik bayrakları, pIC50 penceresi, ağır atom penceresi, izinli elementler).
2. **`duplicate_max_std_pic50`: `0.5` → `1.0` DEĞİŞTİRİLDİ.** Gerekçe dosyanın içinde ayrıntılı yazılı. Kısaca: 0.5 eşiği 591 molekülü, Erlotinib dahil, eliyordu. Erlotinib'in 59 ölçümü pIC50 5.21–10.54 arasında **kesintisiz** yayılıyor (σ=1.19) ve Tukey IQR testi **sıfır aykırı değer** buluyor (çitler 4.18 / 10.86). σ'yı 0.5 altına indirmek 59 ölçümün 31'ini atmak demekti — aykırı değer temizliği değil, eşiğe uydurmak için veri seçmek. σ(pIC50) bir veri kalitesi ölçütü değil, molekülün kaç farklı tahlil formatında test edildiğinin ölçütü; dolayısıyla 0.5 kesimi **en çok çalışılmış bileşikleri sistematik olarak siliyordu**. 1.0 değeri ChEMBL IC50 laboratuvarlar-arası tekrarlanabilirliğiyle (~0.5–1.0 log birim) uyumlu.
3. **`outlier_max_deviation_pic50: 1.5` ve `min_measurements_for_trimming: 3` eklendi.** Grup medyanından 1.5 log birimden uzak ölçümler atılır, sonra eşik kalanlara uygulanır. 1–2 ölçümlü gruplarda kırpma yapılmaz (hangisinin yanlış olduğuna karar vermenin dayanağı yoktur).

#### Düzeltilen gerçek hata

`standardize_smiles` organometalik bileşikleri sessizce küçük organik parçalara çeviriyordu. RDKit'in `Cleanup()`'ı kovalent metal–ligand bağlarını koparıyor, ardından `LargestFragmentChooser` artık ligandlardan birini seçiyordu: sisplatin benzeri `[Pt](Cl)(Cl)(N)N` **amonyağa** dönüşüp organik element kontrolünü geçiyor ve üstünde gerçek bir IC50 etiketi taşıyordu. Düzeltme: element taraması, `Cleanup()`'tan **önce**, girdinin en büyük bağlı parçası üzerinde yapılıyor. Böylece sodyum tuzu (en büyük parça organik asit → karşı iyon soyulur, molekül korunur) ile metal kompleksi (tek parça, metal içerir → reddedilir) doğru biçimde ayrışıyor. Bu veri setinde pratik etkisi yoktu (amonyak zaten ağır-atom filtresine yakalanıyordu) ama hata gerçekti.

#### İskelet bölmesi — sıfır sızıntı doğrulandı

9.035 molekül, 3.307 iskelet. Chemprop/MoleculeNet dengeli iskelet bölmesi: büyük seriler önce `train`'e yönlendirilir (held-out katmanlar tek bir seriye boğulmasın), kalan gruplar tohumla karıştırılıp aç gözlü atanır. Atama **grup** düzeyinde yapıldığı ve hiçbir grup bölünmediği için sıfır sızıntı yapısal bir garanti.

| Tohum | train | val | test | train iskelet | Sızıntı |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 42 | 7228 | 903 | 904 | 2626 | yok |
| 1337 | 7228 | 903 | 904 | 2586 | yok |
| 2026 | 7228 | 903 | 904 | 2551 | yok |

#### `B0` baseline sonuçları

| Metrik | Değer |
| :--- | :--- |
| Kütüphane | 9035 molekül, 3307 iskelet (en büyük seri 558) |
| pIC50 | medyan 6.951, ortalama 6.894 ± 1.332, maks 11.0 |
| Aktif (≥ 7.0) | 4423 (%48.9) |
| Güçlü (≥ 8.0) | 2151 (%23.8) |
| PAINS | 630 |
| QED+SA+PAINS hedeflerini geçen | 1458 |
| **Top-10 pIC50 ortalaması** | **10.554** (7 iskelet) |
| **Top-100 pIC50 ortalaması** | **9.871** (58 iskelet) |
| Erlotinib | pIC50 **7.265**, **58.1. yüzdelik**, QED 0.418, SA 2.478 |
| Erlotinib iskeletini paylaşan molekül | **558** (kütüphanenin %6.2'si) |
| Erlotinib yapısal referansı | Vina −7.264 kcal/mol; RMSD top-1 2.980 Å (2/3 tohum), best-of-modes 1.491 Å (3/3) |

#### Antigravity İçin Notlar (`Adım 5`)

1. **Veriyi `load_curated_dataset()` ve `load_split(seed)` ile oku**, CSV'leri elle ayrıştırma. `load_split(seed)` → `{"train": df, "val": df, "test": df}`.
2. **`pic50_std` kolonunu kullanabilirsin.** Her molekülün kendi etiket gürültüsü orada duruyor (0.0 – 1.0 bandında). Model, 0.8 log birim belirsizlik taşıyan bir etiketi tam tutturamadığı için cezalandırılmamalı; örnek ağırlıklandırma veya heteroskedastik kayıp burada doğal bir seçenek. Belirsizlik kalibrasyonunu değerlendirirken σ(x) tahminini bu etiket gürültüsünden ayrıştırmak gerekiyor.
3. **`B0` Top-10 pIC50 ortalaması 10.554.** Üretken varyantlar bunu ham potensle geçmeye çalışırsa yanlış hedefe koşarlar; kütüphanenin %42'si Erlotinib'den daha güçlü. Katkı novelty + 3B geçerlilik + sentezlenebilirlikte.
4. **Erlotinib'in QED'i 0.418, oysa `multi_objective_scoring.qed_min_target: 0.60`.** FDA onaylı referans ilaç kendi hedefimizi geçemiyor. Adım 6'da (Claude Code) ödül fonksiyonu yazılırken bu eşik gözden geçirilecek; Adım 5'i etkilemiyor ama bilinmesi gerekiyor.
5. **Adım 3 redocking'inde `seed 2026` için top-1 RMSD 5.88 Å** (doğru poz 2. sırada, 1.415 Å). Literatürdeki redocking başarı ölçütü top-1'dir; best-of-modes daha hoşgörülü. `B0` raporunda her iki sayı da kayıtlı (`rmsd_top1` ve `rmsd_best_over_modes`) ki katı olan sessizce kaybolmasın. Skorlama fonksiyonunun doğru pozu 1. sıraya koyamaması Adım 7/8'de vekil kenetlenme modelinin etiket gürültüsü olarak geri gelecek.
6. **WSL2 durumu:** Ubuntu 24.04 kuruldu (`--no-launch` ile kayıtlı) ama **kullanıcı hesabı henüz oluşturulmadı**, dolayısıyla GNINA hâlâ devrede değil. Adım 3 Vina ile yürüdü. `scripts/setup_wsl.sh` (6 aşamalı) ve `scripts/setup_wsl_gnina.sh` hazır bekliyor.

---

### Adım 5 — Antigravity (2026-12-06)

**Çapraz denetim (Adım 4):** `uv run pytest` → 51/51 geçti. `src/data/chembl_egfr.py`, `src/data/scaffold_split.py` ve `src/data/b0_baseline.py` değiştirilmedi; tüm katmanlar doğrudan `load_split(seed)` üzerinden okundu.

- **Ortam & GPU Kurulumu:**
  - `pyproject.toml` içine `pytorch-cu128` (`explicit = true`) kaynağı tanımlanarak `torch 2.11.0+cu128`, `chemprop 2.3.1`, `lightning 2.6.6`, `scikit-learn 1.9.1` ve `matplotlib 3.11.2` çatışmasız kuruldu (`NVIDIA GeForce RTX 4060 Laptop GPU` doğrulandı).
  - Yakalanan gerçek kütüphane tuzağı: `chemprop.data.build_dataloader` varsayılan `drop_last=None` ayarında `len(dataset) % batch_size == 1` olduğunda (ör. tek molekül çıkarımı veya `N=1` artık yığın) son molekülü sessizce düşürüyordu; çıkarım ve doğrulama yükleyicilerinde `drop_last=False` zorlanarak birim testiyle kilitlendi.

- **Yeni Modül (`src/models/potency_ensemble.py`):**
  - **Ters-Varyans Heteroskedastik Örnek Ağırlıklandırma (Adım 4 `pic50_std` Entegrasyonu):** $w_i \propto 1 / (\sigma_0^2 + \texttt{pic50\_std}_i^2)$ ($\sigma_0 = 0.35$) ile temiz ölçümler daha yüksek ağırlık alırken yüksek tahlil-arası yayılımlı etiketler (`pic50_std ~ 0.8`) veriden silinmeden istatistiksel olarak dengelendi.
  - **15 D-MPNN Modeli Eğitimi (`3 İskelet Bölmesi [42, 1337, 2026] × 5 Topluluk Üyesi [101..505]`):** `bf16-mixed` hassasiyet ve önbellekli `MolGraph` ile eğitilip `weights_only=True` uyumlu saf tensör kontrol noktaları (`models/potency_ensemble/seed_<S>/member_<k>_s<seed>.pt`, `.gitignore`'da) ve izlenen `manifest.json` olarak kaydedildi.
  - **Epistemik vs. Aleatorik Belirsizlik Ayrıştırması:** Doğrulama katmanında $\sigma_{\text{total}}^2(x) = \alpha^2 \sigma_{\text{ens}}^2(x) + (\sigma_0^2 + \texttt{pic50\_std}^2)$ üzerinden Gaussian NLL ile $\alpha$ kalibre edildi; hem temiz alt kümede (`pic50_std <= 0.25`) hem tam test setinde kapsama ve seyreltme (*sparsification*) eğrileri doğrulandı.
  - **Hızlı Çıkarım API'si:** `PotencyEnsemble.load(split_seed)`, `.predict(smiles, beta)` (`PotencyPredictionBatch`: `mean_pic50`, `std_pic50`, `calibrated_std_pic50`, `lcb_pic50`, `valid_mask`), `B1` varyantı için `.predict_single_member()` ve ardışık GPU disiplini için `.release_gpu()`.

- **3-Tohumlu Sızıntısız İskelet Testi ve OOD Sonuçları (`results/step5_potency_ensemble_metrics.json` & `results/figures/step5_uncertainty_calibration.png`):**
  - **Tahmin Başarısı:** Topluluk Test `RMSE = 0.7914 ± 0.0395` (`Seed 42: 0.7379`), Tekil Model Ortalama `RMSE = 0.8282` (`+0.0368` topluluk kazancı ✅), `R² = 0.6306 ± 0.0187`, `Spearman ρ = 0.7977`.
  - **Kalibrasyon Kapsaması:** Temiz alt kümede (`pic50_std <= 0.25`) nominal `%68 / %95` için ampirik **`%70.1 / %93.1`**; tam test setinde **`%71.8 / %93.7`**. Seyreltme eğrisi üç tohumda da `%100 -> %20` boyunca monotonik olarak hatayı düşürdü (`Seed 42: 0.7429 -> 0.5058`).
  - **OOD Epistemik Genişleme (Temel İddia #1 Kanıtı):** Eğitim içi `σ = 0.1676` → Uzak yeni kinaz iskeletleri (`Tanimoto dist >= 0.60`) `σ = 0.3009` → Kinaz-dışı OOD moleküller `σ = 0.5978` (**`3.57x` artış**). `beta = 0.0`'da OOD sahte şampiyonu `7.196` (>7.0 aktif eşiği) skor alırken `beta = 1.0` `LCB` bunu `6.486`'ya bastırdı ve gerçek yeni iskelet Top-20 isabet oranını `%80 -> %85`'e çıkardı.
  - **Donanım:** Tepe GPU kullanımı **`0.108 GB VRAM`** (`<= 3.5 GB` tavanının 32 kat altında).

- **Testler:** `tests/test_potency_ensemble.py` (6 yeni test) → **Toplam `57/57` geçti (`30.73 s`).**

- **Claude Code İçin Notlar (`Adım 6`):**
  1. Potens kâhinini doğrudan `from src.models import PotencyEnsemble` (`ens = PotencyEnsemble.load(split_seed=42)`) ile yükleyebilirsin; işin bittiğinde ardışık VRAM kuralı gereği `ens.release_gpu()` çağırmayı unutma.
  2. **ADMET Paket Uyarısı (`pyproject.toml` Notu):** Hatırlayacağın üzere `admet-ai` paketi eski `chemprop v1` üzerine kurulu olduğu için mevcut `.venv` içindeki **`chemprop 2.3.1` (v2) ile doğrudan aynı sanal ortamda çatışır!** `hERG` ve `DILI` uç noktaları için ya ayrı bir `uv` aracılığıyla izole alt-ortam/CLI köprüsü ya da mevcut ortamla uyumlu `Chemprop v2` / `scikit-learn` / `PyTDC` (`TDC` `hERG` & `DILI` veri setleri üzerinde eğitilmiş hızlı D-MPNN/RF kâhinleri) kullan — sakın ana `.venv` içindeki `chemprop 2.3.1`'i `chemprop 1.x`'e düşürme!
  3. Adım 4 Not 4'te tespit ettiğin `qed_min_target: 0.60` vs Erlotinib `QED = 0.418` durumunu `src/scoring/multi_objective.py` içinde yumuşak geçişli (*smooth desirability / modifier*, katı sıfırlama yerine sürekli ödül eğrisi) olarak tasarlaman kinaz inhibitör uzayı için çok sağlıklı olacaktır; gerekirse `configs/experiment.yaml`'ı gerekçesiyle güncelleyebilirsin.
  4. **Başlangıç 400 Molekül 3B Kenetlenmesi + Kenetlenme Vekili (`Docking Surrogate`):** `Split 42` eğitim setinden iskeletçe çeşitli **400 molekülü** seçip `src.docking.dock_smiles_batch` ile kenetle (`1.000` toplam bütçenin ilk `400` çağrısı!). `AutoDock Vina` modunda `400` molekül yaklaşık `400 × ~8-10 sn ≈ 55–65 dakika` sürer — **kesintiye dayanıklı (her molekül veya küçük yığın bittikçe diske kaydeden / kaldığı yerden devam eden)** yaz ki olası bir pencere kapanmasında ilerleme kaybolmasın! Ardından bu 400 kenetlenme skoru üzerinde hızlı **Kenetlenme Vekil D-MPNN** modelini (`src/models/docking_surrogate.py`) eğit (`src/models/potency_ensemble.py` içindeki `build_dmpnn_member` yapısını yeniden kullanabilirsin).


---

### Adım 6 — Claude Code (2026-12-06)

**Çapraz denetim (Adım 5):** `uv run pytest` → 57/57 geçti. `src/models/potency_ensemble.py` değiştirilmedi; potens kâhini yalnızca `PotencyEnsemble.load(split_seed=42)` üzerinden tüketildi. Antigravity'nin `drop_last=False` uyarısı kenetlenme vekilinin doğrulama yükleyicisinde de uygulandı.

#### 0. `GNINA 1.3.2` devreye alındı (Adım 3'ten devreden iş)

Adım 3 `Vina` ile yürümüştü çünkü WSL2 kullanıcı hesabı yoktu. Kâhin bütçesinin **tamamı tek bir motora** harcanacağı için motor kararı 400 çağrıdan önce verilmek zorundaydı; bu yüzden `GNINA` önce kuruldu.

- `Ubuntu-24.04` kuruldu (`wsl --install -d Ubuntu-24.04` + yeniden başlatma; bekleyen `Microsoft-Windows-Subsystem-Linux` servis işlemi yüzünden *Shut down* değil **Restart** gerekiyor).
- **`apt` 403 / "repository is no longer signed":** Ağda düz metin `HTTP`'yi `User-Agent`'a göre engelleyen şeffaf bir vekil sunucu var. `UA x mirror` matrisi ile doğrulandı (düz `HTTP` + apt UA = 403 her yerde; `HTTPS` + aynı UA = 200). Çözüm: `sed -i 's|http://|https://|g' /etc/apt/sources.list.d/ubuntu.sources`.
- **`GNINA` indirmesi 243 MB → 161 MB'a bozuluyordu:** `curl --retry` + `-C -` birlikte kullanıldığında curl dahili yeniden denemede 0. bayttan başlayıp dosyayı kesiyor. `wget -c` + dış yeniden deneme döngüsüne geçildi.
- **Eksik CUDA kütüphaneleri:** `ldd` 8 eksik gösterdi; NVIDIA depolarından `cuda-cudart-12-6`, `libcublas-12-6`, `libcufft-12-6`, `libcusparse-12-6`, `libcusolver-12-6`, `cuda-nvtx-12-6`, `libcudnn9-cuda-12`, `libnvjitlink-12-6` kuruldu + `/etc/ld.so.conf.d/cuda-gnina.conf`.
- **En kritik tuzak — `libnvrtc.so.12`:** `ldd`'de **görünmüyor**, çünkü libtorch onu çalışma anında `dlopen` ile yüklüyor. GNINA GPU'da `Aborted` (exit 134) veriyor, `--no_gpu` ile çalışıyordu; gerçek sebep ancak `stderr` logunda göründü (`c10::DynamicLibraryError ... Error in dlopen for library libnvrtc.so.12`). `cuda-nvrtc-12-6` kurulunca molekül başına süre **55 s → 13.4 s**. Runner her başarısız GPU denemesinden sonra otomatik `--no_gpu` yedeğine düştüğü için 18 s GPU'da boşa harcanıp 37 s CPU'da tekrar ediliyordu — yani hata *sessizce* sadece yavaşlık olarak görünüyordu.
- `GNINA` yeniden başlatmadan sonra kalıcı: kütüphaneler, `ldconfig` yolu ve GPU erişimi korunuyor.

#### 1. `src/scoring/admet.py` (yeni) — güvenlik vekilleri

`admet-ai` **kullanılmadı**: `chemprop v1` üzerine kurulu olduğu için ana `.venv`'deki `chemprop 2.3.1` ile çatışıyor (Adım 5 Not 2). Bir alt-süreç köprüsü de Adım 7'nin ödül sıcak yolunda (64 molekül × 150 adım × kol × tohum) kabul edilemez bir maliyet olurdu. Yerine `TDC` veri setleri üzerinde yerel modeller eğitildi.

- `PyTDC` Windows'ta kurulamıyor (`tiledbsoma`'ya bağımlı, Windows wheel'i yok, kaynaktan derleme `error: [WinError 2]` ile düşüyor). Çözüm: `scripts/fetch_tdc_admet.py` `tdc/metadata.py`'den Dataverse dosya kimliklerini okuyup veriyi doğrudan indiriyor (`data/external/tdc_provenance.json` ile köken kaydı).
- **Yayınlanan satır sayısı tutmadı (655 vs 648)** — araştırıldı: 648 benzersiz SMILES, 14 kopya satır ve **çelişkili etiket taşıyan 3 molekül** var. Çelişenler atıldı, tutarlı kopyalar birleştirildi: **655 → 645**.
- Her iki veri setinde de `1 = toksik`. Modül `P(güvenli) = 1 - P(toksik)` döndürür. Toplam `admet_safety` uç noktaların **minimumu**, ortalaması değil: ortalama, `hERG` sorununu `DILI` temizliğiyle örtmeye izin verirdi. Geçersiz `SMILES` 0.0 güvenlik alır, asla bedava geçmez.
- `HistGradientBoostingClassifier` + Morgan (r=2, 2048 bit). Metrikler **iskelet tutma kümesinde** ölçülüp ardından tüm veriye yeniden oturtuldu.

  | Uç nokta | n | ROC-AUC | AP | Toksik oranı | Çoğunluk tabanı |
  | :--- | ---: | ---: | ---: | ---: | ---: |
  | `hERG` | 645 | **0.7653** | 0.8404 | 0.688 | 0.651 |
  | `DILI` | 475 | **0.8146** | 0.7706 | 0.497 | 0.633 |

- **Ölçülüp düzeltilen kusur — güvenlik terimi neredeyse ayırt edici değildi.** Mutlak eşiklerle (`0.20 / 0.80`) kütüphanenin **%99.3'ü** `P(güvenli) < 0.5` altında kaldı; `d_admet` medyanı 0.053, güvenlik çarpanının tüm aralığı 0.710–0.846 (yalnızca **1.19 kat**). Yani terim sabit bir ceza gibi davranıyor, molekülleri birbirinden ayırmıyordu. Çözüm: **kütüphane yüzdelik kalibrasyonu** (`library_percentile`, n=9035) → `d=0.10 ↔ P=0.0700`, `d=0.90 ↔ P=0.2316`. Erlotinib `d_admet` **0.106 → 0.827**, Gefitinib 0.035 → 0.054, Aspirin 0.891 → 1.000. Ham olasılıklar `admet_herg_safe` / `admet_dili_safe` kolonlarında korunuyor; **kalibre edilmiş skor göreli, ham olasılık mutlak** okuma içindir (Adım 9–12 raporlaması).

#### 2. `src/scoring/multi_objective.py` (yeni) — ödül yüzeyi

- **Lojistik istenirlik eğrileri:** $d(x) = 1/(1+e^{-k(x-x_0)})$, $x_0=(lo+hi)/2$, $k=2\ln 9/(hi-lo)$ → tanım gereği $d(lo)=0.10$, $d(hi)=0.90$. Ters çevrilmiş çapalar (`hi < lo`, ör. `SA`) dallanma olmadan azalan eğri verir.
- **Ağırlıklı geometrik ortalama** (aritmetik değil). Aritmetik *telafi edicidir*: yüksek potens bir `hERG` yükümlülüğünü satın alabilir. Geometrikte her amaç **zorunlu** hale gelir; biri sıfıra giderse toplam da sıfıra gider. `tests/test_step6_scoring.py::test_geometric_mean_refuses_to_let_potency_mask_toxicity` bunu kilitliyor.
- `PAINS` çarpan olarak uygulanıyor (sert sıfırlama); `B1`–`B4` modlarında aktif bileşenler üzerinden ağırlıklar yeniden normalize ediliyor.
- **Adım 5 Not 3/4 çözüldü:** Erlotinib `QED = 0.4179`, oysa `qed_min_target: 0.60`. Eşik **kapı olmaktan çıkarıldı**, `%90 istenirlik noktası` olarak yeniden yorumlandı (`at_10pct: 0.30`, `at_90pct: 0.60`). Böylece FDA onaylı referans ilaç `d_qed = 0.3845` ile cezalandırılır ama **elenmez**. `test_reference_drug_is_admissible_under_the_configured_qed_curve` bunu sabitliyor.

#### 3. `src/docking/campaign.py` (yeni) — kâhin defteri ve `N=1000` iddiası

- `data/processed/docking_oracle_calls.jsonl` tek gerçek kaynak. `OracleLedger` kalan bütçeyi, kampanya bazında faturalanan çağrıları ve tamamlanmış anahtarları tutar.
- **Faturalandırma politikası:** ligand hazırlama hatası (`ligand_prep_error:`) faturalanmaz — motor hiç çağrılmadı. Motor çağrıldıysa **hata da olsa faturalanır**. Aksi halde "1000 çağrı" iddiası sessizce şişerdi. `test_prep_failures_are_not_billed_but_engine_failures_are`.
- **`docking_score_column` — motor işaret uzlaşımının tek yeri.** `GNINA CNNaffinity` pK benzeridir (**yüksek iyi**), `Vina affinity` kcal/mol'dür (**düşük iyi**) ve ikisi birbirine çevrilemez. İki koruma eklendi: karışık motorlu bir defter `ValueError` ile reddedilir; `CNNaffinity`'si kısmen dolu bir defter de reddedilir (sessiz `NaN` yerine). `test_vina_scores_are_negated_but_gnina_scores_are_not`, `test_a_ledger_that_mixes_engines_is_refused`, `test_partially_rescored_gnina_results_are_refused`.
- **Düzeltilen kendi hatam — havuz zayıf moleküllere kaymıştı.** İskelet başına seçim her ailenin aynı sıralama konumlarından örnekleyince havuz medyanı kütüphane medyanının altına düşüyordu. Pozisyon rotasyonu eklendi: medyan **6.81 → 7.01** (kütüphane medyanı 6.95). `test_initial_pool_is_not_biased_toward_weak_members_of_each_series`.
- **Kesintiye dayanıklılık gerçek koşulda doğrulandı:** kullanıcı 85. molekülde bilgisayarı kapattı; yeniden başlatmada defter `kayıt 85 / benzersiz 85 / tekrar 0` okudu ve kampanya **hiçbir molekülü yeniden kenetlemeden** devam etti.

#### 4. Başlangıç havuzu ve gerçek 3B kenetlenme (`400/1000` çağrı)

| Ölçüm | Değer |
| :--- | :--- |
| Havuz | **400 molekül / 400 benzersiz iskelet** (rastgele seçim 297 iskelet, en büyük seri 35 molekül verirdi) |
| Kaynak | `Split 42` **yalnızca eğitim** bölmesi (`test_initial_pool_comes_only_from_the_training_split`) |
| `pIC50` | 5.00 – 10.43, medyan **7.01**, std 1.194 |
| Motor | `gnina v1.3.2` (`cnn_scoring: rescore`, `exhaustiveness: 8`) |
| Başarılı | **396 / 400** |
| `CNNaffinity` | ort **7.730** ± 0.5936 (5.295 – 9.161) |
| Menteşe H-bağı | **%92.4** |
| Toplam süre | 12.287 s (**3.4 saat**) |
| **Bütçe** | **400 faturalandı / 1000** → Adım 8'e **600 kaldı** |

**4 başarısızlık (%1.0), hepsi faturalandı, toplam 60 dakika yedi:**

| Molekül | Hata | Süre |
| :--- | :--- | ---: |
| `pool_0096_CHEMBL5749405` | zaman aşımı | 1930 s |
| `pool_0098_CHEMBL3894102` | zaman aşımı | 875 s |
| `pool_0252_CHEMBL5772330` | zaman aşımı | 744 s |
| `pool_0210_CHEMBL5847689` | `zero_poses_generated` | 21 s |

- Zaman aşımları: `gnina_runner.py` çağrı başına 600 s sınır koyuyor ve başarısız GPU denemesinden sonra otomatik `--no_gpu` yedeğine düştüğü için tek molekül 2 × 600 s'ye kadar çıkabiliyor. Üçü de çok esnek, çok halkalı büyük moleküllerdi.
- `pool_0210` **bir kenetlenme hatası değil, geri-okuma hatası.** Ham `GNINA` çıktısında **9 poz üretilmiş** (26 KB), ama sülfoksit (`[S+]([O-])`) `SDF`'ye yüksüz nötr `S=O` olarak yazıldığı için `RDKit` dokuz pozun hepsini birden reddetti (`Explicit valence for atom # 16 O, 2, is greater than permitted`) ve `_poses.sdf` 0 bayt kaldı. **Yüklü sülfoksit / sülfon / N-oksit taşıyan her molekül aynı şekilde bir çağrı yiyip boşa gidiyor.**

#### 5. `GNINA` vs `Vina` redocking (Adım 3'ün dosyası **ezilmedi**)

`results/step6_gnina_redocking_validation.json` olarak **ayrı** yazıldı.

| Motor | top-1 RMSD (3 tohum) | top-1 ortalama | top-1 geçen | best-of-modes ort. |
| :--- | :--- | ---: | :---: | ---: |
| `Vina` (Adım 3) | 1.345 / 1.714 / 5.880 | **2.980 Å** | 2/3 | 1.491 Å (3/3) |
| `GNINA` (Adım 6) | 1.398 / 1.494 / 8.428 | **3.773 Å** | 2/3 | **1.344 Å** (3/3) |

- `GNINA` **katı top-1 ölçütünde `Vina`'yı geçmiyor**; örnekleme daha iyi (best-of-modes 1.344 < 1.491) ama `seed 2026`'daki yanlış sıralama daha da kötüleşiyor (8.428 > 5.880). İkisi de 2/3.
- **`exhaustiveness` bunu düzeltmiyor:** 8 → 2/3, 16 → 2/3, 32 → **1/3** (32 daha kötü). Yani sorun örnekleme yetersizliği değil **skorlama**; bu yüzden `exhaustiveness: 8` bilinçli olarak korundu (daha pahalısı daha iyi değil).
- **Menteşe H-bağı ölçütü hakkında önemli bulgu:** 9 pozun **9'u da** menteşe H-bağı kuruyor — 8.428 Å'lık ters çevrilmiş çürük poz dahil. Hangi atomun bağ yaptığı incelendi: hepsi kinazolin halka azotları (`N1`/`N3`) üzerinden **2.07–2.66 Å**'da gerçek menteşe H-bağı yapıyor; çürük poz basitçe ters dönmüş moleküldür. Doğru çerçeve: **menteşe H-bağı bağlanma modu için gerekli ama yeterli değil.**

#### 6. `src/models/docking_surrogate.py` (yeni) — kenetlenme vekili

- **Hash tabanlı kat ataması:** `sha256(f"{split_seed}:{mol_id}")` → her molekül Adım 8'de veri 400'den 1000'e büyürken **katını korur**. Satır indeksine dayalı bölme olsaydı turlar arası "iyileşme" sızıntıdan gelebilirdi. `test_fold_assignment_survives_dataset_growth`.
- 3 üye (seed 11/22/33), potens topluluğundan kasten daha küçük: ~400 etiketten başlıyor ve aşırı kendinden emin bir vekil küçük $\sigma$ bildirip Adım 8'in keşfini durdurur.
- **Yakalanan ve düzeltilen ciddi hata — çifte ölçek dönüşümü.** İlk eğitim `test_RMSE = 4.476`, `R² = -43.40`, `beats_trivial = false` verdi; buna karşın `Spearman = 0.576` sağlıklı görünüyordu. `MAE = 4.443` ile `RMSE = 4.476` neredeyse eşitti (oran 1.007) → hata dağılmış değil, **sabit kaymaydı**. Sebep: chemprop üyesinin gömülü `UnscaleTransform`'u çıktıyı standartlaştırılmış birimden ham birime çeviriyor, ama hedefler `train_dset.normalize_targets()` çağrılmadığı için **ham bırakılmıştı**; ağ ham ortalamayı öğrendi, dönüşüm ortalamayı bir kez daha ekledi: $7.7195 \times (1 + 0.5867) = 12.249$ — ölçülen Erlotinib tahmini **12.146**. Dönüşüm monoton olduğu için **`Spearman` ve `Pearson` hiç bozulmadı; kusur yalnızca `RMSE`'de görünüyordu.** Düzeltme: `train_dset.normalize_targets()` + aynı ölçekleyici `val_dset`'e; test hedefleri ham kalır.

  | | Hatalı | Düzeltilmiş |
  | :--- | ---: | ---: |
  | `test_rmse` | 4.4760 | **0.4384** |
  | `test_r2` | −43.40 | **0.5740** |
  | `test_spearman` | 0.5758 | 0.7821 |
  | `beats_trivial` | **false** | **true** |
  | Erlotinib `d_docking` | 1.0000 (doymuş) | 0.2045 |

  Hata yalnızca metrikleri değil **ödül yüzeyini de bozuyordu**: istenirlik eğrisi gerçek kenetlenme skorlarının yüzdeliklerinden (7.443 / 8.453) kalibre edilirken tahminler 12'li bandda geldiği için **her molekül `d_docking = 1.0` alıyordu** — yani kenetlenme terimi tamamen etkisizdi. Adım 7/8'e böyle girilseydi ödülün 0.30 ağırlıklı bileşeni sessizce sabit kalacaktı.
- **Regresyon testi eklendi** (`test_surrogate_predicts_in_the_units_of_its_labels`): sentetik bir deftere karşı gerçek eğitim yolunu koşturup tahminlerin **konumunu** (korelasyonunu değil) doğruluyor. Negatif kontrol yapıldı — hata geri konulduğunda test `predictions centred at 10.015 but labels at 7.573` ile düşüyor. Testin 60 epok kullanması zorunlu: 8 epokta ağ henüz 0 civarında çıktı verdiği için dönüşüm onu tam ortalamaya taşıyor ve **hata gizleniyor**.

**Vekil model nihai metrikleri** (`results/step6_docking_surrogate_metrics.json`):

| Ölçüm | Değer |
| :--- | :--- |
| Bölme | 280 eğitim / 59 doğrulama / 57 test (hash katları) |
| Hedef | `gnina_cnn_affinity`, ort 7.7195 ± 0.5867 |
| **test RMSE** | **0.4384** |
| **trivial RMSE** (eğitim ortalaması) | 0.6753 → **`beats_trivial` ✅ %35 daha iyi** |
| test MAE / R² | 0.3304 / **0.5740** |
| test Spearman / Pearson | **0.7821** / 0.7851 |
| Tekil üye RMSE | 0.4241 (**topluluk kazancı −0.0144**) |
| Eğitim süresi | 15.97 s |
| **Tepe VRAM** | **0.0518 GB** (`≤ 3.5 GB` tavanının 68 katı altında) |

**Dürüst not:** topluluk kazancı **negatif** (−0.0144) — 3 üye, tekil üyeden `RMSE` olarak marjinal biçimde *kötü*. 280 eğitim noktasında ortalama alma `RMSE`'yi iyileştirmiyor. Topluluğun buradaki değeri nokta tahmini değil, Adım 8'in keşif terimi için ürettiği $\sigma$'dır; yine de `B4` raporlanırken bu sayı saklanmamalı.

#### 7. Ödül yüzeyi ve Erlotinib çapası (`B3`, `beta = 1.0`)

Aktif ağırlıklar: potens **0.30**, kenetlenme **0.30**, `QED` 0.15, `SA` 0.15, `ADMET` 0.10.

| Bileşen | Erlotinib ham | `d` |
| :--- | ---: | ---: |
| `pIC50` LCB | 8.0024 (μ 8.053, σ 0.051) | 0.5786 |
| Kenetlenme (vekil) | 7.6357 | 0.2045 |
| `QED` | 0.4179 | 0.3845 |
| `SA` | 2.4783 | 0.9819 |
| `ADMET` (kalibre) | 0.2084 | 0.8273 |
| **Toplam `B3` skoru** | | **0.4469** |

- Erlotinib başlangıç havuzuna karşı **86.8. yüzdelikte**. Havuz ödülü: ortalama 0.2843, medyan 0.2741, maksimum 0.7929.
- `beta` taraması monotonik azalıyor (`0.0 / 0.5 / 1.0 / 2.0`), yani `LCB` cezası beklendiği gibi davranıyor.

#### 8. Çapraz adım koruması

`run_erlotinib_redocking()` varsayılan argümanlarla çağrıldığında `results/step3_redocking_validation.json` ve `data/structures/AQ4_redocked_seed*.sdf` dosyalarına yazar — `output_json=None` "dosya yazma" değil **"kanonik Adım 3 dosyasını yaz"** anlamına geliyor. `exhaustiveness` taramasını yaparken bu, Antigravity'nin `Vina` referansını sessizce `GNINA` çıktısıyla ezdi. **Dosyalar `git checkout` ile aynen geri yüklendi** (`motor: vina`, top-1 `1.345 / 1.714 / 5.880`, ortalama best 1.491 Å) ve fonksiyona dokunulmadı; onun yerine `test_step3_vina_reference_is_not_overwritten_by_a_later_engine` testi değerleri sabitledi, böylece aynı kaza bir daha sessiz kalmaz. Doğru kullanım: hem `output_json=` **hem** `structures_dir=` verilmeli.

#### 9. Testler

`tests/test_step6_scoring.py` (34 yeni test) → **Toplam `91/91` geçti.** Sessiz başarısızlıkları yakalayanlar: motor işaret uzlaşımı, geometrik ortalamanın telafi etmeyi reddi, kat atamasının veri büyümesine dayanması, faturalandırma politikası, karışık/kısmi motor defterleri, vekilin birim konumu, havuz yanlılığı, `QED` eğrisinin referans ilacı kabulü ve Adım 3 çapasının korunması.

- **Değiştirilen yapılandırma** (`configs/experiment.yaml`): `multi_objective_scoring.desirability` (gerekçeleriyle), `multi_objective_scoring.admet`, `multi_objective_scoring.initial_pool` ve yeni `docking_surrogate:` bölümü eklendi. `primary_engine: "gnina"`, `exhaustiveness: 8`, `total_oracle_budget: 1000`, `initial_pool_size: 400` **değiştirilmedi** (doğrulandı).

---

### Adım 7 — Antigravity (2026-12-07)

**Çapraz denetim (Adım 6):** `uv run pytest` → 91/91 geçti. `src/scoring/multi_objective.py`, `src/scoring/admet.py`, `src/models/docking_surrogate.py` ve `src/docking/campaign.py` değiştirilmeden korundu ve doğrudan `MultiObjectiveScorer` üzerinden tüketildi.

- **Adım 6 Not 4(g) Kâhin Kurtarma ve Zaman Aşımı Düzeltmesi (`src/docking/gnina_runner.py`):**
  - `pool_0210` sülfoksit geri-okuma pürüzü (`Explicit valence for atom O, 2 > 1` — OpenBabel'in `[S+]([O-])` yapısını iki değerlikli `[O-]` `S=[O-]` yazması) `_recover_gnina_pose_mol()` ile kalıcı olarak çözüldü: katı `SDMolSupplier` `None` dönerse `sanitize=False` ile 3B koordinatlar + `CNNaffinity` etiketleri korunup `canonical_smiles` şablonundan formal yük ve bağ sıraları kurtarılıyor (`test_recover_gnina_pose_mol_rescues_hypervalent_sulfoxide` ile kilitlendi).
  - `_run_gnina_cli` içinde WSL tarafına `timeout --kill-after=10s 300s` eklendi ve GPU zaman aşımında (`exit 124/137`) daha da yavaş olan `--no_gpu` yedeğine düşüp fazladan 600 sn harcaması önlendi (`Adım 8`'deki 600 GNINA çağrısını hızlandırır).

- **Resmi AstraZeneca `REINVENT4` + Zenodo Prior Önyüklemesi (`src/rl/reinvent_env.py`):**
  - Git deposunu 600 MB `mol2mol` ikilileriyle şişirmeden yalnızca saf-Python `/reinvent/` ve `/reinvent_plugins/` paketleri `ASCII_WORK_DIR/third_party/REINVENT4` altına seyrek (*sparse*) klonlandı; resmi Zenodo `record 15641296` üzerinden `reinvent_pubchem.prior` (`23.528.840` bayt) otomatik doğrulamalı indirildi.
  - Yardımcı paketler (`torchvision 0.26.0+cu128`, `xxhash`, `molvs`, `pydantic`, `python-dotenv`, `tensorboard`, `mmpdb 2.1`, `apted`, `polars`) `pyproject.toml` içine eklendi.
  - **Yakalanıp düzeltilen yukarı-akış (`REINVENT4`) CUDA hatası:** `REINVENT4`'ün `reward.py:259 -> inception.py:298` kodu `diversity_filter` açıkken `Inception`'a doğrudan `cuda:0` tensörü geçirip `np.array(...)` çağırarak `TypeError: can't convert cuda:0 device type tensor to numpy` fırlatıyordu; `_CudaSafeInception` adaptörü ile CUDA + `Inception` + `IdenticalMurckoScaffold` birlikte sorunsuz çalıştırıldı.

- **Üretken RL + Murcko Çeşitlilik Hafızası + Ödül Köprüsü (`src/rl/reinvent_driver.py`):**
  - **Ardışık VRAM Disiplini (`CLAUDE.md` Kural 2.3):** RL adımları sırasında vekil sinir ağları (`PotencyEnsemble` ve `DockingSurrogate`) `scorer_device="cpu"` üzerinde tutulurken RTX 4060 GPU belleğinde **yalnızca `REINVENT4` (`Prior` + `Agent` RNN)** yer alır (`Tepe VRAM = 0.6059 GB`, `3.5 GB` tavanının ~6 kat altında; adım başına süre `~0.95 sn`). Çıkışta `Prior`/`Agent`/`Adam` bellekten silinip `torch.cuda.empty_cache()` çağrılır.
  - **Çok-Turlu Durum Koruma (`Adım 8` `B4` Entegrasyonu):** Her koşu sonunda `agent_checkpoint.pt` ve `diversity_memory.json` (`smiles_memory` + `BucketCounter` Murcko iskelet dolulukları) diske yazılır; `run_reinvent_rl(..., resume_from_dir=..., scorer=...)` ile Adım 8'deki 3 Aktif Öğrenme turu hem ajanı hem Murcko kova hafızasını koruyarak devam eder.
  - Üretilen tüm benzersiz geçerli moleküller otomatik olarak Bemis-Murcko `scaffold`, eğitim setine karşı `max_train_tanimoto` ve `is_novel (< 0.40)` kolonlarıyla zenginleştirilip `generated_candidates.csv` içine sıralı yazılır.

- **Canlı `B1` vs `B2` vs `B3` Duman Doğrulaması (`30 adım × 64 = 1.920 molekül/kol`, `Seed 42` — `results/step7_rl_smoke_metrics.json` & `results/figures/step7_rl_b1_b2_b3_smoke.png`):**

  | Kol | Geçerli % | Benzersiz Molekül / İskelet | Kendi Ödül Artışı | Bağımsız `B3` Denetim Skoru (Top-50) | Top-50 Epistemik `σ(pIC50)` | Top-50 `QED` | Top-50 `PAINS` | Yenilik (`<0.40`) | Süre |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | **`B1` (Naif Tekil `μ`)** | %96.7 | 1856 / 1617 | `+0.0961` | `0.5250` | **`0.6847`** *(OOD kayması!)* | `0.704` | `0/50` | `%100.0` | `21.4 s` |
  | **`B2` (Çok-Amaçlı, `β=0`)** | %97.0 | 1863 / 1609 | `+0.2147` | `0.6482` | `0.6018` | `0.765` | `0/50` | `%100.0` | `28.3 s` |
  | **`B3` (Çok-Amaçlı + `LCB`)** | **%98.1** | **1884 / 1650** | `+0.2099` | **`0.6928`** | **`0.5461`** *(−%20.2 risk)* | `0.753` | `0/50` | `%100.0` | `29.2 s` |

- **Testler:** `tests/test_step7_rl.py` (5 yeni test) → **Toplam `96/96` geçti (`51 s`).**

- **Claude Code İçin Notlar (`Adım 8` — 3-Turlu Aktif Öğrenme Köprüsü `B4`):**
  1. Kâhin bütçesi: `OracleLedger.load().remaining_budget()` şu an tam **`600`** (`400` başlangıç kullanıldı + `3 tur × 200 aday = 1.000` toplam bütçe). Her turun kampanya adını net ayır (ör. `"al_round_1"`, `"al_round_2"`, `"al_round_3"`).
  2. Her turda `run_reinvent_rl(mode="B4", seed=42, split_seed=42, max_steps=150, scorer=round_scorer, resume_from_dir=prev_round_dir, output_dir=round_dir)` çağırabilirsin (`150` adım RTX 4060'ta yalnızca **~2.5 dakika** sürüyor!). `res.candidates_df` içinde `smiles`, `scaffold`, `score`, `pic50_lcb`, `docking_pred`, `docking_std`, `qed`, `sa_score`, `pains`, `admet_safety`, `max_train_tanimoto`, `is_novel` hazır gelir.
  3. **Önemli Ampirik Gözlem (GNINA Bütçe Koruması):** 30 adımlık duman testinde Top-50 adayların bir kısmının `SA-Score` değeri `3.5–4.5` bandında (`sa_score` orta noktası `4.75` olduğu için) veya ağır/çok esnek olabiliyor. Adım 6'daki 3 zaman aşımını (`pool_0096` vb.) tekrar yaşamamak için 200 adayı seçen **Edinim Fonksiyonunda (*Acquisition Function*, ör. `UCB` / beklenen iyileşme + `docking_std` keşfi + Murcko çeşitliliği)** aşırı büyük/sentezi zor (`heavy_atoms > 55` veya `sa_score > 4.5` veya `rotatable_bonds > 12`) ve daha önce `OracleLedger`'da kenetlenmiş molekülleri ön-filtrelemen hem 3B `GNINA` süresini kısaltır hem de kaliteli cep verisi toplar!
  4. Her tur sonunda `OracleLedger` güncellendikten sonra `train_docking_surrogate(split_seed=42)` ile kenetlenme vekilini büyüyen defter (`600 -> 800 -> 1000`) üzerinde yeniden eğitip bir sonraki turun `MultiObjectiveScorer` nesnesine ver ve tur bazlı vekil/ödül ilerlemesini `results/step8_active_learning_metrics.json` içine kaydet.

---

### Adım 8 — Claude Code (2026-12-07)

**Çapraz denetim (Adım 7):** `tests/test_step7_rl.py` dahil **96/96** test geçti; `src/rl/reinvent_driver.py` ve `src/rl/reinvent_env.py` **hiç değiştirilmedi**. `gnina_runner.py` içindeki sülfoksit SDF kurtarıcısı diskteki gerçek `pool_0210` çıktısı üzerinde doğrulandı: RDKit öncesinde **0** poz okuyabiliyordu, kurtarıcıyla **9/9** poz okunuyor; etiketler, koordinatlar ve yükler korunuyor. Görünen SMILES farkı yalnızca 3B'den türetilen stereodan (`[C@@H]`, `[S@+]`) kaynaklanıyor — düz SMILES, `C22H22N6O2S` formülü ve `LEXHUXVEEUWSLW` InChI iskeleti birebir aynı.

#### 1. Üretilen dosyalar
- `src/active_learning/al_loop.py` — 3 turlu aktif öğrenme orkestratörü (`run_active_learning`, `select_acquisition_batch`, `compute_candidate_descriptors`, CLI).
- `src/active_learning/plot_step8.py` — 6 panelli yayın grafiği; **tüm sayıları** `results/step8_active_learning_metrics.json` ve kâhin defterinden okur.
- `src/active_learning/__init__.py` — tembel (`lazy`) dışa aktarım.
- `configs/experiment.yaml` — yeni `active_learning:` bloğu (`kappa`, `max_per_scaffold`, `rl_steps_per_round`, `candidate_filters`, `pose_dir`).
- `src/scoring/multi_objective.py` — `aggregate_desirabilities()` kamusal kancası (edinim fonksiyonu ödülü **aynı** ağırlıklı geometrik sözleşmeyle yeniden hesaplasın diye).
- `src/docking/campaign.py` — `canonical_smiles_seen()` (yapısal kopya koruması).
- `results/step8_active_learning_metrics.json`, `results/figures/step8_active_learning.png`.
- `data/processed/step8_active_learning/seed_42/round_{1,2,3}/`, `data/processed/al_poses/round_{1,2,3}/` (**3 × 200 poz SDF**).
- `tests/test_step8_active_learning.py` — **25 test**.

#### 2. Bütçe muhasebesi (sert kısıt)
| Kampanya | Faturalanan | Kümülatif |
| :--- | ---: | ---: |
| `initial_pool` (Adım 6) | 400 | 400 |
| `al_round_1` | 200 | 600 |
| `al_round_2` | 200 | 800 |
| `al_round_3` | 200 | **1000** |

Defterde **1001** kayıt var: 1000 faturalanan + 1 faturalanmayan ligand hazırlama hatası (`al_round_1`), yerine 1 yedek aday kondu. **Kalan bütçe `0`.** 1001 kaydın tamamında **kanonik SMILES düzeyinde sıfır kopya** — aynı molekül iki kez ödenmedi.

#### 3. Ana sonuç — vekilin iyimserliği gerçek etiketlerle kapandı
| Tur | Vekil Top-50 tahmini | Gerçek `GNINA` ortalaması | Fark | Menteşe H-bağı | Gerçek Top-10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `8.896` | `5.904` | **`-2.99`** | **`%7.0`** | `6.866` |
| 2 | `8.759` | `7.081` | `-1.68` | `%99.5` | `8.166` |
| 3 | `8.259` | `7.523` | `-0.74` | `%98.0` | `8.435` |

1. turda üretici, vekilin **hiç görmediği** bir bölgeyi buldu: 400 ChEMBL molekülünün %92'si menteşe bağı yaptığı için vekil "menteşe bağı yapmamak" diye bir olasılığı öğrenememişti. Üretici tam oraya gitti ve gerçek kenetlenme skoru `5.90`'a çöktü. 200 gerçek etiketten sonra vekil bunu öğrendi ve üretici gerçek bağlayıcılara döndü. **Aktif öğrenmenin tam olarak yapması gereken şey bu.**

#### 4. Vekil doğruluğu
| Tur | `n` (eğitim+doğ+test) | test `RMSE` | `R²` | `Spearman` | trivial `RMSE` | Sabit 57'lik test `RMSE` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 (Adım 6) | 280+59+57 | `0.4367` | `0.577` | `0.780` | `0.6753` | `0.4367` |
| 1 | 411+91+94 | `0.4319` | `0.821` | `0.900` | `1.0340` | `0.4449` |
| 2 | 543+127+126 | `0.3765` | `0.834` | `0.920` | `0.9314` | `0.3908` |
| 3 | 682+160+154 | `0.3497` | `0.839` | `0.913` | `0.8782` | `0.4127` |

**Metodolojik not:** karma (`hash`) tabanlı kat ataması molekülleri katlarında tutuyor ama test katı da büyüyor, dolayısıyla turlar arası `test_rmse` karşılaştırması tek başına yanıltıcı. Bu yüzden her tur **Adım 6'nın donmuş 57 ChEMBL molekülü** üzerinde ayrıca ölçüldü. O sabit sette kazanç **tekdüze değil** (`0.4367 -> 0.4449 -> 0.3908 -> 0.4127`); dört turun dördü de trivial `0.6717`'yi yeniyor ama 57 molekül dar bir `CNNaffinity` bandında olduğu için 600 üretilmiş molekülün kattığı bilgi oraya yansımıyor. Dürüst okuma: **vekil küresel olarak iyileşti, dağılım-içi dar dilimde değil.**

#### 5. Edinim fonksiyonu — ölçülüp reddedilen tasarım
Bariz formülasyon, kenetlenme istenirliğini `d_docking(μ + κσ)` ile değiştiren eğri-içi `UCB`'dir. 600 moleküllük havuzda `κ ∈ {0,1,2,5,10,20,50}` taraması yapıldı: seçilen partinin ortalama `σ`'sı yalnızca `0.082 -> 0.099` oynadı (havuz ortalaması `0.092`), saf sömürüyle örtüşme hiç `%76`'nın altına inmedi. **Hiçbir `κ` çalışmıyor** ve nedeni "lojistik doyuyor" demekten daha incelikli:
- **Küçük `κ`:** kayma gerçek ama diğer dört terimdeki farkları geçemeyecek kadar küçük; parti neredeyse saf sömürü kalıyor.
- **Büyük `κ`:** `μ + κσ` **her** belirsiz molekül için `%90` çapasını (`8.45`) aşıyor, `d_docking` tüm havuzda `1.0`'a yapışıyor ve kenetlenme terimi hiç ayırt etmez oluyor.

**Ödülü sınırlamak doğru; edinimi sınırlamak değil.** Bonus bu yüzden toplamanın **dışına**, ödül birimlerinde eklendi: `κ · clip(σ / P90(σ), 0, 2)`. `κ = 0.30` ölçülen taramadan seçildi (`σ` `0.082 -> 0.110`, saf sömürüyle örtüşme `%76`). `PAINS` molekülü sıfır ödül alır ve keşif bonusu onu geri kaçıramaz (`test_pains_cannot_be_rescued_by_an_exploration_bonus`).

#### 6. Antigravity'nin Not 4 önerisi — veriyle reddedildi
Öneri, `GNINA` zaman aşımlarını önlemek için `heavy_atoms > 55` / `sa_score > 4.5` / `rotatable_bonds > 12` ön-filtresiydi. Adım 6'nın üç zaman aşımı ölçüldü:

| Molekül | `heavy_atoms` | `rotatable_bonds` | `sa_score` |
| :--- | ---: | ---: | ---: |
| `pool_0096` | 45 | 7 (**medyan**) | 4.35 |
| `pool_0098` | 41 | 8 | **2.84** (medyanın altında) |
| `pool_0252` | 39 | 11 | **3.20** (medyanın altında) |

Üçü de önerilen eşiklerin **altında**. `pool_0098`'i yakalayacak bir kapı, başarılı moleküllerin **~%45**'ini de atardı. Tanımlayıcılar zaman aşımını öngörmüyor. Bunun yerine gevşek **akıl sağlığı** sınırları kullanıldı (`heavy_atoms 15–60`, `rotatable_bonds ≤ 18`, `sa_score ≤ 5.5`, `PAINS` hariç) ve zaman aşımı koruması Antigravity'nin kendi `timeout --kill-after=10s 300s` mekanizmasına bırakıldı. `test_gates_are_not_tuned_to_predict_timeouts` bunu kilitliyor. Sonuç: **3 turda 600 kenetlenmede `0` zaman aşımı.**

#### 7. Kendi bulduğum iki hatam
1. **Ham SMILES dizgisiyle kopya ayıklama.** `randomize_smiles: true` açıkken aynı molekül birden çok yazımla geliyor; dizgi düzeyinde `set` aynı molekülü tek turda **iki kez faturalandırırdı**. Kanonik SMILES ile yapısal ayıklamaya geçildi (`test_deduplication_is_structural_not_by_mol_id`).
2. **`_scaffold_round_robin` kotayı genişletemiyordu.** 2 iskelet × 6 üye, hedef 10 → yalnızca 4 seçiyordu (derinlik her turda kotayı aşıyordu). `(derinlik, iskelet_sırası)` ikilisine göre sıralamayla yeniden yazıldı; `max_per_scaffold` artık **tavsiye niteliğinde**, bütçe kazanır ve kotanın ne zaman esnediği `n_over_scaffold_cap` ile kaydedilir.

#### 8. Dikkat çeken bulgu — `CNN` skorlayıcısına özgü sömürü
Üretilen moleküller `CNNaffinity`'de ChEMBL havuzuna yaklaştı (`7.523` vs `7.730`) ama `Vina` tarafında **yaklaşmadı**: `-6.44` vs `-9.03 kcal/mol` (Erlotinib yeniden kenetlenme referansı `-7.20`). `CNNaffinity` ile `-Vina` arasındaki `Spearman` sıra uyumu turlar boyunca **düşüyor**: `+0.448` (havuz) → `+0.536` (tur 1) → `+0.274` (tur 2) → `+0.186` (tur 3). Ayrıca 2. turda moleküllerin **%72.5**'i ≥2 nitril grubu taşıyor (havuzda **%1.0**), 3. turda %26. Ödül yalnızca `CNN` vekilini gördüğü için üretici o skorlayıcıya özgü bir kimyaya kayıyor. Murcko iskelet sayacı bunu **görmüyor** (her turda 200/200 farklı iskelet) çünkü moleküller yalnızca sikloalkil başlığında farklılaşıyor, tanıma motifi aynı.

#### 9. Donanım ve süre
| | |
| :--- | :--- |
| Toplam | **2 sa 3 dk** (`7405.6 s`) |
| Tur başına `RL` (150 adım) | `144.6 / 124.8 / 125.5 s` |
| Tur başına gerçek `GNINA` (200) | `24.9 / 40.1 / 44.2 dk` |
| Tur başına vekil eğitimi | `19.4 / 29.7 / 38.1 s` |
| Tepe `VRAM` (`RL`) | `0.6061 / 0.6060 / 0.4260 GB` |
| Tepe `VRAM` (vekil) | `≤ 0.0482 GB` |

`3.5 GB` tavanının çok altında; `REINVENT4`, `GNINA` ve `Chemprop` her turda ardışık çalıştı, aralarda `del model; gc.collect(); torch.cuda.empty_cache()` çağrıldı.

#### 10. Testler
`tests/test_step8_active_learning.py` → **25 yeni test**. Toplam **121/121 geçti**.

---

### Adım 9 — Antigravity (2026-12-07)

**Çapraz denetim (Adım 8):** `uv run pytest` → **121/121** geçti. `src/active_learning/`, `src/docking/campaign.py`, `results/step8_active_learning_metrics.json` ve `results/step3_redocking_validation.json` korundu. Adım 9 boyunca **sıfır yeni 3B kenetlenme çağrısı** yapıldı (`OracleLedger` tam `1000/1000` faturalanmış, kalan `0` olarak mühürlü kaldı).

#### 1. Kurulan Paketler ve Çözülen Gerçek Altyapı Tuzakları
- `pyproject.toml` + `uv.lock` içine **`posebusters 0.6.5`** ve **`prolif 2.2.3`** (`+ mdanalysis 2.11.0`) eklendi.
- **Tuzak 1 — `PoseBusters` import anında Türkçe `.venv` yolunda C++ çökmesi:** `posebusters.modules.sucos` yüklenirken `RDKit` C++ `BuildFeatureFactory(os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))` çağırıyor; `.venv` `C:\Users\<kullanıcı>\Desktop\ilaç keşfi projesi` altında olduğu için `OSError: could not be opened` fırlatıyordu ve Windows `spawn` alt süreçlerinde `RDConfig.RDDataDir` tekrar sıfırlanıyordu. Çözüm: `src/utils/paths.py` içine `ensure_ascii_rdkit_datadir()` eklendi (`rdkit/Data` dizinini `ASCII_WORK_DIR/rdbase/Data` altına yansıtır ve her işçi sürecin `initializer` kancasında `posebusters` import edilmeden önce çalıştırılır).
- **Tuzak 2 — `ProLIF` `fp.to_dataframe()` seviye-0 kalıntı adı uyumsuzluğu:** Kristal `AQ4` ile kenetlenmiş `UNL1` ligandları farklı 0. seviye sütun adları ürettiği için naif sütun hizalaması Erlotinib 3B etkileşim parmak izi (`IFP`) benzerliğini sessizce sıfırlıyordu. `_prepare_pose_for_prolif()` içinde monomer bilgisi temizlenip `(protein_residue, interaction)` düzeyinde birleştirilerek kristal `AQ4` öz-benzerliği tam `1.0000` olarak doğrulandı.
- **Tuzak 3 — `PoseBusters` `energy_ratio` iş parçacığı çekişmesi ve `NaN` sızıntısı:** `energy_ratio` varsayılan `num_threads=0` ile her işçide 16 C++ iş parçacığı açıyordu (`num_threads=1` ile sabitlendi) ve konformer gömümü başarısız olan aşırı gergin köprülü bisiklobütan/propellan türevlerinde `NaN` döndürüyordu. `MANDATORY_NON_NA_PB_CHECKS` içine `internal_energy` dahil edilerek bu 18 gergin molekülün sessizce geçmesi engellendi; ayrıca `ASCII_WORK_DIR/step9_validation/posebusters_cache.jsonl` ile kesintiye dayanıklı önbellek kuruldu.

#### 2. Üretilen / Değiştirilen Dosyalar
- `src/utils/paths.py` — `ensure_ascii_rdkit_datadir()` eklendi.
- `src/validation/pose_and_interactions.py` — `PoseBusters` (`config="dock"`), `ProLIF` (`MET769.A` yönlü H-bağı + alt-cep profili + kristal Erlotinib 3B IFP Tanimoto), Morgan yenilik (`< 0.40`), **Genel (`Generic`) Murcko** + **Butina kümeleme (`d <= 0.40`)** + nitril motif sayacı ve ödül istismarı denetçisi.
- `src/validation/plot_step9.py` — metrik JSON ve CSV tablolarından beslenen 6 panelli yayın grafiği.
- `src/validation/__init__.py` — tembel (`lazy`) kamusal API dışa aktarımı.
- `results/step9_validation_metrics.json`, `results/step9_validation_all_poses.csv` (`999` kompleks), `results/step9_validated_top100.csv`, `results/step9_validated_top10.csv`.
- `results/figures/step9_physical_biological_validation.png` — 6 panelli doğrulama görseli.
- `data/structures/top10_validated_poses/rank_01_*.sdf .. rank_10_*.sdf` — Adım 11 (`Py3Dmol` 3B arayüzü) için açıklamalı tek-poz 3B SDF dosyaları.
- `tests/test_step9_validation.py` — pozitif + sentetik negatif kontroller (sterik çarpışma, kopuk bağ uzunluğu, cep-dışı öteleme, Butina motif çökmesi, bütçe kilidi) dahil **7 yeni test**.

#### 3. 999 Komplekslik Ampirik Denetim Sonuçları (Adım 8 Uyarısının Nicel Çözümü)

| Kampanya / Grup | `n` | `PoseBusters` Tam Geçiş | `ProLIF` Yönlü `MET769.A` H-Bağı | İkisi Birlikte (3B Geçerli) | Yenilik (`<0.40`) | Murcko / Generic / **Butina** | Ort. Ağır Atom | Mod #1 `CNNaff` | Mod #1 `Vina` (En İyi) | Ödül İstismarı (`pIC50>8 & Vina>-6.5`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **Kristal Erlotinib (`AQ4`)** | 1 | **%100.0** (22/22) | **Evet** (`Acceptor`, IFP=1.00) | **%100.0** | Eğitimde | 1 / 1 / 1 | 29.0 | — | — | — |
| **GNINA Redock Erlotinib** | 1 | **%100.0** (22/22) | **Evet** (`Acceptor`, IFP=0.60) | **%100.0** | Eğitimde | 1 / 1 / 1 | 29.0 | `6.972` | `-7.171` | %0.0 |
| **`ChEMBL` Havuzu (`B0`)** | 396 | **%98.7** (391) | **%70.7** *(Geometrik %92.4)* | **%69.9** | %0.0 | 392 / 348 / **298** | 35.5 | `7.658` | `-8.463` (`-9.028`) | **%0.0** |
| **`AL Round 1` (`B4`)** | 200 | **%95.5** (191) | **%2.5** (5/200) | **%2.5** | %100.0 | 199 / 134 / **88** | 18.9 | `5.712` | `-6.085` (`-6.843`) | %65.5 *(en iyi mod %31.0)* |
| **`AL Round 2` (`B4`)** | 200 | **%98.5** (197) | **%96.0** (192/200) | **%95.0** | %100.0 | 200 / 82 / **118** | 22.6 | `6.967` | `-6.037` (`-6.396`) | %80.0 *(en iyi mod %58.5)* |
| **`AL Round 3` (`B4`)** | 200 | **%97.0** (194) | **%80.5** (161/200) | **%78.0** | %100.0 | 200 / 125 / **73** | 24.4 | `7.432` | `-6.089` (`-6.443`) | %81.5 *(en iyi mod %58.0)* |
| **Top-100 Doğrulanmış** | 100 | **%100.0** | **%100.0** | **%100.0** | **%100.0** | 95 / 70 / **36** | 25.6 | `7.868` | `-6.279` (`-6.526`) | %70.0 *(30'u fizik-tutarlı)* |
| **Top-10 Fizik-Tutarlı & Çeşitli** | **10** | **%100.0** | **%100.0** (`%90 LYS721`) | **%100.0** | **%100.0** (`0.197`) | **10 / 10 / 8** | **26.8** | **`7.989`** | **`-6.859`** (en iyi `-7.573`) | **%0.0** |

**Temel Bilimsel Teşhisler (Tez Tartışma Bölümü İçin Kritik):**
1. **3B Pozlar Halüsinasyon veya Çarpışma Değil (`%97.0 PoseBusters`):** Üretilen 600 molekülün **hiçbirinde** (`600/600 = %100`) proteinle sterik çarpışma (`minimum_distance_to_protein`) veya hacim örtüşmesi (`volume_overlap_with_protein`) yok. Elenen 18 molekülün tamamı (`Tur 1`'de 9, `Tur 2`'de 3, `Tur 3`'te 6) aşırı gergin köprülü halkaların `internal_energy` konformasyonel gerilim testine takıldı.
2. **`ProLIF` Yönlü H-Bağı vs. Ağır Atom Mesafesi:** Tur 3'te gevşek geometrik temas (`<= 3.6 Å`, herhangi bir mod) `%98.0` iken, Mod #1 üzerinde hem mesafe hem `D-H...A` açısını zorlayan `ProLIF` `MET769.A` H-bağı **`%80.5`** (`%73.0 HBAcceptor`, Erlotinib ile aynı yönelim) çıktı. Yani gevşek mesafe ölçütü ~%17.5 oranında açısal olarak zayıf temasları H-bağı sayıyordu; `ProLIF` bunları ayıkladı.
3. **`CNNaffinity` vs `Vina` Ayrışmasının Mekanizması:** `CNNaffinity` nitril sayısıyla güçlü pozitif korelasyon (**`r = +0.604`**) gösterirken, fiziksel `Vina` enerjisi molekül büyüklüğü (`heavy_atoms`, **`r = -0.304`**) ve **arka hidrofobik cep temas sayısı** (`LYS721/LEU764/THR766/ASP831`, **`r = -0.398`**) ile ölçekleniyor. Üretici `22–24` ağır atomlu kompakt siyano-pirol/pirazol-triazol motifleriyle `CNN` skorunu yükseltti (`7.43`), ancak `35.5` ağır atomlu `ChEMBL` moleküllerinin aksine arka cebi tam doldurmayan küçük ligandlar `Vina` dispersiyon enerjisinde `-6.1 kcal/mol`'de kaldı. Ayrıca `Tur 3`'te `200/200` farklı Murcko iskeleti raporlanırken **Butina kümelemesi (`Tanimoto d <= 0.40`) gerçekte yalnızca `73` kemotip olduğunu** (en büyük küme tek başına `49/200 = %24.5`) ortaya koydu.
4. **Çok-Kapılı Aşama 5 Filtresinin Değeri:** `PoseBusters (22/22)` + `ProLIF MET769.A` + `Yenilik (< 0.40)` + `PAINS-free` kapılarından **351** özgün aday geçti; buna fiziksel `Vina <= -6.5 kcal/mol` tutarlılık şartı ve Butina kemotip çeşitlendirmesi eklendiğinde **68** fizik-tutarlı aday ve Erlotinib'i hem `3D CNNaffinity` (`7.989` vs `6.972`), hem `pIC50 LCB` (`8.888` vs `8.002`), hem `QED` (`0.666` vs `0.418`) eksenlerinde geçip fiziksel `Vina` enerjisinde (`-6.859`, Rank #5 `al3_0175_6e6334a1` için **`-7.573 kcal/mol`**, 3 arka-cep teması ve `0.60` Erlotinib 3B IFP benzerliği) yakalayan **Top-10 özgün aday** elde edildi.

#### 4. Testler
`tests/test_step9_validation.py` → **7 yeni test**. Toplam **`128/128` geçti (`73 s`)**.

#### 5. Claude Code İçin Notlar (`Adım 10` — Tam Ablasyon Matrisi `B0–B4 x 3 Seed` + `beta` Duyarlılık Analizi)
1. **Yeniden Kullanılabilir Doğrulama API'si (`src/validation`):**
   - 2B yenilik, genel Murcko, Butina kümeleme ve `IntDiv1`: `from src.validation import compute_novelty_and_chemotypes, compute_internal_diversity`.
   - 3B kenetlenmiş pozlar için fiziksel + biyolojik denetim: `load_pose_record()`, `evaluate_posebusters(pose_mols, cache_path=...)` (önbellekli!), `evaluate_prolif_interactions(pose_mols, config=cfg)` ve kampanya özeti `summarize_validated_subset(df, config=cfg)`.
2. **Kâhin Defteri Koruması (`data/processed/docking_oracle_calls.jsonl`):**
   - `test_step8_active_learning.py` ve `tests/test_step9_validation.py`, kanonik `Seed 42` defterinin (`data/processed/docking_oracle_calls.jsonl`) tam **`1000/1000`** faturalanmış çağrıda kapalı olduğunu doğrular. **Bu dosyaya ekleme yapma veya üzerine yazma!**
   - `CLAUDE.md` Kural 2.4 uyarınca `N = 1.000` bütçesi **koşu başınadır**:
     - `B1`, `B2` ve `B3` (`3 tohum: 42, 1337, 2026`) + `beta in {0.0, 0.5, 1.0, 2.0}` duyarlılık koşuları eğitim sırasında aktif öğrenme yapmaz (`0` ek RL-içi 3B kenetlenme; `B1` yalnızca tekil potens, `B2`/`B3` statik vekil kullanır; `150` RL adımı koşu başına yalnızca `~2.2 dk` sürer!).
     - Ablasyon tablosunda `B1`, `B2`, `B3` kollarının gerçek 3B yapısal kalitesini (`GNINA Vina/CNNaffinity`, `PoseBusters`, `ProLIF MET769.A` ve *Reward Hacking* oranı) ölçmek için her kolun ürettiği **Top-K** adayları (ve gerekirse `Seed 1337 / 2026` koşularını) **ayrı, koşuya özel JSONL defterleriyle (`ledger_path=...`)** kenetleyip `src.validation` üzerinden birebir aynı metriklerle denetleyebilirsin; koşu süresi / bütçe planını deney tasarımında şeffafça raporla.
3. **Adım 3 ve Adım 9 Çapalarının Korunması:**
   - `results/step3_redocking_validation.json`, `results/step9_validation_metrics.json`, `results/step9_validated_top10.csv` ve `data/structures/top10_validated_poses/*.sdf` dosyaları Adım 11 (`Streamlit + Py3Dmol` 3B arayüzü) tarafından doğrudan okunacaktır; kendi ablasyon çıktılarını `results/step10_*` ve `results/figures/step10_*` olarak kaydet.

---

### Adım 10 — Claude Code (2026-12-10)

**Çapraz denetim (Adım 9):** `uv run pytest` → **128/128** geçti. `src/validation/`, `results/step9_*`,
`results/step3_redocking_validation.json` ve `data/structures/top10_validated_poses/*.sdf` korundu.
Kanonik kâhin defteri (`data/processed/docking_oracle_calls.jsonl`) **1001 kayıt / 1000 faturalanmış**
olarak mühürlü kaldı; Adım 10 bu dosyaya **tek bir satır bile yazmadı**.

#### 1. Teslimatlar

- `src/ablation/runner.py` — kesintiye dayanıklı 24 kollu matris koşucusu (üret → seç → kenetle → doğrula).
- `src/ablation/report.py` — tohumlar arası `ortalama ± örneklem std` toplayıcı; yayın tabloları.
- `src/ablation/plot_step10.py` — 6 panelli yayın figürü.
- `results/step10_ablation_metrics.json` — 24 kolun ham metrikleri (tüm tabloların **tek** kaynağı).
- `results/step10_ablation_table.csv`, `results/step10_beta_sensitivity.csv`,
  `results/step10_per_arm_metrics.csv`, `results/step10_ablation_tables.md`.
- `results/figures/step10_ablation.png`.
- `tests/test_step10_ablation.py` — **30** test. Toplam paket: **158/158**.

#### 2. Deney tasarımı kararları (raporlanabilir olması için açıkça kaydedildi)

1. **Sabit kenetlenme tohumu (`docking_seed = 42`).** Kollar arası fark molekülden gelmeli, kenetleyicinin
   stokastiğinden değil. Tohum değişkeni yalnızca **üretim** tarafında taşınır.
2. **Kol başına ayrı defter (`ledger_path`).** `CLAUDE.md` Kural 2.4'teki `N = 1000` bütçesi *koşu başınadır*;
   tek bir paylaşılan defter kolları birbirinin bütçesinden harcatırdı.
3. **Yeniden kullanım harcama değildir.** Aynı molekül ikinci kez seçilirse `reused_from` künyesiyle kaydedilir
   ve `counts_against_budget = false` olur. `B4` tohum 1337'de **39**, tohum 2026'da **86** çağrı bu yolla
   korundu (faturalanan: **960** ve **913**; ikisi de `1000` sınırının altında).
4. **`B4` kasıtlı olarak asimetriktir.** Tohum 42, Adım 8'in mühürlü `1000` çağrısını **sıfır yeni kenetlenme**
   ile yeniden kullanır (`1000/1000`); tohum 1337 ve 2026 tam 3 turlu aktif öğrenmeyi baştan koşar.
5. **Top-K kırpılmaz.** Gömülemeyen moleküller paydada kalır (bkz. §4.2).

#### 3. Sonuçlar

**3.1 Ablasyon merdiveni** (`Top-100`, 3 tohum, `ortalama ± örneklem std`)

| Kol | CNNaff | 3B'ye gömülebilir | PoseBusters | MET769 H-bağı | Özgünlük | Ödül hilesi | Tahmini pIC50 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `B0` sanal tarama | **7.637 ± 0.121** | 1.000 | **1.000** | **0.880** | 0.000 | **0.043** | 9.012 |
| `B1` ham RL | 5.499 ± 0.469 | 0.637 ± 0.347 | 0.573 | 0.243 | **1.000** | 0.657 | 10.148 |
| `B2` + çok-amaçlı | 6.452 ± 0.193 | 0.997 | 0.973 | 0.193 | 0.987 | 0.341 | 9.187 |
| `B3` + LCB (`β=1`) | 6.517 ± 0.350 | 1.000 | 0.967 | 0.247 | 0.970 | 0.230 | 9.632 |
| `B4` + aktif öğrenme | 6.356 ± 0.784 | 1.000 | 0.827 | 0.550 | 1.000 | 0.790 | 9.677 |

**3.2 `β` duyarlılığı** (`B3`, her `β` için 3 tohum) — **tezin birinci katkısının doğrudan kanıtı**

| `β` | Ödül hilesi | Ödül hilesi (en iyi poz) | Tahmini pIC50 (ort.) | `pIC50 > 8` oranı | CNNaff | MET769 | Özgünlük | SA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.0` | 0.341 ± 0.077 | 0.040 | 9.187 | 1.000 | 6.452 | 0.193 | 0.987 | 3.240 |
| `0.5` | 0.243 ± 0.045 | 0.013 | 9.631 | 1.000 | 6.478 | 0.160 | 0.983 | 3.096 |
| `1.0` | 0.230 ± 0.125 | 0.023 | 9.632 | 0.977 | 6.517 | 0.247 | 0.970 | 3.443 |
| `2.0` | **0.073 ± 0.040** | **0.000** | **8.223** | **0.630** | **6.995** | **0.480** | 0.730 ± 0.225 | **2.685** |

- Ödül hilesi `β` ile **tek yönlü** düşüyor: `%34.1 → %24.3 → %23.0 → %7.3`.
- `β=2`, en iyi poz kriterine göre hileyi **tam olarak sıfırlayan** tek ayardır.
- **En keskin kanıt potens tahmininin kendisinde:** `β=2`, topluluğun ortalama tahminini `9.19`'dan
  **`8.22`**'ye çeker — `B0`'ın gerçek `ChEMBL` aktiflerinin okuduğu `9.01` bandına. Diğer tüm ayarlarda
  model Top-100'ün **%100**'üne `pIC50 > 8` verir; `β=2`'de bu oran `%63`'e iner. Yani LCB cezası üreticiyi,
  topluluğun *kendinden emin biçimde yanıldığı* bölgeden geri çekiyor. (`B1` tohum 42'nin `pIC50 = 11.62`
  ortalaması — hiçbir gerçek EGFR inhibitörünün ulaşmadığı bir değer — cezasız halin ne olduğunu gösterir.)
- `β=2` afiniteden **ödün vermiyor, kazandırıyor** (`CNNaff 6.45 → 7.00`; menteşe H-bağı `%19 → %48`;
  `SA 3.24 → 2.69`). **Tek bedel özgünlükte:** `%98.7 → %73.0 ± %22.5` — beklenen mekanizma, çünkü `σ` eğitim
  dağılımına yakın yerde küçüktür. **Önerilen yapılandırma: `B3` + `β=2`.**

**3.3 Negatif sonuç — `B4` hile direncinde `B3`'ü geçemiyor**

`B4` tam sistem olmasına rağmen ödül hilesi oranı `%79.0 ± 21.7` (`B3`: `%23.0`) ve bu, en iyi poz kriterinde
de ayakta kalıyor (`%56.3`), yani poz sıralaması artefaktı değil. Üç `B4` tohumunun **hepsinde**
`pIC50 > 8` oranı `1.000`. Mekanizma: `B4`'ün seçimini **kenetlenme vekili** yapar ve **o vekilin üzerinde
hiçbir belirsizlik cezası yoktur**. `LCB` yalnızca potens topluluğunu korur; döngüye ikinci bir sömürülebilir
model girince hile oradan geri gelir. Bu, tezin iddiasını **olumsuz örnekle** güçlendiren bir bulgudur:
belirsizlik cezası döngüdeki *her* vekil için gereklidir.

> `B4` tohum 42'nin `PoseBusters %100` + `MET769 %97` + `CNNaff 7.17` okuması, moleküllerin menteşe
> temasını fiziksel olarak geçerli pozda kurduğunu gösterir; zayıf olan `Vina` skorudur (`-5.94`).
> Menteşe H-bağı bağlanma için **gerekli ama yeterli değildir**. Adım 12 bu ayrımı açıkça yazmalıdır.

**3.4 Determinizm kontrolü.** `B3_s42_b0` ile `B2_s42` bağımsız olarak koşulmuş iki ayrı koldur ve
**17 metrik sütununda birebir aynı** sonucu vermiştir. `β=0`'da `LCB = μ − 0·σ = μ`, yani `B2`'nin ödülü;
aynı tohum aynı molekülleri üretir. Boru hattının tekrarlanabilirliğinin bağımsız kanıtıdır.

#### 4. Adım 9 modülüne yapılan iki müdahale (ikisi de **eklemeli**, hiçbir Adım 9 çıktısı değişmedi)

**4.1 `PoseBusters` zaman sınırı (`configs/experiment.yaml` → `validation.posebusters_timeout_sec: 300`).**
`PoseBusters`'ın iç zaman sınırı yoktur; enerji-oranı testi `RDKit` konformer üretimi çağırır ve bu, ham
RL'in (`B1`) ürettiği dejenere kaynaşmış polisiklik kafeslerde **pratikte hiç dönmez** — tek bir ligand
**6,5 CPU-saati** yakıp matrisi kendi arkasında kilitledi. `evaluate_posebusters` artık `per_chunk_timeout_sec`
alıyor; **varsayılan `None`**, yani Adım 9'un koştuğu yol **bayt bayt aynıdır** ve sonuçları yeniden
üretilebilir. Süre aşan poz `posebusters_timeout = True` ile işaretlenir, **başarısız sayılır** (iyimser değil,
karamsar yönde) ve **önbelleğe yazılmaz**. Matris genelinde **55 / 2.289 poz** (`%2.4`) bu yolla feda edildi;
oran `posebusters_timeout_rate` sütununda her kol için raporlanır. `tests/test_step9_validation.py` → **7/7**.

> Not: `ProcessPoolExecutor` başlamış bir görevi iptal edemez, bu yüzden `multiprocessing.Pool.terminate()`
> kullanıldı; havuz öldürülmeden önce **biten işler hasat edilir**, böylece kesinti tamamlanmış hesabı çöpe atmaz.

**4.2 Payda düzeltmesi — bilimsel bütünlük hatasıydı.** `ETKDGv3` ile gömülemeyen moleküllerin pozu yoktur,
dolayısıyla doğrulama tablosundan **sessizce düşerler**: bir kolun *en kötü* önerileri kendi karnesinden
silinir. `B1_s1337` bu yüzden `PoseBusters %74.1` okuyordu; kolun kendi Top-K'sı üzerinden gerçek oran
**`%20.0`** idi (`B1_s42`: `%82.3` → `%56.0`). Metrikler artık kolun **kendi Top-K'sı** üzerinden de
raporlanıyor (`topk_*` sütunları + `dockable_rate`); eski "pozlananlar üzerinden" çerçeveleme de korundu,
böylece iki okuma karşılaştırılabilir. `topk.csv` geri doldurmasıyla **hiçbir kol yeniden koşulmadı ve
hiç `GNINA` bütçesi harcanmadı**.

#### 5. Düzeltilen hata — `B4` kimlik çakışması

`stage_select`, her kol için `arm_id`-kapsamlı `mol_id` üretiyordu. `B4`'ün adayları ise Adım 8'den
**zaten kenetlenmiş** gelir ve **defteri o kimliklerle anahtarlanmıştır**. Üstüne yazmak hata vermez,
**sessizce sıfır pozlu bir kol** üretirdi — ki bu bilimsel sonuç gibi okunurdu. `mol_id` kolonu varsa artık
korunur. İki test bunu çiviliyor (`test_b4_keeps_the_ids_its_ledger_is_keyed_on`,
`test_an_arm_without_ids_still_gets_arm_scoped_ones`).

#### 6. Bütçe denetimi (kol kol)

| Kol | Faturalanan | Sınır | Durum |
| :--- | :--- | :--- | :--- |
| `B0`–`B3` (21 kol) | `0`–`100` | `1000` | ✅ |
| `B4_s42_b1` | `1000` | `1000` | ✅ (Adım 8'in defteri, **0 yeni çağrı**) |
| `B4_s1337_b1` | `960` | `1000` | ✅ (`39` yeniden kullanım) |
| `B4_s2026_b1` | `913` | `1000` | ✅ (`86` yeniden kullanım) |
| **Kanonik defter** | **`1000 / 1000`** | — | ✅ **mühürlü, değiştirilmedi** |

Tohum `1337` ve `2026` için kenetlenme vekilleri **mühürlü defterden** eğitildi, sıfır yeni çağrıyla
(`RMSE 0.3358` / `0.3214`).

---

### Adım 11 — Claude Code (2026-12-10), Antigravity adına

> Sıra kuralı gereği bu adım Antigravity'nindi. Antigravity'nin kullanım kotası tükendiği
> için kullanıcı bu adımı Claude Code'un yapmasını istedi. Adım 12 yine Claude Code'dadır.

**Çapraz denetim (Adım 10):** `uv run pytest` → **158/158** geçti; çalışma ağacı temiz;
kanonik kâhin defteri **1001 kayıt / 1000 faturalanmış** olarak mühürlü. Adım 11 boyunca
**sıfır yeni 3B kenetlenme çağrısı** yapıldı ve `results/step9_*`, `results/step3_*`,
`data/structures/top10_validated_poses/*.sdf` dosyalarının hiçbiri değiştirilmedi.

#### 1. Teslimatlar

- `src/ui/data_access.py` — Adım 3/9/10 çıktıları için **salt okunur** yükleyiciler, menteşe
  geometrisi (`hinge_contact`), `PoseBusters`/`ProLIF` döküm tabloları, eğitim potens dağılımı.
- `src/ui/pocket_view.py` — `py3Dmol` sahne kurulumu (reseptör, iki ligand, menteşe kalıntısı,
  ölçülen H-bağı silindiri, cep kalıntıları, yüzey).
- `src/ui/radar.py` — ödül ağırlıklarını eksen etiketlerine taşıyan çok-amaçlı radar;
  vekil-vs-gerçek kenetlenme ikizi; ağırlıklı geometrik agrega.
- `src/ui/app.py` — Streamlit sayfası: 3B cep + karar kartı + 6 kanıt sekmesi.
- `scripts/run_ui.py` — ön denetimli, varsayılanı `localhost` olan başlatıcı.
- `results/figures/step11_pocket_preview.html` — sunucusuz bakılabilen bağımsız 3B kopya.
- `tests/test_step11_ui.py` — **38** test. Toplam paket: **196/196**.

#### 2. Tasarım kararları

1. **Arayüz hiçbir şey hesaplamaz, yalnızca raporlar — bir istisna dışında.** Menteşe H-bağı,
   çizilebilmesi için reseptörden **yeniden ölçülür**. Bu yalnızca ölçüm Adım 9'un kaydıyla
   uyuşuyorsa dürüsttür; test bunu 10 liderin tamamında `±0.005 Å` toleransla doğrular
   (`test_redrawn_hinge_distance_matches_the_sealed_measurement`).
2. **Radar ekrandaki beş eksenden yayımlanmış skora gider.** `weighted_geometric_score`,
   Adım 9'un `b4_surrogate_score` ve `b4_real_docking_score` değerlerini `1e-4` toleransla
   birebir yeniden üretir. Okuyucu kartın altındaki sayıyı inanç üzerine kabul etmek zorunda değil.
3. **Eksenler eşit ağırlıkta değil ve radar bunu söyler.** Etiketler ödül ağırlığını taşır
   (`0.30 / 0.30 / 0.15 / 0.15 / 0.10`), aksi halde büyük bir çokgen küçük eksenleri abartır.
4. **Vekil ile gerçek ayrı çizilir.** `d_docking` kenetlenme vekilinin vaadi, `d_real_docking`
   `GNINA`'nın gerçekte döndürdüğü. Adım 10 ödül hilesinin tam da bu boşlukta yaşadığını
   gösterdiği için arayüz ikisini sessizce birleştirmez; fark `0.15`'i aşarsa uyarır.
5. **Türkçe yol güvenliği, geçici çözümle değil, kök nedeni kaldırarak.** Hiçbir dosya yolu
   C/C++ okuyucusuna verilmez: yapılar Python'la bayt olarak okunur ve bellekten ayrıştırılır
   (`MolFromMolBlock`), reseptör `py3Dmol`'e metin olarak geçer. Bu yüzden `ASCII` köprüsüne
   bu yolda gerek kalmaz (`test_structures_are_read_without_handing_a_path_to_a_cpp_reader`).

#### 3. Potens kalibrasyonu — eklenmesi gerektiğini veri söyledi

Top-10'un tahmini `pIC50` değerleri `8.47`–`10.17` aralığında. Çıplak gösterilseydi okuyucu
`10.17`'yi "daha iyi" diye okurdu. Küratörlenmiş `9.035` ölçümün dağılımı ise: medyan `6.95`,
`%90` dilim `8.62`, **`%99` dilim `9.61`**, en yüksek `11.00`. Yani bu tahminler **ölçülmüş
aktiflerin ince üst kuyruğunda** — Adım 10'un üretken koşular için bulduğu doygunluk imzasının
aynısı. Arayüz artık her tahmini bu dağılıma yerleştirir ve `%99` dilimin üstündeyse açıkça uyarır:
*"bu molekülü destekleyen asıl kanıt tahmini potensi değil, fiziksel kanıttır."* Eşikler
`data/processed/egfr_ic50_curated.csv`'den okunur, sabit kodlanmaz (Kural 2.1); bir test bunu
dosya içeriğine bakarak zorlar.

#### 4. Güvenlik ve dayanıklılık

- **Varsayılan bağlanma `localhost`.** `streamlit run`'ın kendi varsayılanı tüm arayüzleri dinler
  ve yayımlanmamış tarama sonuçlarını yerel ağa açardı; `scripts/run_ui.py` bunu daraltır ve
  ağa açılmayı açık bir `--lan` tercihine dönüştürür.
- **Kaldırma tarihi geçmiş iki Streamlit API'si** (`use_container_width`, `st.components.v1.html`)
  düzeltildi. İlki güncel yazımıyla (`width='stretch'`) değiştirildi; ikincisi `py3Dmol` için
  iframe şart olduğundan tek bir `embed_html()` uyum katmanında toplandı — ileride kaldırılırsa
  değişecek tek yer orası.
- **Eksik çıktı, sayfanın içinde değil, başlatmadan önce yakalanır** ve hangi adımın ürettiği
  söylenir (`MissingArtifactError`, `scripts/run_ui.py --check-only`).

#### 5. Doğrulama

- Streamlit'in kendi `AppTest` koşucusuyla sayfa **sıfır istisnayla** render edildi.
- **Tüm etkileşim durumları** sürüldü: 10 liderin her biri, 3 Erlotinib referansı, vekil/gerçek
  anahtarı, 7 görünüm kutusunun her biri ve "hepsi kapalı" uç durumu — hiçbirinde hata yok.
- `tests/test_step11_ui.py` → **38/38**; tam paket → **196/196**.

---

### Adım 12 — Claude Code (2026-12-10) — SON ADIM

**Çapraz denetim (Adım 11):** `uv run pytest` → **196/196** geçti; çalışma ağacı temiz;
kanonik kâhin defteri **1001 kayıt / 1000 faturalanmış** mühürlü. Adım 12 boyunca
**sıfır yeni 3B kenetlenme çağrısı** yapıldı.

#### 1. Teslimatlar

- `src/audit/reproducibility.py` — 29 kontrollük bağımsız denetim; başarısızlıkta sıfır-dışı çıkış
  kodu döndürdüğü için rapor değil **kapı** olarak da kullanılabilir.
- `src/audit/leakage_impact.py` — stereokimyasal kemotip örtüşmesinin ölçülmüş etkisi.
- `results/step12_reproducibility_audit.json` / `.md` — tam döküm, her kontrolün yöntemiyle.
- `results/step12_statistical_summary.csv` — tüm kollar, `ortalama ± örneklem std`.
- `results/step12_leakage_impact.json` — tohum tohum sızıntı ölçümü.
- `results/step12_final_report.md` — akademik sonuç raporu (Türkçe).
- `README.md` — kurulum, çalıştırma, sonuçlar ve sınırlılıklar (İngilizce).
- `tests/test_step12_audit.py` — **17** test. Toplam paket: **213/213**.

#### 2. Denetimin tasarım ilkesi

Boru hattını yeniden koşup kendisiyle uyuştuğunu görmek yalnızca determinizmi kanıtlar;
ablasyon matrisi bunu zaten göstermişti. Bu yüzden kontrollerin **25'i** yayımlanmış sayıyı
**kaynak dosyadan, onu üreten fonksiyonu çağırmadan** yeniden hesaplar:

| Yeniden hesaplanan | Nasıl |
| :--- | :--- |
| İskelet bölmesi sızıntısı | İskeletler SMILES'ten RDKit ile yeniden türetildi, bölmeler kesiştirildi |
| Özgünlük | Morgan parmak izleri sıfırdan kuruldu, 9.035 moleküle karşı `BulkTanimoto` |
| Yeniden kenetlenme RMSD | Poz SDF'lerinden simetri-duyarlı `CalcRMS` |
| Potens metrikleri | Kayıtlı 5 üye yeniden yüklendi, test kümesinde yeniden skorlandı |
| Menteşe mesafesi | MET769 omurga amidi reseptör PDB'sinde bulunup her poz için yeniden ölçüldü |
| Kâhin bütçesi | Ham JSONL satırları yeniden sayıldı, `Counter` ile çift faturalama arandı |
| Kol agregaları | Kol kayıtlarından yeniden indirgendi, `src/ablation/report.py` atlanarak |
| PoseBusters toplamları | 22 ayrı boolean kolon yeniden sayıldı |

Yeniden hesaplanamayan kontroller `independent=False` ile işaretlenir ve raporda
*"ok (consistency)"* olarak ayrı gösterilir — bunlar doğrulama değil, dosyaların birbiriyle
tutarlı olduğunun kontrolüdür. Bir kontrol **istisna fırlatırsa başarısız sayılır**, sessizce
rapordan düşmez.

#### 3. Denetimin bulduğu kusur — ve sınırlandırılması

Denetim ilk koşuda **2 başarısızlık** verdi. İkisi de incelendi:

**(a) İskelet bölmesi — gerçek bir metodoloji farkı.** Adım 4, iskeletleri
`MolToSmiles(GetScaffoldForMol(mol))` ile tanımlamış; bu varsayılan **stereokimyayı korur**.
Bu tanım altında bölme **tamamen sızıntısızdır** (3 tohumda da 0). Ancak konvansiyonel
Bemis-Murcko iskeleti stereokimyayı yok sayar. Düzleştirildiğinde 3.306 iskelet kimliği
3.201'e iniyor ve test bölmesinin **%7,2–13,9'u** eğitimle kemotip paylaşıyor.

Bildirmek yeterli değildi; etkisi **ölçüldü**. Kayıtlı topluluklar test kümesinde örtüşen
moleküller dahil ve hariç yeniden skorlandı:

| Tohum | Tüm test RMSE | Örtüşenler hariç | Yalnızca örtüşenler |
| :--- | :--- | :--- | :--- |
| 42 | 0,7379 | 0,7465 | 0,6476 |
| 1337 | 0,8043 | 0,8243 | 0,6671 |
| 2026 | 0,8320 | 0,8484 | 0,5797 |

Örtüşen moleküller gerçekten daha kolay — sızıntı gerçek ve beklenen yönde. Ama toplam etki
**ortalama +0,015, en kötü +0,020 RMSE**; raporlanan tohumlar arası saçılmanın (±0,0395)
**içinde**. Kusur gerçektir, bildirilmiştir, maddi değildir. Gelecek çalışma için not:
iskelet bölmesi stereokimyadan bağımsız tanımla yapılmalı.

**(b) Determinizm kontrolü — benim kontrolüm yanlıştı.** `B3(β=0)` ile `B2`, 46 sayısal
metrikten 45'inde birebir aynı; tek fark `pic50_lcb_mean`. İnceleyince bunun bir *anotasyon*
kolonu olduğu görüldü: her kol kendi β'sıyla hesaplıyor (`B3(β=0)`: μ − 0·σ = 9,456;
`B2`: varsayılan β ile 8,700). Seçilen moleküller **özdeş** (`pic50_mean_pred` ikisinde de
9,4560). Kontrol β-bağımlı anotasyonları dışlayacak şekilde düzeltildi ve üstüne **LCB
formülünün kendisini** doğrulayan iki yeni kontrol eklendi (β=0 → `LCB == μ`;
β>0 → `LCB < μ`).

#### 4. En güçlü tekrarlanabilirlik sonucu

Kayıtlı 5 üyeli topluluklar yeniden yüklenip test kümesinde yeniden skorlandığında
Adım 5'in yayımladığı metrikleri **üç tohumda da birebir** verdi:

| Tohum | Adım 5 RMSE | Yeniden skorlanan | Fark |
| :--- | :--- | :--- | :--- |
| 42 | 0,7379 | 0,7379 | < 10⁻⁴ |
| 1337 | 0,8043 | 0,8043 | < 10⁻⁴ |
| 2026 | 0,8320 | 0,8320 | < 10⁻⁴ |

R² için de aynı (0,6393 / 0,6047 / 0,6479). Bu, bir eğitilmiş model hakkında yapılabilecek
en güçlü tekrarlanabilirlik iddiasıdır: eğitim betiğinin koştuğu değil, **diskteki ağırlıkların
bugün aynı sayıları verdiği**.

#### 5. Denetimin kendisi test edildi

Kendisi başarısız olamayan bir denetim süstür. `tests/test_step12_audit.py` her kontrol
türünün **ayırt ettiğini** doğrular: bütçesi aşan sahte bir kol defteri yaratılır ve
kontrolün bunu yakaladığı; aynı molekülü iki kez faturalayan bir defterde çift faturalama
kontrolünün düştüğü ama toplam kontrolünün geçtiği; istisna fırlatan bir kontrolün rapora
**başarısız olarak** girdiği test edilir.

#### 6. Proje durumu

- **12/12 adım tamamlandı.**
- **213/213 test geçiyor.**
- **29/29 bağımsız denetim kontrolü tekrarlanıyor.**
- Kanonik kâhin defteri **1.000/1.000** faturalanmış, mühürlü.
- Çalışma ağacı temiz.

---

### Yayın hazırlığı — Claude Code (2026-12-10), 12 adımın dışında

Kullanıcı isteğiyle yapılan iki ek iş. **Yeni bir adım değildir**, 12 adımlık plan
kapandı; bilimsel hiçbir sonuç değişmedi.

#### 1. Paylaşılabilir statik sonuç sayfası (`web/`)

Tek HTML dosyası + üç veri dosyası (`results.json`, `ligands.json`, `receptor.pdb`),
tamamı `scripts/build_web_data.py` ile projenin kendi çıktılarından üretiliyor —
elle girilmiş sayı yok. İçerik: ödül sömürüsü çerçevesi, β duyarlılık panelleri,
B0–B4 ablasyon merdiveni, `1M17` cebinin etkileşimli 3B görünümü (kristal Erlotinib
ile liderlerimizin üst üste bindirilmesi, MET769 menteşe H-bağı mesafeleriyle),
Top-10 tablosu ve Adım 12 denetim özeti.

Grafik disiplini: çift eksenli grafik yok — β panelleri doğrusal β ekseninde küçük
çoklu paneller, ablasyon oranları sıfır tabanlı çubuk, CNNaffinity ise ekseninin
sıfırdan başlamadığı panelde yazılı olan bir nokta grafiği. σ'sı ortalamasını aşan
tek hata çubuğu (B1 menteşe oranı) sessizce kırpılmıyor: eksende kapaksız bırakılıp
panele açık bir not düşülüyor.

#### 2. Mutlak yolların göreli yola çevrilmesi (`scripts/scrub_absolute_paths.py`)

Depo herkese açık yayınlanacağı için kullanıcı adı taşıyan mutlak yollar temizlendi:
**114 dosyada 6.260 yol**. Bu aynı zamanda gerçek bir hata düzeltmesidir —
`src/ablation/runner.py` defterden `output_sdf` okuyup `Path(...).exists()` çağırıyor,
dolayısıyla başka bir makinenin mutlak yolu her pozu sessizce atlıyordu.

**Antigravity için önemli:** bu işlem `data/processed/docking_oracle_calls.jsonl`
(mühürlü defter), `results/step3_redocking_validation.json` ve
`results/step8_active_learning_metrics.json` dosyalarına da dokundu. Mührü kırmak
kullanıcının açık kararıydı ve değişmezlik kanıtlandı:

- Script yalnızca yol tutan alanlara dokunur; **diğer her alanı bayt bayt karşılaştırır**
  ve biri değişecek olsa işlemi iptal eder (hiçbir dosyada iptal olmadı).
- 24 kâhin defterinin yol alanları çıkarılmış içeriği öncesi/sonrası
  **SHA-256 ile parmaklandı: tüm digest'ler aynı.** Toplam **5.400 faturalanmış /
  705 yeniden kullanılmış** çağrı değişmedi; kanonik defter hâlâ **1.000/1.000**.
- **213/213 test** ve **29/29 bağımsız denetim kontrolü** temizlikten sonra da geçiyor.
- Adım 12 denetiminin üç çıktı dosyası yeniden koşumda **bayt bayt aynı** üretildi.

Prose içindeki yol örnekleri (`CLAUDE.md`, `PROGRESS.md`, `README.md`,
`src/utils/paths.py`) `C:\Users\<kullanıcı>\...` yer tutucusuna çevrildi; Türkçe
karakter/boşluk sorununu anlatan açıklamalar olduğu gibi korundu.

Ayrıca `LICENSE` (MIT) ve `.gitattributes` eklendi — ikincisi Git'in `.sdf`/`.pdb`
gibi sütun hassasiyeti olan moleküler dosyalarda satır sonu dönüşümü yapmasını
engelliyor.
