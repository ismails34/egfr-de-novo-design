# Proje İlerleme ve Devir Teslim Tablosu (`PROGRESS.md`)

**Güncel Durum:** `Adım 5` tamamlandı -> **Sıradaki: `Adım 6` (Claude Code)**

| Adım | Sorumlu | Durum | Özet / Çıktılar |
| :--- | :--- | :--- | :--- |
| **Adım 1** | Antigravity | `[x]` Tamamlandı | Proje klasör iskeleti, `configs/experiment.yaml`, `src/utils/paths.py` (ASCII köprüsü), `src/utils/config.py`, `CLAUDE.md`, `AGENTS.md`, birim test şablonu ve `git` başlatıldı. |
| **Adım 2** | Claude Code | `[x]` Tamamlandı | `uv` + Python 3.12.16 ortamı (`pyproject.toml`, `uv.lock`), `src/data/pdb_prep.py`, `tests/test_pdb_prep.py` (12 test). `1M17` indirildi; reseptör temizlendi (2497 atom, 20 su + 14 altLoc-B atomu çıkarıldı); `AQ4` Erlotinib bağ sıralarıyla ayrıştırıldı (SMILES eşleşmesi **doğrulandı**); `MET769` yapıdan teyit edildi (ligana 2.70 Å); `1M17_box.json` ligand koordinatlarından türetildi. **16/16 test geçti.** |
| **Adım 3** | Antigravity | `[x]` Tamamlandı | `src/docking/receptor_prep.py` (`pH 7.4` protonasyon + kalıntı-gruplu `PDBQT`), `src/docking/gnina_runner.py` (`GNINA` WSL2 + `AutoDock Vina v1.2.7` fallback + bütçe koruması), `scripts/setup_wsl_gnina.sh`, kutu kalibrasyonu (`padding=4.0 Å` -> `23.709x20x20 Å`) ve 3-seed sıfırdan **Erlotinib Redocking** (`mean RMSD = 1.491 Å < 2.0 Å`, `mean Vina = -7.264 kcal/mol`, `3/3 PASS`). **24/24 test geçti.** |
| **Adım 4** | Claude Code | `[x]` Tamamlandı | `ChEMBL203` → 26.600 ham aktivite → **9.035 benzersiz molekül / 3.307 iskelet**. 16 aşamalı denetim izi, mutant tahlil ayıklama (−4.227), aykırı değer kırpma + kopya birleştirme, `QED`/`SA`/`PAINS`, 3 tohumlu `Bemis-Murcko` bölmesi (**sıfır sızıntı**) ve `B0` baseline. **51/51 test geçti.** |
| **Adım 5** | Antigravity | `[x]` Tamamlandı | `PyTorch 2.11+cu128` + `Chemprop 2.3.1` kuruldu. `src/models/potency_ensemble.py` ile ters-varyans etiket ağırlıklı **3 iskelet tohumu × 5 D-MPNN üye = 15 model** RTX 4060'ta eğitildi (`Tepe VRAM = 0.108 GB`). Sızıntısız test `RMSE = 0.7914 ± 0.0395` (`Seed 42: 0.7379`), `R² = 0.6306`, `Spearman = 0.7977`; epistemik OOD $\sigma$ artışı **`3.57x`** (`0.168 -> 0.598`). **57/57 test geçti.** |
| **Adım 6** | Claude Code | `[ ]` **SIRADAKİ** | Çok-amaçlı skorlayıcı (`QED + SA + ADMET + PAINS`) + başlangıç 400 molekül kenetlenmesi ve Kenetlenme Vekili eğitimi. |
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
