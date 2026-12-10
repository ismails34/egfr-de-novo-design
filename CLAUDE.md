# Ortak Yapay Zeka Anayasası (`CLAUDE.md` / `AGENTS.md`)

Bu proje **iki yapay zeka ajanı (Antigravity ve Claude Code)** tarafından **sıralı paslaşma (ping-pong)** yöntemiyle geliştirilmektedir. Kullanıcı her adımın sonunda tamamlanan çıktıyı diğer yapay zekaya iletir.

---

## 1. İkili Çalışma (Ping-Pong) Protokolü — KESİN KURALLAR

1. **Tek Adım Kuralı (İş Tekrarı Yasak):**
   - **Tek sayılı adımlar (`Adım 1, 3, 5, 7, 9, 11`):** **Antigravity** tarafından yapılır.
   - **Çift sayılı adımlar (`Adım 2, 4, 6, 8, 10, 12`):** **Claude Code** tarafından yapılır.
   - Sıra sana geldiğinde **önce `PROGRESS.md` ve `git log -n 3` çıktısını kontrol et**. Diğer ajanın tamamladığı işi **kesinlikle baştan yazma veya ezme**.
2. **Önce Kısa Çapraz Denetim (30 Saniyelik Doğrulama):**
   - Kendi adımına başlamadan önce bir önceki ajanın ürettiği dosya/testleri hızlıca doğrula. Küçük bir entegrasyon pürüzü varsa düzeltip raporda belirt; kritik mimari hata varsa kullanıcıya bildir.
3. **Kendi Adımını Tamamla, Test Et ve Kaydet:**
   - Yalnızca sıradaki **tek adımı** uçtan uca tamamla, testlerini çalıştır, `PROGRESS.md` tablosunda kendi adımını `[x]` olarak güncelle ve anlamlı bir `git commit` at (`Step N (<Agent>): ...`).
4. **Standart Devir Teslim Çıktısı (Zorunlu):**
   - Yanıtının en sonunda kullanıcının kopyalayıp diğer yapay zekaya yapıştırabileceği net bir **`=== DEVİR TESLİM RAPORU ===`** bloğu ver:
     - Tamamlanan adım ve oluşturulan/değiştirilen dosyalar
     - Çalıştırılan doğrulama/test sonuçları ve üretilen metrikler
     - Sıradaki ajanın yapması gereken **bir sonraki adımın net özeti** ve dikkat etmesi gereken arayüz/dosya yolları

---

## 2. Kritik Mühendislik ve Donanım Kuralları

1. **Merkezi Konfigürasyon (`configs/experiment.yaml`):**
   - Hiçbir Python dosyasında rastgele tohum (`42, 1337, 2026`), hedef protein (`1M17`, `AQ4`, `MET769`/`MET793`), bütçe (`1000 = 400 + 3*200`) veya eşik değerleri elle sabitlenmemelidir (`hardcode` yasak). Tüm sabitler `src.utils.config.load_config()` üzerinden okunmalıdır.
2. **Türkçe Karakter ve Boşluk Güvenliği (`src/utils/paths.py`):**
   - Proje dizini (`C:\Users\<kullanıcı>\Desktop\ilaç keşfi projesi`) Türkçe Unicode karakterler (`İ`, `ç`, `ş`) ve boşluk içerir.
   - C/C++ tabanlı kimya kütüphaneleri (`RDKit` C++ dosya okuyucu/yazıcıları, `Open Babel`, `AutoDock Vina`, `GNINA`) bu yollarda çökebilir veya dosya bulamayabilir.
   - C++ araçlarına/CLI ikililerine dosya verirken **her zaman** `src/utils/paths.py` içindeki `ASCII_WORK_DIR` (`C:/Users/Public/egfr_de_novo_work`), `stage_to_ascii()`, `sync_from_ascii()` ve `to_wsl_path()` yardımcılarını kullan!
3. **8 GB VRAM Donanım Disiplini (RTX 4060 Laptop GPU, 16 GB RAM):**
   - `Chemprop v2`, `REINVENT4` ve `GNINA` **ardışık (sequential)** çalışmalıdır; aynı anda iki ağır model GPU belleğinde tutulmamalıdır.
   - Aşamalar arasında `del model; gc.collect(); torch.cuda.empty_cache()` çağrılmalı ve tepe VRAM kullanımı `<= 3.5 GB` bandında tutulmalıdır.
4. **Bilimsel Bütünlük ve Veri Sızıntısı Önleme:**
   - Eğitim/Doğrulama/Test ayrımı rastgele değil, **Bemis-Murcko İskelet Bölmesi (`Scaffold Split`: 80/10/10)** ile yapılmalıdır.
   - Gerçek 3B `GNINA` çağrı bütçesi koşu başına kesin olarak **`N = 1.000`** (`400` başlangıç + `3 tur x 200` aktif öğrenme) ile sınırlandırılmalıdır.

---

## 3. 12 Adımlık Sıralı İş Bölümü Planı

| Adım | Sorumlu Ajan | Kapsam ve Teslimatlar |
| :--- | :--- | :--- |
| **Adım 1** | **Antigravity** | Mimari iskelet, `configs/experiment.yaml`, `src/utils/paths.py` (ASCII köprüsü), `CLAUDE.md`/`AGENTS.md`, `PROGRESS.md`, `git init`. |
| **Adım 2** | **Claude Code** | **Aşama 0A:** Python/`uv` ortam kurulumu (`pyproject.toml`, temel paketler, `pytest`) + RCSB PDB'den `1M17` indirme, su/artefakt temizliği, `AQ4` (Erlotinib) kristal ligandını ayırma, `MET769` doğrulaması ve kenetlenme kutusu (`data/structures/1M17_box.json`) çıkarma. |
| **Adım 3** | **Antigravity** | **Aşama 0B:** 3B kenetlenme sarmalayıcısı (`src/docking/gnina_runner.py` — WSL2 `GNINA 1.3.2` + `Vina` fallback) ve `1M17` **Erlotinib (`AQ4`) Redocking** doğrulama testi (`RMSD < 2.0 Å` ve referans skor kaydı). |
| **Adım 4** | **Claude Code** | **Aşama 1:** `ChEMBL` EGFR (`CHEMBL203`) veri indirme (~6k molekül), tuz/duplikat/PAINS temizliği, `pIC50`/`QED`/`SA-Score` hesabı, 3 tohumlu `Bemis-Murcko` iskelet bölmesi ve **`B0` (Virtual Screening Baseline)** metrikleri. |
| **Adım 5** | **Antigravity** | **Aşama 2A:** 5'li `Chemprop v2` (D-MPNN) Deep Ensemble eğitimi (`pIC50`), test/kalibrasyon metrikleri ($\sigma(x)$ OOD analizi) ve `LCB` ($\mu - \beta\sigma$) çıkarım modülü (`src/models/potency_ensemble.py`). |
| **Adım 6** | **Claude Code** | **Aşama 2B:** Çok-amaçlı ilaç-benzerliği & güvenlik skorlayıcısı (`QED + SA + ADMET hERG/DILI + PAINS` — `src/scoring/multi_objective.py`) + iskeletçe çeşitli **başlangıç 400 molekülün** 3B kenetlenmesi ve ilk **Kenetlenme Vekil D-MPNN** modelinin eğitimi. |
| **Adım 7** | **Antigravity** | **Aşama 3:** `REINVENT4` üretken RL entegrasyonu + Murcko iskelet çeşitlilik hafızası + özel ödül köprüsü (`B1`, `B2`, `B3` modları) + ardışık GPU VRAM telemetrisi ve duman testi (*smoke test*). |
| **Adım 8** | **Claude Code** | **Aşama 4:** 3-Turlu **Aktif Öğrenme Köprüsü** (`3 tur x 200` aday seçimi -> gerçek 3B kenetlenme -> kenetlenme vekilini yeniden eğitme -> toplam `1.000` bütçe kontrolü; Tam Sistem **`B4`**). |
| **Adım 9** | **Antigravity** | **Aşama 5:** Fiziksel ve biyolojik doğrulama boru hattı (`Oxford PoseBusters` 18 test + `ProLIF` `MET769`/`MET793` menteşe H-bağı + Morgan Tanimoto `< 0.40` yenilik filtresi). |
| **Adım 10** | **Claude Code** | **Aşama 6A:** Kesintiye dayanıklı tam **Ablasyon Deney Koşucusu** (`B0–B4 x 3 Seed` + `beta in {0.0, 0.5, 1.0, 2.0}` duyarlılık analizi) ve yayın kalitesinde karşılaştırma tabloları/grafikleri. |
| **Adım 11** | **Antigravity** | **Aşama 6B:** İnteraktif 3B Karar Destek Arayüzü (`Streamlit` + `Py3Dmol`: `1M17` cebinde kristal Erlotinib vs. bizim Top-10 özgün molekülümüz, H-bağları ve çok-amaçlı radar kartları). |
| **Adım 12** | **Claude Code** | **Son Denetim & Rapor:** Tüm metriklerin bağımsız tekrarlanabilirlik denetimi, istatistiksel özet (`mean ± std`), `README.md` kullanım kılavuzu ve akademik bitirme/makale sonuç raporu. |
