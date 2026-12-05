# 1. Proje Derin Araştırma Dosyası: Moleküler Yapay Zeka ve De Novo İlaç Keşfi (AI for Drug Discovery)

**Önerilen Tam Proje Başlığı:**
> **Belirsizlik-Duyarlı Vekil Kâhin (`Uncertainty-Aware D-MPNN Surrogate`), Aktif Öğrenmeli 3B Kenetlenme (`GNINA`) ve Fiziksel Geçerlilik Doğrulaması (`PoseBusters`) ile 8 GB Laptopta Çok-Amaçlı De Novo İlaç Tasarımı: Akciğer Kanseri (`EGFR`) Uygulaması**

---

## 1. Projeyi Sıfırdan Anlama Rehberi (Senin İçin Kavramsal Özet)

Geleneksel ilaç keşfinde bir ilacın laboratuvardan eczaneye ulaşması ortalama **10–12 yıl** ve **2 milyar dolardan fazla** maliyet gerektirir; çünkü olası ilaç-benzeri moleküllerin uzayı $10^{60}$ civarındadır (evrendeki atom sayısından bile büyük). Yapay zeka mühendisliği burada **"aramak" yerine "hedefe özel sıfırdan molekül tasarlamak" (*De Novo Design*)** için devreye girer.

Jüri karşısında veya kodu yönetirken hakim olman gereken **7 temel kavram**:

1. **`SMILES` ve Moleküler Çizgeler:** Kimyasal bir molekülün bilgisayar dilindeki metin karşılığıdır. Örneğin aspirin `CC(=O)Oc1ccccc1C(=O)O` dizisiyle gösterilir. Üretken dil/dizi modelleri (`REINVENT4`) harf harf geçerli `SMILES` üretirken, Çizge Sinir Ağları (`Chemprop D-MPNN`) atomları **düğüm (node)**, kimyasal bağları **kenar (edge)** olarak okur.
2. **Hedef Protein — `EGFR` (`PDB: 1M17`) ve `Erlotinib`:** Küçük Hücreli Dışı Akciğer Kanseri (*NSCLC*) hücrelerinin kontrolsüz çoğalmasına neden olan **Epidermal Büyüme Faktörü Reseptörü (`EGFR`)** tirozin kinaz proteinidir. `RCSB PDB` veritabanındaki **`1M17`** kodlu 3 boyutlu kristal yapının içinde, gerçek hayatta kanser hastalarında kullanılan FDA onaylı **Erlotinib** (kristal kodu: `AQ4`) ilacı hedef cebe kenetlenmiş halde durur! Yani elimizde "mükemmel ilacın o cebe nasıl oturduğunun" gerçek X-ışını kanıtı vardır.
3. **`pIC50` (Biyoaktivite Gücü):** İlacın kanser proteinini durdurma gücüdür:
   $$\text{pIC}_{50} = -\log_{10}(\text{IC}_{50})$$
   Değer ne kadar yüksekse ilaç o kadar düşük dozda etkilidir ($\text{pIC}_{50} \ge 7.0$ güçlü inhibitör, $\ge 8.0$ çok güçlü aday demektir).
4. **`QED` ve `SA-Score`:** Yapay zekanın ürettiği her güçlü molekül hap olamaz. **`QED`** ($0\text{–}1$ arası) molekülün ağızdan alınabilir ilaç benzerliğini; **`SA-Score`** ($1\text{–}10$ arası, $1=$ çok kolay, $10=$ imkansız; hedef $\le 3.5$) kimyagerin bu molekülü laboratuvarda gerçekten sentezleyip sentezleyemeyeceğini ölçer.
5. **`ADMET` ve Toksisite (`hERG`, `DILI`, `PAINS`):** Harika görünen pek çok aday klinik deneylerde kalp ritmini bozduğu (**`hERG`** kanal blokajı) veya karaciğeri zehirlediği (**`DILI`**) için çöpe gider. Ayrıca **`PAINS`** filtreleri deney tüpünde sahte pozitif sinyal veren hileli kimyasal grupları eler.
6. **3B Moleküler Kenetlenme (`Molecular Docking — GNINA`):** Üretilen 2B molekülün 3 boyutlu uzayda katlanıp `EGFR` proteininin aktif cebine anahtar-kilit gibi oturup oturmadığını hesaplar. **`GNINA`**, klasik fizik tabanlı enerji hesabını (`kcal/mol`, ne kadar negatifse bağlanma o kadar güçlü, ör. $-9.5\text{ kcal/mol}$) **3 Boyutlu Evrişimli Sinir Ağı (`3D-CNN`)** poz skoruyla (`CNNscore` ve `CNNaffinity`) birleştiren modern açık kaynak araçtır.
7. **`Met769` (`Met793`) Menteşe Hidrojen Bağı ve `PoseBusters`:** Gerçek `EGFR` ilaçlarının neredeyse tamamı proteinin "menteşe (*hinge*)" bölgesindeki **`Met769`** (`1M17` kristal numaralandırması; güncel UniProt karşılığı **`Met793`**) amino asidiyle hidrojen bağı kurar. **`ProLIF`** bu bağın kurulup kurulmadığını kontrol eder; Oxford Üniversitesi'nin **`PoseBusters`** kütüphanesi ise molekülün atomlarının protein duvarıyla fiziksel olarak çarpışmadığını (*steric clash*) 18 testle doğrular.

---

## 2. Literatürdeki 3 Kritik Darboğaz ve Bizim Özgün Mühendislik Katkımız

> [!IMPORTANT]
> **Bitirme Projesi ve Makale Değeri Nereden Geliyor?**
> Sıradan öğrenci projeleri yalnızca hazır `REINVENT` çalıştırıp `QED` maksimize eder. Ancak gerçek literatürde (MIT *PMO Benchmark*, Harvard *TDC*, Oxford *PoseBusters*) çözülmesi gereken **3 büyük mühendislik problemi** vardır ve bizim projemiz tam olarak bu üçünü 8 GB bir laptopta çözer:

1. **Problem 1 — Ödül İstismarı (*Reward Hacking / Adversarial Molecules*):**
   * *Sorun:* Pekiştirmeli öğrenme (`REINVENT4`), ödül olarak yalnızca bir sinir ağının (`QSAR`) tahmin ettiği $\mu(x) = \widehat{\text{pIC}}_{50}$ değerini kullanırsa; ajan, sinir ağının eğitim verisi dışındaki (*Out-of-Distribution*) kör noktalarını sömürür. Ağın $\text{pIC}_{50} = 10.5$ sandığı ama gerçekte 3B cebe hiç sığmayan uydurma moleküller üretir.
   * *Bizim Çözümümüz:* MIT'nin `Chemprop v2` (**Directed Message Passing Neural Network — D-MPNN**) mimarisinden farklı tohumlarla **5'li Topluluk (*5-Fold Deep Ensemble*)** eğitiyoruz ve ödülü **Belirsizlik-Cezalı Alt Güven Sınırı (*Lower Confidence Bound — LCB*)** olarak tanımlıyoruz:
     $$R_{\text{potency}}(x) = \mu(x) - \beta \cdot \sigma(x)$$
     Ajan eğitim dağılımından uzaklaştığı anda 5 model arasındaki standart sapma $\sigma(x)$ büyür ve ödül otomatik düşer!

2. **Problem 2 — 8 GB Laptopta 3B Kenetlenme Hesaplama Darboğazı:**
   * *Sorun:* RL döngüsünde üretilen $10.000$ molekülün her birine doğrudan 3B fiziksel kenetlenme (`Vina / GNINA`) koşturmak tek laptopta saatler/günler sürer.
   * *Bizim Çözümümüz:* **Aktif Öğrenmeli Vekil Kenetlenme Döngüsü (*Active Learning Surrogate Docking*)**. Toplam gerçek 3B `GNINA` çağrı bütçesini **$N = 1.000$** ile sınırlıyoruz (MIT *Practical Molecular Optimization* örneklem verimliliği standardı). Başlangıçta $400$ molekül `GNINA` ile kenetlenip hızlı bir D-MPNN "Kenetlenme Vekili" eğitilir; her RL turu sonunda en yüksek edinim skorlu $200$ yeni aday gerçek `GNINA` ile kenetlenip vekil model güncellenir ($400 + 3 \times 200 = 1.000$ çağrı). Sonuç: **~10 kat hızlanma** ve gerçek 3B yapısal yönlendirme!

3. **Problem 3 — Fiziksel Olarak İmkansız 3B Pozlar (*AI Hallucinated Poses*):**
   * *Sorun:* Oxford `PoseBusters` makalesi (2024), yapay zeka tabanlı pek çok yöntemin yüksek skorlu ama bağ uzunlukları bozuk veya protein atomlarıyla iç içe geçmiş (*clash*) fiziksel olarak imkansız pozlar ürettiğini kanıtladı.
   * *Bizim Çözümümüz:* Üretilen en iyi adayları yalnızca skora göre sıralamıyoruz; **`PoseBusters` 18-kriterli fiziksel geçerlilik filtresinden** ve **`ProLIF` `Met769` menteşe hidrojen bağı doğrulamasından** geçirip FDA onaylı gerçek kanser ilacı **Erlotinib** referansıyla kıyaslıyoruz.

---

## 3. Uçtan Uca Sistem Mimarisi ve Referans Akademik Kurumlar

* **MIT (Coley, Green & Barzilay Labs):** `Chemprop v2` (D-MPNN), `ADMET-AI` ve *PMO (Practical Molecular Optimization — NeurIPS 2022)* örneklem bütçesi protokolü.
* **AstraZeneca MolecularAI:** `REINVENT4` (Prior + RL + Murcko İskelet Çeşitlilik Hafızası).
* **Harvard Medical School (Zitnik Lab):** `PyTDC` (*Therapeutics Data Commons* — veri bölme, ADMET ve ilaç kıyaslama standartları).
* **Oxford University (OPIG — Prof. Charlotte Deane):** `PoseBusters` fiziksel doğrulama standardı.
* **Pittsburgh / Koes Lab:** `GNINA 1.3` (3D-CNN destekli moleküler kenetlenme).

```mermaid
flowchart TD
    Data["1. Veri Katmanı (CPU)\nChEMBL EGFR pIC50 + PyTDC ADMET + PDB: 1M17 (Erlotinib)"] --> Scaffold["İskelet Bölme (Bemis-Murcko Split)\nVeri Sızıntısını Önleme"]
    Scaffold --> Ensemble["2. Vekil Kâhin Katmanı (GPU ~1.5 GB)\n5x Chemprop v2 D-MPNN Ensemble (pIC50 + Belirsizlik)"]
    Scaffold --> InitDock["Başlangıç 400 Molekül GNINA 3B Kenetlenme\n+ Kenetlenme Vekil D-MPNN Eğitimi"]
    Ensemble --> RL["3. Üretken RL Döngüsü (GPU ~1.8 GB)\nREINVENT4 + Murcko Çeşitlilik Hafızası"]
    InitDock --> RL
    RL --> Reward["Çok-Amaçlı LCB Ödülü:\n(mu - beta*sigma) + Vekil CNNaffinity + QED + SA + ADMET - PAINS"]
    Reward --> AL["4. Aktif Öğrenme Köprüsü (3 Tur x 200 Aday)\nGerçek GNINA 3D-CNN Kenetlenme (GPU ~2.2 GB) -> Vekili Güncelle"]
    AL --> RL
    AL --> Val["5. Fiziksel ve Biyolojik Doğrulama\nOxford PoseBusters (18 Test) + ProLIF (Met769 H-Bağı) + Yenilik (Tanimoto < 0.4)"]
    Val --> UI["6. İnteraktif 3B Karar Destek Arayüzü\nPy3Dmol Cep Görünümü: Erlotinib vs. Bizim Top-10 Yeni Molekülümüz"]
```

---

## 4. RTX 4060 (8 GB VRAM) + 16 GB RAM Donanım ve Süre Analizi

> [!TIP]
> **Neden Bu Proje RTX 4060'ta "Sıfır Bellek Krizi" Yaşatır?**
> Görüntü/video modellerinin aksine moleküler çizgeler ortalama 25–40 atomdan oluşur! Ayrıca `Chemprop`, `REINVENT4` ve `GNINA` aşamaları **ardışık (sequential)** çalışır; hiçbir zaman aynı anda iki ağır model GPU belleğinde tutulmaz.

| Aşama / Bileşen | Donanım Kullanımı | Tahmini Tepe VRAM | Tahmini Süre (RTX 4060) |
| :--- | :--- | :--- | :--- |
| **0. Ortam & `1M17` Erlotinib Redocking Testi** | CPU + GPU (`GNINA v1.3.2`) | ~1.8 GB | 2 – 5 Dakika |
| **1. ChEMBL EGFR (~6k molekül) Temizleme & İskelet Bölme** | CPU (`RDKit` + `PyTDC`) | 0 GB (RAM < 3 GB) | 3 – 5 Dakika |
| **2. 5'li `Chemprop v2` D-MPNN Ensemble Eğitimi (`pIC50`)** | GPU (`bf16/fp32`) | ~1.2 – 2.0 GB | 10 – 20 Dakika |
| **3. `GNINA` 3B Kenetlenme (1.000 molekül toplam bütçe)** | GPU (3D-CNN + Vina CPU iş parçacıkları) | ~2.0 – 2.8 GB | 25 – 45 Dakika / Koşu |
| **4. `REINVENT4` Çok-Amaçlı RL + Aktif Öğrenme (3 Tur)** | GPU (`Prior` + `Agent` RNN/Transformer) | ~1.5 – 2.2 GB | 20 – 35 Dakika / Koşu |
| **5. `PoseBusters` + `ADMET-AI` + `ProLIF` Son Doğrulama** | CPU + Hafif GPU | ~1.5 GB | 5 – 10 Dakika |
| **Tüm Ablasyon Matrisi (5 Yöntem × 3 Seed = 15 Koşu)** | Otomatik Boru Hattı | **Tepe ≤ 3.5 GB VRAM** | **Toplam ~8 – 12 Saat** |

*Opsiyonel Ekstra Şov:* En son seçilen yalnızca **Top-20** molekül için MIT'nin kör difüzyon kenetlenme modeli **`DiffDock-L`** (`samples_per_complex=3`, tekil sıra ile ~5.5–6.5 GB VRAM) çalıştırılıp `GNINA` pozlarıyla RMSD uyumu çapraz doğrulanabilir.

---

## 5. Bilimsel Deney Tasarımı, Ablasyon Matrisi ve Başarı Kriterleri

Makale ve bitirme tezi savunmasında "modelimiz iyi çalıştı" demek yetmez; her bir mühendislik katkısının ne işe yaradığını **3 farklı rastgele tohum (`seed = 42, 1337, 2026`)** üzerinden aşağıdaki ablasyon tablosuyla kanıtlayacağız:

| Kod | Deney / Model Varyantı | Açıklama ( Neyi Test Ediyor? ) |
| :--- | :--- | :--- |
| **`B0`** | **ChEMBL Veri Seti Tarama (Virtual Screening Baseline)** | Yeni molekül üretmeden mevcut veri setindeki en iyi moleküllerin dağılımı ve **Erlotinib** referans skoru. |
| **`B1`** | **Naif `REINVENT4` (Yalnızca Tekil $\mu(x)$ `pIC50` Ödülü)** | Belirsizlik cezası ve yapısal kenetlenme yok -> *Reward Hacking* ve yüksek belirsizlik/zayıf kenetlenme oluştuğunu kanıtlar! |
| **`B2`** | **`REINVENT4` + Çok-Amaçlı `QED + SA + ADMET` (Belirsizlik Cezasız)** | İlaç-benzerliği düzelir ama D-MPNN hala dağılım dışı moleküllerde aşırı iyimser tahminler yapar. |
| **`B3`** | **`REINVENT4` + Belirsizlik Cezalı `LCB` ($\mu - \beta\sigma$), Sabit Vekil (Aktif Öğrenmesiz)** | *Reward hacking* kesilir; ancak kenetlenme vekili yeni keşfedilen iskelet bölgelerinde güncellenmediği için 3B cep uyumu sınırlı kalır. |
| **`B4 (Bizim Tam Sistem)`** | **`REINVENT4` + `LCB` ($\mu - \beta\sigma$) + 3-Turlu Aktif Öğrenmeli `GNINA` + `PoseBusters` Filtresi** | Hem yüksek bağlanma enerjisi, hem düşük toksisite, hem yüksek çeşitlilik, hem de fiziksel olarak geçerli 3B poz oranı! |

### Ölçülecek Birincil Metrikler
1. **Yapısal Bağlanma Kalitesi:** Gerçek `GNINA` **Top-10 ve Top-100 Ortalama Vina Affinity (`kcal/mol`)** ve **3D `CNNaffinity`** skoru (Erlotinib referansından, ör. $\approx -8.5\text{ ile }-9.2\text{ kcal/mol}$ bandından daha iyi veya eşdeğer yeni iskeletler).
2. **Fiziksel ve Biyolojik Geçerlilik Oranı (%):** Top-100 adayın kaç tanesi **Oxford `PoseBusters` tüm 18 testini eksiksiz geçiyor** ve kaç tanesi **`Met769` (`Met793`) menteşe hidrojen bağını** koruyor? (`B1` vs `B4` farkı burada çok çarpıcı çıkacaktır!)
3. **Ödül İstismarı (*Reward Hacking*) Oranı:** Vekil modelin yüksek tahmin ettiği ($\widehat{\text{pIC}}_{50} > 8$) ama gerçek 3B `GNINA` kenetlenmesinde başarısız olan ($> -6.5\text{ kcal/mol}$) "sahte şampiyonların" yüzdesi.
4. **Kimyasal Yenilik (*Novelty*) ve İskelet Çeşitliliği (*IntDiv / Scaffold Diversity*):** Eğitim setindeki en yakın moleküle **Morgan Parmak İzi Tanimoto Benzerliği $< 0.40$** olan (yani kopya olmayan, patentlenebilir düzeyde özgün) geçerli molekül oranı.
5. **Örneklem ve Donanım Verimliliği:** 1.000 `GNINA` çağrı bütçesinde ulaşılan **Top-10 AUC**, duvar saati süresi (dakika) ve tepe VRAM (GB).

---

## 6. Risk Analizi ve Hazır "B Planları"

* **Risk 1:** WSL2 üzerinde `GNINA` GPU kütüphane (`libcudnn`) çakışması yaşanırsa -> **Çözüm:** `GNINA` resmi GitHub sayfasında statik/Docker ve hazır Linux binary (`gnina.1.3.2`) sunar; yine de sorun olursa `--no_gpu` bayrağıyla Vina fizik motoru + hızlı `smina` veya `AutoDock Vina` Python bağlaması (`vina` paketi) birebir aynı arayüzle devreye girer.
* **Risk 2:** `beta` belirsizlik katsayısı çok büyük seçilirse ($\beta > 2.0$) ajan yeni kimyasal uzay keşfetmekten korkup eğitim setinin etrafında kalabilir (*aşırı muhafazakarlık*) -> **Çözüm:** $\beta \in \{0.0, 0.5, 1.0, 2.0\}$ duyarlılık analizi yapacağız; bu zaten tezdeki en güzel hiperparametre grafiklerinden biri olacak!
* **Etik & Güvenlik Notu:** Çalışma tamamen kanser tedavisine yönelik teröpatik kinaz inhibisyonu üzerinedir; çift-kullanımlı (*dual-use*) veya zararlı bileşik üretimi içermez ve yalnızca halka açık `ChEMBL / PDB` verilerini kullanır.
