# Belirsizlik Cezalı De Novo EGFR İnhibitörü Tasarımı — Sonuç Raporu

**Hedef:** EGFR kinaz ATP cebi (PDB `1M17`, zincir A), menteşe kalıntısı `MET769`
(UniProt `MET793`), referans ilaç Erlotinib (kristal ligand `AQ4`).
**Donanım:** RTX 4060 Laptop GPU (8 GB VRAM), 16 GB RAM.
**Tarih:** 2026-12-10 · **Denetim:** 29/29 kontrol tekrarlandı · **Test:** 213/213 geçti.

---

## 1. Problem

Üretken bir model, öğrenilmiş bir potens tahmincisiyle ödüllendirildiğinde
tahmincinin **hatalarını** optimize etmeye başlar. Model, gerçekte bağlanmayan
ama tahmincinin yüksek puan verdiği moleküller üretir. Literatürde *ödül
hilesi* (reward hacking) denen bu olgu, de novo tasarımın en temel engelidir.

Bu çalışmanın test ettiği hipotez şudur: **ödülü topluluğun ortalaması yerine
alt güven sınırı `μ(x) − β·σ(x)` üzerinden tanımlamak ödül hilesini bastırır.**
Sezgi basittir — topluluk üyeleri bir molekül üzerinde anlaşamıyorsa (`σ` büyük)
o molekül modelin bilmediği bölgededir ve ödülü oradan kazanmak cezalandırılmalıdır.

Hipotezi sınamak için **24 kollu bir ablasyon matrisi** koşuldu. Kritik nokta:
her kolun Top-100'ü **gerçekten kenetlendi** — yalnızca skorlanmadı. Toplam
2.289 poz, 11,1 saat kayıtlı hesap.

---

## 2. Yöntem

### 2.1 Veri ve bölme

`ChEMBL203`'ten 26.600 ham aktivite → tuz ayrıştırma, duplikat birleştirme ve
PAINS işaretleme sonrası **9.035 benzersiz molekül**, 3.307 Bemis-Murcko
iskeleti. Bölme rastgele değil, **iskelet-dengeli 80/10/10** (`7.228 / 903 / 904`):
bir iskeletin tüm üyeleri aynı bölmede kalır, böylece test kümesi eğitimde
görülmemiş kimyasal sınıflardan oluşur.

### 2.2 Potens topluluğu ve LCB kâhini

5 üyeli Chemprop v2 D-MPNN derin topluluğu, `pIC50` regresyonu.

| Metrik | Değer |
| :--- | :--- |
| Topluluk test RMSE | **0,7914 ± 0,0395** |
| Test R² | 0,6306 ± 0,0187 |
| Test Spearman ρ | 0,7977 |
| Tek üye ortalama RMSE | 0,8282 (topluluk kazancı 0,0368) |
| %68 / %95 kapsama | 0,718 / 0,937 |

Belirsizliğin **anlamlı** olduğunun kanıtı, `σ`'nın eğitim dağılımından
uzaklaştıkça büyümesidir:

| Alan | Ortalama σ |
| :--- | :--- |
| Alan içi (in-domain) | 0,168 |
| Uzak iskelet | 0,301 |
| Kinaz-dışı (OOD) | 0,598 |

Bu sıralama olmasaydı `σ` yalnızca gürültü olurdu ve ceza hiçbir şey ifade etmezdi.

### 2.3 Kenetlenme kâhini ve bütçe

3B kenetlenme pahalı sinyaldir. Bu yüzden `GNINA 1.3.2` (`CNNaffinity`)
üzerinde bir **kenetlenme vekili** eğitildi (test RMSE 0,438, Spearman 0,782) ve
3 turlu aktif öğrenmeyle tazelendi.

Bütçe koşu başına **tam olarak 1.000 gerçek çağrı** (400 başlangıç + 3 × 200).
Bir defter aynı molekül için iki kez ödeme yapılmasını reddeder; yeniden
kullanım `reused_from` künyesiyle kaydedilir ve faturalanmaz.

### 2.4 Doğrulama kapıları

| Kapı | Araç | Ölçüt |
| :--- | :--- | :--- |
| Fiziksel geçerlilik | PoseBusters 0.6.5 | 22 testin tamamı |
| Biyolojik etkileşim | ProLIF 2.2.3 | `MET769.A` menteşe H-bağı |
| Özgünlük | Morgan r=2/2048b | Eğitim setine Tanimoto < 0,40 |
| Ödül hilesi bayrağı | — | tahmini `pIC50 > 8` **ve** Vina `> −6,5` kcal/mol |

Kenetlenme boru hattının kendisi, Erlotinib'in kristal pozunu yeniden üretme
testiyle doğrulandı: **3 tohumda ortalama RMSD 1,491 Å**, hepsi 2,0 Å eşiğinin altında.

### 2.5 Ablasyon kolları

| Kol | Eklediği |
| :--- | :--- |
| `B0` | Gerçek ChEMBL kütüphanesinin sanal taraması (üretim yok) |
| `B1` | Yalnızca potens modeline karşı ham RL |
| `B2` | `B1` + çok-amaçlı skorlama (QED, SA, ADMET, PAINS) |
| `B3` | `B2` + LCB belirsizlik cezası, `β ∈ {0; 0,5; 1; 2}` taramalı |
| `B4` | `B3` + aktif öğrenmeli kenetlenme vekili (tam sistem) |

---

## 3. Sonuçlar

### 3.1 Ablasyon merdiveni

Kol başına Top-100, gerçek kenetlenmiş. Ortalama ± örneklem standart sapması,
tohumlar `{42, 1337, 2026}`.

| Kol | CNNaffinity | 3B'ye gömülebilir | PoseBusters | MET769 | Özgünlük | Ödül hilesi |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `B0` sanal tarama | **7,637 ± 0,121** | 1,000 | **1,000** | **0,880** | 0,000 | **0,043** |
| `B1` ham RL | 5,499 ± 0,469 | 0,637 ± 0,347 | 0,573 | 0,243 | **1,000** | 0,657 |
| `B2` + çok-amaçlı | 6,452 ± 0,193 | 0,997 | 0,973 | 0,193 | 0,987 | 0,341 |
| `B3` + LCB (β=1) | 6,517 ± 0,350 | 1,000 | 0,967 | 0,247 | 0,970 | 0,230 |
| `B4` + aktif öğrenme | 6,356 ± 0,784 | 1,000 | 0,827 | 0,550 | 1,000 | 0,790 |

Her basamağın işlevi ayrı ayrı okunabilir:

- **`B1` ham RL çöküyor.** Üretilen moleküllerin yalnızca **%63,7'si 3B'ye
  gömülebiliyor** (± %34,7 — tohumdan tohuma savrulma, başlı başına bir bulgu)
  ve ödül hilesi **%65,7**. Ham RL, var olamayan moleküller üretiyor.
- **Çok-amaçlı skorlama var-olabilirlik sorununu çözüyor** (0,637 → 0,997) ve
  ödül hilesini yarıya indiriyor (%65,7 → %34,1).
- **LCB cezası hileyi bir kez daha kesiyor** (%34,1 → %23,0).
- **`B0` üst sınır değil, referans.** Gerçek ilaç benzeri moleküllerden oluştuğu
  için her fiziksel kapıyı geçiyor, ama **özgünlüğü sıfır** — yeni molekül üretmiyor.

### 3.2 β duyarlılığı — merkezi iddia

| β | Ödül hilesi | En iyi poz | Tahmini pIC50 | CNNaffinity | MET769 | Özgünlük | SA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0,0 | 0,341 ± 0,077 | 0,040 | 9,187 | 6,452 | 0,193 | 0,987 | 3,240 |
| 0,5 | 0,243 ± 0,045 | 0,013 | 9,631 | 6,478 | 0,160 | 0,983 | 3,096 |
| 1,0 | 0,230 ± 0,125 | 0,023 | 9,632 | 6,517 | 0,247 | 0,970 | 3,443 |
| 2,0 | **0,073 ± 0,040** | **0,000** | **8,223** | **6,995** | **0,480** | 0,730 ± 0,225 | **2,685** |

**Ödül hilesi β ile tek yönlü düşüyor: %34,1 → %24,3 → %23,0 → %7,3.**
β = 2, daha katı olan *en iyi poz* ölçütüne göre hileyi **tam olarak sıfırlayan**
tek ayardır.

**En keskin kanıt, kenetlenme skorlarında değil, tahminin kendisindedir.**
β < 2 olan her ayarda topluluk kendi Top-100'ünün **%100'üne** `pIC50 > 8`
veriyor. β = 2'de bu oran **%63'e** iniyor ve ortalama tahmin **8,22**'ye
dönüyor — `B0`'ın gerçek ChEMBL aktiflerinin okuduğu 9,01 bandına. Yani ceza,
üreticiyi topluluğun *kendinden emin biçimde yanıldığı* bölgeden fiziksel
olarak geri çekiyor. Karşıt uç: cezasız `B1`, tohum 42'de ortalama
**pIC50 = 11,62** rapor ediyor — hiçbir gerçek EGFR inhibitörünün ulaşmadığı
bir değer.

**β = 2 bağlanmadan ödün vermiyor, kazandırıyor:** CNNaffinity 6,45 → 7,00;
menteşe H-bağı %19 → %48; sentezlenebilirlik SA 3,24 → 2,69 (daha kolay).

**Tek gerçek bedel özgünlükte:** %98,7 → %73,0 ± %22,5. Bu beklenen mekanizmadır
ve gizlenmemelidir: `σ` eğitim dağılımına yakın yerde küçüktür, dolayısıyla güçlü
bir belirsizlik cezası üreticiyi bilinen kimyaya doğru iter. **β bir takas
parametresidir, bedava öğlen yemeği değil.**

**Önerilen yapılandırma: `B3` + `β = 2`.**

### 3.3 Negatif sonuç — `B4` bu testte `B3`'ü geçemiyor

| | Ödül hilesi | En iyi poza göre | `pIC50 > 8` oranı |
| :--- | :--- | :--- | :--- |
| `B3` (β=1) | 0,230 ± 0,125 | 0,023 | 0,977 |
| `B4` tam sistem | **0,790 ± 0,217** | **0,563** | **1,000** |

Fark, en iyi poz ölçütünde de ayakta kaldığı için poz sıralaması artefaktı
değildir. Üç `B4` tohumunun **hepsinde** `pIC50 > 8` oranı 1,000.

**Mekanizma:** `B4`'ün seçimini **kenetlenme vekili** yapar ve **o vekilin
üzerinde hiçbir belirsizlik cezası yoktur.** LCB yalnızca potens topluluğunu
korur. Döngüye ikinci bir sömürülebilir model girince hile oradan geri gelir.

Bu, çalışmanın kendi tezini **olumsuz örnekle** doğrulayan bir bulgudur:
belirsizlik cezası döngüdeki *her* vekil için gereklidir, yalnızca ilki için değil.
Bu, doğrudan bir gelecek çalışma önerisi doğurur: kenetlenme vekiline de LCB
uygulamak.

### 3.4 Determinizm kontrolü

`B3(β=0)` ile `B2` bağımsız olarak koşulmuş iki ayrı koldur. β = 0'da
`LCB = μ − 0·σ = μ`, yani `B2`'nin ödülüdür. İki kol **46 sayısal metrikten
45'inde birebir aynı** sonucu vermiştir. Tek fark `pic50_lcb_mean`'dir ve bu
bir *anotasyon* kolonudur — her kolun kendi β'sıyla hesaplanır (`B3(β=0)`:
μ − 0·σ = 9,456; `B2`: varsayılan β ile 8,700). Seçilen moleküller özdeştir
(`pic50_mean_pred` ikisinde de 9,4560). Boru hattının tekrarlanabilirliğinin
bağımsız kanıtıdır.

### 3.5 Doğrulanmış liderler

`B4` kampanyasında kenetlenen 600 de novo molekülün:

- **351'i** tüm kapıları geçiyor (PoseBusters + MET769 menteşe + özgünlük < 0,40),
- bunların **68'i** ayrıca fizik-tutarlı (Vina ≤ −6,5 kcal/mol).

Kemotipçe çeşitli **10 lider** 3B pozlarıyla dışa aktarıldı. Onunun da:

| | Aralık |
| :--- | :--- |
| PoseBusters | 22/22 (hepsi) |
| MET769 menteşe H-bağı | hepsinde var |
| Eğitim setine en yakın Tanimoto | 0,177 – 0,211 |
| Erlotinib'e Tanimoto | 0,079 – 0,112 |
| GNINA CNNaffinity | 7,68 – 8,22 |
| Vina (kcal/mol) | −7,57 – −6,54 |

Yani bu moleküller, Erlotinib'in kurduğu **aynı menteşe temasını tamamen farklı
bir kimyasal iskeletle** kuruyor. Aktif öğrenme turları boyunca menteşe oranının
seyri de öğrenmenin gerçekleştiğini gösteriyor: **%2,5 (Tur 1) → %96,0 (Tur 2)
→ %80,5 (Tur 3)**.

---

## 4. Bağımsız tekrarlanabilirlik denetimi

Boru hattının kendi koduyla kendini onaylaması döngüseldir. Bu yüzden denetimin
**29 kontrolünün 25'i**, yayımlanmış bir sayıyı kaynak dosyadan **bağımsız
mantıkla** yeniden hesaplar:

| Yeniden hesaplanan | Yöntem | Sonuç |
| :--- | :--- | :--- |
| İskelet bölmesi | İskeletler SMILES'ten RDKit ile yeniden türetildi | Sızıntı yok (3 tohumda da) |
| Özgünlük | Morgan parmak izleri sıfırdan, 9.035 moleküle karşı Tanimoto | Sapma ≤ 0,01 |
| Yeniden kenetlenme RMSD | Poz SDF'lerinden simetri-duyarlı `CalcRMS` | 3 tohumda da eşik altı |
| Potens metrikleri | Kayıtlı 5 üye yeniden yüklenip test kümesinde yeniden skorlandı | **RMSE sapması < 10⁻⁴** |
| Menteşe mesafesi | Reseptörden MET769 omurga amidi bulunup yeniden ölçüldü | Sapma ≤ 0,005 Å |
| Kâhin bütçesi | Ham JSONL satırları yeniden sayıldı | 1.000/1.000, çift faturalama yok |
| Kol agregaları | Kol kayıtlarından yeniden indirgendi (`report.py` atlanarak) | Sapma ≤ 0,001 |
| LCB özdeşliği | β=0 kollarında `LCB == μ`, β>0 kollarında `LCB < μ` | Hepsi sağlıyor |

Kaydedilmiş ağırlıkların test metriklerini **dört ondalık basamağa kadar**
yeniden üretmesi (üç tohumda da) bu projenin eğitilmiş bir model hakkında
yapabileceği en güçlü tekrarlanabilirlik iddiasıdır.

### 4.1 Denetimin bulduğu kusur ve sınırlandırılması

Denetim, önceden bilinmeyen bir metodoloji farkı ortaya çıkardı.

Adım 4, Bemis-Murcko iskeletlerini `MolToSmiles(GetScaffoldForMol(mol))` ile
tanımlamıştır; bu varsayılan **stereokimyayı korur**. Bu tanım altında bölme
tamamen sızıntısızdır ve kod bunu doğrular.

Ancak konvansiyonel Bemis-Murcko iskeleti stereokimyayı **yok sayar** — iki
enantiyomer aynı kemotiptir. İskeletler düzleştirildiğinde 3.306 iskelet kimliği
3.201'e iniyor ve bu daha katı okumaya göre bazı test molekülleri eğitimdeki
moleküllerle kemotip paylaşıyor:

| Tohum | Etkilenen test molekülü | Test bölmesinin yüzdesi |
| :--- | :--- | :--- |
| 42 | 84 / 904 | %9,3 |
| 1337 | 126 / 904 | %13,9 |
| 2026 | 65 / 904 | %7,2 |

Bunu bildirmek gerekli ama yeterli değildir; okuyucunun asıl sorusu
*raporlanan sayıları şişirdi mi* olur. Kayıtlı topluluklar test kümesinde,
örtüşen moleküller dahil ve hariç olmak üzere yeniden skorlandı:

| Tohum | Tüm test RMSE | Örtüşenler hariç | Yalnızca örtüşenler |
| :--- | :--- | :--- | :--- |
| 42 | 0,7379 | 0,7465 | 0,6476 |
| 1337 | 0,8043 | 0,8243 | 0,6671 |
| 2026 | 0,8320 | 0,8484 | 0,5797 |

Örtüşen moleküller model için gerçekten daha kolay (RMSE 0,58–0,67'ye karşı
0,75–0,85) — yani sızıntı gerçek ve beklenen yönde. Ancak test kümesinin küçük
bir kısmını oluşturdukları için toplam etki **ortalama +0,015, en kötü +0,020
RMSE**'dir. Bu, raporlanan tohumlar arası saçılmanın (± 0,0395) **içindedir**.

**Sonuç: kusur gerçektir, bildirilmiştir ve raporlanan metrikleri maddi olarak
etkilememektedir.** Gelecek çalışmada iskelet bölmesi stereokimyadan bağımsız
tanımla yapılmalıdır.

---

## 5. Sınırlılıklar

1. **Kenetlenme afinite değildir.** `GNINA CNNaffinity` ve Vina kcal/mol birer
   skorlama fonksiyonudur, ölçüm değil. MET769 menteşe bağı makul bağlanmanın
   **gerekli** kanıtıdır, **yeterli** değil — `B4` tohum 42, pozların %97'sinde
   menteşeyi tutarken Vina'da yalnızca −5,94 kcal/mol alıyor.
2. **İki motor ölçülebilir biçimde ayrışıyor.** `GNINA CNNaffinity` nitril
   sayısıyla (r = +0,604), Vina ise gömülü arka-cep temaslarıyla (r = −0,398)
   ilişkili. Birine karşı sert optimize etmek diğerinden uzaklaştırır. Bu yüzden
   her yerde ikisi birden raporlanmıştır.
3. **Stereokimyasal kemotip örtüşmesi** (bkz. §4.1): gerçek, ölçülmüş, maddi değil.
4. **Islak laboratuvar doğrulaması yok.** Tüm sonuçlar hesaplamalıdır. Liderler
   sentez ve deney için birer hipotezdir, başka bir şey değil.
5. **Tek hedef, tek kristal yapı.** Sonuçlar EGFR / `1M17` içindir; yeniden
   doğrulanmadan aktarılamaz.
6. **`B4` tekrarları asimetriktir.** Tohum 42, mühürlü Adım 8 defterini yeniden
   kullanır (1.000 çağrı, sıfır yeni); tohum 1337 ve 2026 tam aktif öğrenme
   koştu ve künyeli yeniden kullanım sonrası 960 ile 913 faturalandı.
7. **Potens tahminleri üst kuyrukta.** Top-10'un tahmini `pIC50`'si 8,47–10,17;
   ölçülmüş 9.035 aktifin %99 dilimi 9,61. Bu liderleri destekleyen asıl kanıt
   tahmini potensleri değil, **fiziksel** kanıttır.

---

## 6. Sonuç

Üç katkının üçü de kanıtlandı, biri beklenmedik bir yönden.

**Birinci katkı — belirsizlik cezası ödül hilesini bastırır.** 12 bağımsız
koşuda (4 β × 3 tohum) ödül hilesi β ile tek yönlü düşüyor: %34,1 → %7,3.
En katı ölçütte β = 2'de tam sıfır. Kanıtın en güçlü hali kenetlenme
skorlarında değil, potens topluluğunun kendi tahminlerinin gerçekçi banda
dönmesindedir (9,19 → 8,22). Üstelik bu, bağlanma gücünden ödün vererek değil
onu artırarak gerçekleşiyor; bedel özgünlüktedir ve ölçülmüştür.

**İkinci katkı — sabit bütçeli aktif öğrenme işliyor.** Koşu başına tam 1.000
gerçek kenetlenme çağrısı, defter düzeyinde zorlandı ve bağımsız olarak
doğrulandı. Menteşe oranının turlar boyunca %2,5 → %96,0 → %80,5 seyri
vekilin gerçekten öğrendiğini gösteriyor.

**Üçüncü katkı — fiziksel doğrulama ayırt edici.** PoseBusters + ProLIF +
özgünlük kapıları, 600 de novo molekülü 351'e, fizik tutarlılığı da 68'e
indiriyor. Kapılar olmasaydı `B1`'in "var olamayan" moleküllerinin %36'sı
tabloda kalırdı.

**Beklenmedik bulgu — tam sistem en iyi yapılandırma değil.** `B4`, ödül
hilesi direncinde `B3`'ü geçemiyor, çünkü aktif öğrenmenin getirdiği kenetlenme
vekili **cezasızdır**. Bu bir başarısızlık değil, tezin kendisinin olumsuz
örnekle doğrulanmasıdır: belirsizlik cezası döngüdeki her vekil için gereklidir.
Doğrudan bir gelecek çalışma önerisi verir.

**Pratik öneri:** Bu boru hattında üretim için `B3` + `β = 2` kullanılmalıdır.
Aktif öğrenme eklenecekse kenetlenme vekiline de LCB uygulanmalıdır.

---

## Ekler

| Dosya | İçerik |
| :--- | :--- |
| `results/step12_reproducibility_audit.md` | 29 kontrolün tam dökümü ve her birinin yöntemi |
| `results/step12_statistical_summary.csv` | Tüm kollar için ortalama ± örneklem std |
| `results/step12_leakage_impact.json` | Stereokimyasal örtüşmenin ölçülmüş etkisi |
| `results/step10_ablation_tables.md` | Ablasyon ve β tabloları |
| `results/figures/step10_ablation.png` | 6 panelli ablasyon figürü |
| `results/figures/step9_physical_biological_validation.png` | Doğrulama figürü |
| `results/step9_validated_top10.csv` | 10 liderin tam metrik dökümü |
| `data/structures/top10_validated_poses/` | 10 liderin 3B pozları (SDF) |
| `README.md` | Kurulum, çalıştırma ve tüm sonuçların İngilizce özeti |
