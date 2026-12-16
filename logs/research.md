# S6E12 açık kaynak araştırması

## 10 Aralık 2026

- **Özgün İK verisi.** Kaggle v3, CC0, 5.000 satır, 895 `Yes` ve 4.105 `No`. Kaynağa özgü `employee_id` çıkarıldığında 27 model girdisi eşleşiyor. Kaynakta eksik değer veya tekrarlanan özellik satırı bulunmadı. 27 girdide yarışma train ile 0, test ile 0 birebir eşleşme bulundu. Yarışma veri açıklaması, kaynak ile yarışma dağılımlarının farklı olduğunu belirtiyor. Örneğin burnout tek değişken AUC'si kaynakta yaklaşık 0,725, yarışma train'de 0,778. İlk deneyde yumuşatılmış kaynak oranlarını ayrı bir özellik paketi olarak ölç. [Kaynak veri](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) · [Yarışma verisi](https://www.kaggle.com/competitions/playground-series-s6e12/data) · [Dış veri kuralları](https://www.kaggle.com/competitions/playground-series-s6e12/rules)
- **Arşivdeki en yakın örnek S3E03.** Aynı hedef ve metrik için sabit beş kat ve karşılaştırılabilir OOF skorlarını temel al. S6E12'de sekiz alan özelliğini bir arada eklemek zaten denendi ve OOF'u düşürdü. Yeni etkileşimleri küçük ve ayrı deneylerde ölç. [Arşiv algoritma özeti](../../playground_research/seasons/season_03/competitions/playground-series-s3e3/code_analysis.md) · [Yerel ilk deneyler](initial_review.md)
- **LightGBM ve XGBoost adayları.** Bir dış çalışma, ham LightGBM için 15 yaprak, 0,02 öğrenme oranı ve 300 asgari yaprak örneği, XGBoost için `hist`, doğal kategoriler, derinlik 4, 0,03 öğrenme oranı ve 50 `min_child_weight` bildirdi. Yazar tur sayısını skorlanan katlarda seçmiş. Ayarları yerelde aynı kayıtlı katlarda, önceden belirlenmiş turlarla sınamak gerekir. [Deney yazısı](https://qiita.com/oaoage/items/54b40f1844e8b4b7fb3d)
- **Kaggle adayları.** Lojistik modelin tahminini başlangıç skoru olarak kullanmak ile performans notu × maaş artışı ve performans notu × terfi aralığı hedef kodlamaları incelenebilir. Bunlar forum önerileridir. Çift özellik seçimini iç katlarda yap ve referansa ek katkıyı sabit OOF satırlarında ölç. [GLM başlangıç skoru](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/765919) · [Çift hedef kodlama](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/765496)

Özgün `employee_attrition_hr_2026.csv` dosyasının SHA-256 özeti `46f96a32f09160995ab8e48e990f0d4716b9a00591d8092d1eff42fa2cf7b293`.

Arşiv sorgusu `../playground_research/scripts` dizininden çalıştırılır.

```bash
../.venv/bin/python 27_new_comp.py --task ikili --metric 'roc auc' --rows 699689 --text 'employee attrition'
```

## Arşivde değişken ve veri yapısı benzerliği

Arşivdeki 84 yarışmanın `dataset.md` profili ve API dosya özetleri tarandı. Alan benzerliği için yaş/cinsiyet/eğitim, rol, ücret, kıdem, ulaşım, iş yükü, iş anketi ve iş teknolojisi karşılıkları arandı. S3E03 eşleşmeleri arşivdeki tam eğitim şemasıyla kontrol edildi. Veri biçimi için üç standart CSV ve üç kimlik sütunu bildiren, tek hedefli simetrik şemayla uyumlu 64 özet kullanıldı. Sıralamaya metrik girmedi. S6E12'nin 20 sayısal, 6 metin ve 1 boolean girdisi yerel profilden geliyor. [Arşiv envanteri](../../playground_research/data/competitions.csv) · [Yerel profil](data_profile.json)

| Öncelik | Arşivdeki karşılık | S6E12’ye taşınacak karşılaştırma |
|---|---|---|
| 1 · Aynı İK değişkenleri | **S3E03**. Yaş, cinsiyet, eğitim, medeni durum, departman, rol, seviye, gelir, hisse opsiyonu, maaş artışı, şirket kıdemi, toplam çalışma yılı, son terfi, önceki şirket sayısı, iş-yaşam dengesi ve performans notu olmak üzere **16 doğrudan karşılık**. Ulaşım, mesai, iş seyahati, eğitim ve işe bağlılık için **5 benzer ölçüm** var. S3E03'te de şirket kıdeminin toplam çalışma yılını aştığı satırlar raporlanmış. Train 1.677 satır ve 33 girdi. [Tam kolon çıktısı](../../playground_research/raw/playground-series-s3e3/kernel_log/javohirtoshqorgonov__employee-attrition-prediction-eda-roc-auc-0-88.txt) · [Veri profili](../../playground_research/seasons/season_03/competitions/playground-series-s3e3/dataset.md) | Kıdem ve terfi ilişkilerini önce ayrı ayrı denetle. S3E03'ün eşikleri, kaynak satırı ağırlıkları ve veri boyutu bu deney için yeniden ölçüm gerektiriyor. |
| 2 · Ayrık sayısallar ve küçük NumPy kaynağı | **S6E09**. Yaş 45/44, gelir 13.214/5.446 ve ulaşım 805/72 farklı değer (S6E09/S6E12). Pozitif oran %17,47/%17,79. S6E09 yazılarında gelir gözlemlerinin yaklaşık %97,9'u kaynak değerlerde bulunuyor. S6E12'de v3 kaynak gelir değerleri yarışma train satırlarının **%98,183**'ünü ve yaş/ulaşım değerlerinin tamamını kapsıyor. [S6E09 profili ve kaynakları](../../playground_research/seasons/season_06/competitions/playground-series-s6e9/dataset.md) | İlk dış veri deneyinde yumuşatılmış kaynak oranlarını ölç. Geliri ayrıca incele. Yerel basamak paketi zaten **−0,000008** ve 1/5 pozitif kat verdi. |
| 3 · İş yükü ve memnuniyet yapısı | **S4E11**. `Work Pressure`, `Job Satisfaction`, `Work/Study Hours`, `Profession`, `Degree`, yaş ve cinsiyet iş yükü ve memnuniyet değişkenlerine karşılık geliyor. Pozitif oran %18,17. Yumuşatılmış tek değişken AUC'si iş baskısında 0,840, iş memnuniyetinde 0,825. Öğrenci/çalışan blokları yapısal eksik, yarışma metriği accuracy. [S4E11 veri profili](../../playground_research/seasons/season_04/competitions/playground-series-s4e11/dataset.md) | `work_mode` dilimlerinde referansın OOF sıralamasını incele. Destek varsa `work_mode × commute_minutes` veya `work_mode × overtime_hours_per_week` çiftlerini ayrı dene. |
| 4 · Ölçüm ve ordinal puan biçimi | **S6E10**. 699.635 eğitim satırında 13 hizmet puanı, çoğu 6 seviyeli, ve 3.474 değerli mesafe. S6E12'de performans 4, iş seviyesi 5, iş anketi puanları 65–91 seviyeli, gelir 5.446 değerli. [S6E10 veri profili](../../playground_research/seasons/season_06/competitions/playground-series-s6e10/dataset.md) | CatBoost deneyinde ham model bittikten sonra düşük kardinaliteli iki puanı sıralı sayısala ek olarak kategorik kopyayla dene. Gelir ve ulaşım için önce referansın yakalayamadığı sinyali ölç. |
| 5 · Ölçek ve tür bileşimi | **S5E12**. 700.000/300.000 satır, 19 sayısal ve 5 kategorik, eksik ve tam tekrar yok. Şema mesafesi 3 ile taramada en yakın. İkinci TPS2208'in mesafesi 5 fakat train A–E, test F–I ayrık ürün grupları. S5E12'de ayrıca satır sırası kayması raporlanmış. [S5E12 profili](../../playground_research/seasons/season_05/competitions/playground-series-s5e12/dataset.md) · [TPS2208 profili](../../playground_research/legacy_tabular_playground/2022/competitions/tabular-playground-series-aug-2022/dataset.md) | Karşılaştırılabilir olan model girdi biçimi ve çalışma boyutu. Mevcut S6E12 train–test adversarial AUC'si 0,50034 ve pozitif oran `id` dilimlerinde dengeli. [Yerel profil](data_profile.json) |

**Yerel kontrol.** S3E03'teki `years_at_company > total_working_years` örüntüsü S6E12 kaynakta 59, train'de 2.065, testte 878 satırda var. `years_since_promotion > years_at_company` kaynakta 0, train'de 876, testte 366 kez görülüyor. Bu 876 eğitim satırında pozitif oran %26,60 ve referansın ortalama OOF tahmini %27,19. Kıdem bayraklarını tekrar toplu paket olarak çalıştırmayı bu ölçümler desteklemiyor. [İlk deney ve OOF](initial_review.md)

**Tam değer sinyali kontrolü.** Kat 0–1 ve 2–4'te ayrı ayrı her sayısal değerin hedef ortalamasından, sıralı destekteki iki önceki ve iki sonraki değerin gözlem ağırlıklı ortalaması çıkarıldı. İki yarıda da en az 100 gözlemi bulunan değerlere bakıldı. Pearson korelasyonu yaşta 0,713, ulaşım dakikasında 0,702, burnout'ta 0,624, iş-yaşam dengesinde 0,589 ve gelirde 0,102. Aynı hesap `y − referans OOF` ile sırasıyla 0,067, 0,269, 0,150, 0,202 ve −0,213 verdi. Bu keşif, ortak eğitim kümeleri olan OOF katlarında yeni bir skor kanıtı sağlamıyor. Yeni tek değişken kodlaması denenirse ilk aday ulaşım dakikası, ilk koşullu aday `work_mode × commute_minutes`. Sabit kat A/B farkı seçim ölçütü. Sabit katlar (`artifacts/folds/stratified5_seed42.csv`) · Referans OOF (`artifacts/oof/initial_comparison.npz`)

Tür taramasını tekrarlamak için `raw/<slug>/files.json` içinden `columnSummaryInfo` okunur. Üç standart dosya, üç `Id`, bilinen kolon türleri ve çift `totalColumnCount − 5` olan özetler alınır. Girdi sayısı `F = (totalColumnCount − 5) / 2`. `NumericTotal = Integer + Decimal`. Train ve örnek gönderim hedefleri için 0–2 olası sayısal kolon çıkarılır. Çift kalanlardan `N` sayısal özellik sayısı bulunur. Mesafe en küçük `abs(N − 20) + abs(F − N − 7)` değeridir. API dosyaları topluca saydığı için tabloya alınan adayların tipleri veri profili veya tam şemayla kontrol edilir. Eksik profil ayrıntıları ya da farklı kolon adları, anlamsal taramanın kapsamını sınırlar. [API özetlerine örnek](../../playground_research/raw/playground-series-s5e12/files.json)

## Yüksek skorlu Kaggle Code notebook’ları

10 Aralık 2026'da Code bölümü skor sırasıyla tarandı, ilk 40 başlık listelendi ve önde gelen zincirler ile özgün model deneylerinden 18 notebook'un kaynak hücreleri incelendi. **0,83898** puanlı Kaliden V27, Nina V2 ile birebir aynı tahminleri üretiyor ve ağırlığının %70'i GoodPJW Part 4 V11'den geliyor. Jinusun V12 de son dosya için GoodPJW'nun 0,83898 sıralamasına %2 sınırlanmış düzeltme ekliyor. Bu skorlar birbiriyle örtüşen tahminlerin public sonuçları. Model karşılaştırmasında kendi katlarımızdaki eşli AUC farkını kullan. [Kaggle Code](https://www.kaggle.com/competitions/playground-series-s6e12/code) · [Kaliden V27](https://www.kaggle.com/code/kalidenaiarys/s6e12-two-stack-rank-contrast-0-83898?scriptVersionId=380017937) · [GoodPJW Part 4](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83898) · [Jinusun V12](https://www.kaggle.com/code/jinusun/s6e12-generative-tf-265-bank-lb-0-83898)

| Öncelik | Taşınacak fikir | Bizde yapılacak karşılaştırma |
|---|---|---|
| 1 | **Hiyerarşik hedef kodlama.** Sayısal değer tahminini önce kaba gruba, sonra ara gruba doğru yumuşat. Gelir için binlik dilim → ilk üç rakam → tam değer, ondalıklar için tam sayı → yarım adım → tam değer. Alt grup kimliğini üst grubuyla birlikte tut. [Hiyerarşik PVTE ve canlı kod](https://www.kaggle.com/code/shahriarahmedseam/s6e12-genar-hier-pvte-242-stack-0-83887) | Önce gelir ve haftalık mesai kodlarını mevcut dört yapraklı, 3.600 turluk spline + LightGBM'deki düz hedef kodlarıyla değiştir. Diğer özellikleri, CatBoost üyesini ve %75/%25 karışımı sabit tut. Kazancı seed 42 ve 7'de ölç. |
| 2 | **İşe bağlılık × performans notu.** Areeb kendi sığ LightGBM'inde bu tek çift için iki bölünmede **+0,00010 ve +0,00013** bildirdi. Megayak aynı çifti 27 değişkenli toplamsal modele karşı ölçüp **+0,00017** bildirdi. [Areeb'in bağımsız bölünmesi](https://www.kaggle.com/code/areebbb/s6e12-fixed-order-better-ranks-lb-0-83897) · [Megayak'ın çift denetimi](https://www.kaggle.com/code/megayak/s6e12-per-value-te-glm-boosted-shallow-trees) | Çifti önce tek başına dene. İşe bağlılığın tam sayı dilimi ve performans notu üzerinden kat içi hedef kodu üret. Sonucu aynı LightGBM üyesine ve ana karışıma karşı ölç. Önceki maaş artışı ve terfi çifti deneyi farklı girdiler kullandı. |
| 3 | **Sabit alan sıralı, hedefi başa alan GenTF.** Qiu dört sabit sıralı üye ekleyince kendi meta değerlendirmesinde **+0,000104** ve 5/5 kat bildirdi. GoodPJW, üç sabit sıralı üyenin kendi bankasına **+0,000062** kattığını bildirdi. GenTF kaynak kodu ondalıkları ve geliri alan bazlı parçalara ayırıyor. [Sabit sıra ablasyonu](https://www.kaggle.com/code/qiuqiuh/s6e12-what-fixed-order-gentf-adds) · [GenTF eğitim kaynağı](https://www.kaggle.com/datasets/jinusun/s6e12-generative-field-token-oof) | Hazır alan-token pilotunda aynı 80.000 eğitim ve 16.000 doğrulama satırında rastgele sıralı eğitimle sabit sıra eğitimini karşılaştır. Örneğin işe bağlılık, burnout ve yönetici desteği önde gelsin. Epoch sayısını önceden sabitle. Pilot katkı verirse aynı kayıtlı beş katta OOF üret. [Yerel pilot](../notebooks/field_token_pilot.ipynb) |
| Sonraki aday | **Tam-değer one-hot lojistik başlangıç skoru** ve **RealMLP**. Megayak tam değer, tam sayı kısmı ve gelir parçalarını L2 lojistikte birleştiriyor ve kendi modelinde `C=0.003` seçiyor. Ayrı bir çalışma, hiyerarşik özelliklerle kısa RealMLP eğitimi için **0,836676** on katlı ölçüm bildirdi. [Basamak lojistiği](https://www.kaggle.com/code/megayak/s6e12-per-value-te-glm-boosted-shallow-trees) · [RealMLP karşılaştırması](https://www.kaggle.com/code/shahriarahmedseam/s6e12-genar-hier-pvte-242-stack-0-83887) | Spline yerine tam-değer lojistik skorlu bir üye veya farklı hata profili için RealMLP dene. Yeni üyeyi ana karışıma sabit küçük ağırlıkla ekleyip kat farklarını karşılaştır. |

**Yerel ön kontrol.** Her dış katta oranlar yalnız eğitim bölümünün etiketleriyle öğrenildi. Mevcut küresel öncüllü düz kodlama `m=30` ile karşılaştırıldı. Hiyerarşide gelir için 50/25/12, ondalıklar için 45/25/16 yumuşatma kullanıldı. Aşağıdaki farklar ilgili kodun tek başına eşli OOF ROC AUC farkı. Kalan altı değişkende iki bölünmede de birleşik fark pozitif, büyüklüğü +0,000026 ile +0,000104 arasında. Bu ön kontrolün ardından ölçülecek metrik, kod değişince LightGBM ve karışım AUC'sindeki fark.

| Tek değişken | Seed 42 farkı | Seed 7 farkı | Pozitif katlar |
|---|---:|---:|---:|
| `monthly_income` | +0,00093939 | +0,00081460 | 5/5 ve 5/5 |
| `overtime_hours_per_week` | +0,00032129 | +0,00033075 | 5/5 ve 5/5 |

**Karışım kontrolü.** Mevcut iki modelin aynı OOF satırlarında %75/%25 olasılık, ham logit, sıra, normal-sıra ve sıra-logit ortalamaları ile 90. yüzdelikte sınırlanmış sıra düzeltmesi ölçüldü. Olasılık ortalaması seed 42 (0,836351066) ve seed 7'de (0,836371395) en yüksek birleşik AUC'yi verdi. Sınırlanmış sıra düzeltmesi sırasıyla 0,000013803 ve 0,000013494 geride kaldı. Düzenlileştirilmiş lojistik birleştirici daha çok bağımsız model biriktiğinde değerlendirilebilir. Kaynak bankalarının meta değerlendirmesi, her meta katında temel modelleri yeniden eğitmenin etkisini içermez. [Davut'un birleştirici karşılaştırması](https://www.kaggle.com/code/davutkursun/s6e12-ensembling-shoot-out-8-methods-nested-cv) · [Meta kat sınırı](https://www.kaggle.com/code/qiuqiuh/s6e12-what-fixed-order-gentf-adds) · Kendi blend ölçümümüz (`artifacts/runs/lgb_spline4_cat7_blend_seed7/metrics.json`)

### Üç deneyin uygulama planı

1. **Hiyerarşik kodlama.** Gelir ve haftalık mesainin mevcut iki düz hedef kodunu değiştir. Seed 42 ve 7'de dört yaprak, 3.600 tur ve spline başlangıç skoru aynı kalır. Aynı CatBoost olasılıklarıyla %75/%25 karışımı tekrar hesapla.
2. **Etkileşim.** Aynı referansa yalnız `floor(engagement_score) × performance_rating` hedef kodunu ekle. Hiyerarşik kodlama bu deneyde kapalıdır. İki bölünmede model ve karışımın birleşik AUC farkı ile beş kat farkını kaydet.
3. **GenTF sıra deneyi.** Aynı 80.000 eğitim ve 16.000 sabit doğrulama kimliğinde, iki epoch ve aynı mimariyle rastgele ve sabit alan sıralarında ayrı modeller eğit. Öğrenme sırasının etkisini ölçmek için iki modeli de aynı sabit sırada puanla. Rastgele modelin iki sıradaki ortalamasını da kaydet. Her kolu mevcut karışıma sabit %10 rank-logit ağırlığıyla ekleyerek ölç. Sabit sıra hem kendi karşılaştırmasında hem ana karışıma katkıda öne çıkarsa tam kat koşusuna taşı.

### Üç deneyin sonuçları

| CPU deneyi | Seed 42 karışım AUC | Ana adaya fark | Seed 7 karışım AUC | Ana adaya fark |
|---|---:|---:|---:|---:|
| Gelir ve mesai için hiyerarşik hedef kodu | 0,836331543 | −0,000019523 (2/5 kat) | 0,836317364 | −0,000054031 (0/5 kat) |
| Tam sayı işe bağlılık × performans notu | 0,836336971 | −0,000014095 (2/5 kat) | 0,836367402 | −0,000003994 (2/5 kat) |

Dört koşuda da aynı CatBoost üyesi ve sabit %75/%25 ağırlık kullanıldı. 699.689 OOF kimliği, etiket ve kat ile 299.867 test kimliği doğrulandı. Tek LightGBM üyesi de dört karşılaştırmada düz kodlu referansın altında kaldı. Koşu komutunda `--spline-offset --leaves 4 --rounds 3600` ile hiyerarşi için `--hierarchical-te`, etkileşim için `--engagement-performance-te` kullanıldı. [CPU eşli karşılaştırmaları ve kat farkları](../artifacts/runs/kaggle_code_cpu_ablation_comparison.json)

**GenTF.** Özel Kaggle T4 koşusunda, aynı sabit değerlendirme sırasıyla rastgele eğitim **0,825435792**, sabit sıra eğitimi **0,832270687** AUC aldı. Aynı 16.000 kimlikte ana karışım **0,843819348** AUC aldı. Sabit sıra %10 rank-logit ağırlıkla karışıma eklendiğinde fark **−0,000055973** oldu. Rastgele modelin iki sıra ortalamasını aynı ağırlıkla eklemek **−0,000124390** verdi. Sabit sıra pilotu tam kat koşusuna geçiş ölçütünü karşılamadı. [Kaggle notebook](https://www.kaggle.com/code/bulsahkecici/s6e12-field-token-order-ablation) · Eşli ölçümler (`artifacts/runs/gentf_order_pilot_seed42/paired_comparison.json`)

## Aynı katlarda yeni model ailesi katkısı

10 Aralık 2026'da Kaggle public AUC'miz **0,83770**, sıra **602 / 1.317**, 10. sıra **0,83901**. Hedef için fark **0,00131** public AUC. Mevcut iki ağaç üyesindeki son özellik deneyleri iki bölünmede de karışıma katkı vermedi. Yeni model ailelerini seçmek için dört public OOF bankasından alınan üyeleri aynı **699.689** seed 42 satırında yerel ana adayla karşılaştırdım. [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) · [Eşli OOF sonuçları, kaynaklar ve dosya hash'leri](../artifacts/runs/public_oof_diversity_seed42.json)

| Üye veya karışım | Ana adaya AUC farkı | Pozitif kat |
|---|---:|---:|
| %25 tam ölçekli GenTF, iki seed, sabit 20 epoch | +0,000575831 | 5/5 |
| %25 token RealMLP, sabit 4 epoch, beş seed | +0,000376872 | 5/5 |
| %25 XGBoost, derinlik 3, tam-değer TE ve sabit 1.619 tur | +0,000243610 | 5/5 |
| %60 ana aday, %15 XGBoost, %10 RealMLP, %15 tam ölçekli GenTF | +0,000633358 | 5/5 |

Olasılıklar normal sıra skorlarına eşlendi ve tablodaki karışım ağırlıkları sabit tutuldu. Son satır **0,836984424 OOF AUC** aldı. Georgy ve Dimitrios dosyalarında kimlikler ve katlar eşleştirildi. GoodPJW'nun NumPy dosyaları için yayımlanan CSV sırası ve AUC imzaları kontrol edildi. Georgy'nin bazı GenTF üyeleri puanlanan katta epoch seçiyor. Tablodaki GenTF, eğitim takvimindeki son epoch'u kullanan GoodPJW'nun iki büyük modelinin ortalaması. Tablonun kapsamı tek bir OOF bölünmesi. [Georgy'nin bankası](https://www.kaggle.com/datasets/georgymamarin/s6e12-oof-test-predictions-16-models-one-split) · [GoodPJW GenTF eğitimi ve modeli](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83898)

Hesaplama sırası **token RealMLP ve derinlik 3 XGBoost**, ardından tam ölçekli **GenTF**. RealMLP ve XGBoost'u mevcut kat dosyasında kendi OOF üyelerimiz olarak üret. GenTF'yi tam dış eğitim satırlarıyla ve sabit epoch sayısıyla önce bir tam katta karşılaştır. 80.000 satır ve iki epoch'luk pilot, tam eğitim için fazla dar bir eleme ölçütüydü. Pozitif katkıyı ikinci bölünmede kontrol et ve birleştiriciyi az sayıda farklı model ailesinin eşli OOF tahminleriyle seç.

### Kendi modellerimizin doğrulama planı

- **XGBoost.** Derinlik 3, 1.619 sabit tur, 0,05 öğrenme oranı ve 20 yumuşatmalı tam-değer hedef kodu. Kaynak üyenin ayarına uygun beş iç kat kullan. Dış doğrulama etiketleriyle tur seçme.
- **Token RealMLP.** Sabit dört epoch eğit. Aynı kayıtlı katlardaki ayrı tahminleri ve test ortalamasını kaydet.
- **Tam kat GenTF.** Seed 42'nin ilk katındaki yaklaşık 560.000 eğitim satırının tamamıyla, altı katman, 256 boyut ve sabit 20 epoch eğit. Son epoch ile yaklaşık 140.000 dış doğrulama satırını puanla.
- **Seçim.** Her yeni üyenin katkısını %75 ana aday ve %25 yeni üye normal sıra karışımıyla ölç. RealMLP ve XGBoost birlikte geçerse yedek kombinasyon %75 ana aday, %15 XGBoost ve %10 RealMLP. Pozitif seed 42 sonucunu aynı ağırlıklarla seed 7'de doğrula. Her iki bölünmede artış veren tam OOF adayları arasından daha düşük bölünme kazancı en yüksek olanı bir sonraki public gönderime seç.

**XGBoost iki bölünmede doğrulandı.** Sabit %25 ağırlıkla seed 42'de **0,836583254** ve **+0,000232188**, seed 7'de **0,836589196** ve **+0,000217801** OOF ROC AUC elde edildi. İki bölünmede de 5/5 kat kazancı var. Kodlama dış doğrulamadan etiket kullanmıyor. İç kodlamanın genel ortalamasını da ilgili iç eğitim parçasından hesapladığı için kaynak notebook'taki dış eğitim ortalaması tercihinden ayrılıyor. Seed 42 (`artifacts/runs/blend_xgb_value_te_seed42/metrics.json`) · Seed 7 (`artifacts/runs/blend_xgb_value_te_seed7/metrics.json`)

**RealMLP ve yeni gönderim.** İki bölünmede de 5/5 kat iyileşti. RealMLP her bölünmede tek model tohumu ve dört alt modelle, dört sabit epoch eğitildi. Yayımlanan beş tohumlu üyeden daha küçük bir eğitim düzeni. Her iki bölünmedeki en düşük kazanca göre %25 RealMLP seçildi.

| Karışım | Seed 42 OOF AUC ve fark | Seed 7 OOF AUC ve fark |
|---|---:|---:|
| %75 referans, %25 XGBoost | 0,836583254 / +0,000232188 | 0,836589196 / +0,000217801 |
| **%75 referans, %25 RealMLP** | **0,836641662 / +0,000290596** | **0,836647971 / +0,000276575** |
| %75 referans, %15 XGBoost, %10 RealMLP | 0,836634037 / +0,000282971 | 0,836639668 / +0,000268272 |

Seed 42 CSV'si gönderim **59650427** olarak **0,83794** public AUC aldı. İlk gönderime artış **+0,00024**. 14.25 İstanbul saati kontrolünde **560 / 1.338** sıradaydı. Yeni CSV (`submissions/incumbent_75_realmlp_25_rank_seed42.csv`) · Seed 42 RealMLP karışımı (`artifacts/runs/blend_realmlp_token_seed42/metrics.json`) · Seed 7 RealMLP karışımı (`artifacts/runs/blend_realmlp_token_seed7/metrics.json`) · [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

**Tam kat GenTF.** 559.751 eğitim satırı, 256 boyut, altı katman, sabit 20 epoch ve 32 değerlendirme sırası ile seed 42'nin ilk katında **0,836928190** AUC aldı. Önceden seçilen %25 normal sıra ağırlığında eski LightGBM/CatBoost karışımına **+0,000539102**, yeni RealMLP karışımına **+0,000425290** ekledi. Yeni karışım aynı 139.938 satırda **0,837162991** AUC'ye çıktı. Seed 7'nin ilk tam katında aynı eğitim ve değerlendirme ayarlarıyla doğrulama başlatıldı. Bu geçişte test puanlama kapalı. [Seed 42 notebook'u](https://www.kaggle.com/code/bulsahkecici/s6e12-gentf-full-fold0) · Eşli farklar (`artifacts/runs/gentf_full_fold0_seed42/marginal_comparison.json`) · [Seed 7 notebook'u](https://www.kaggle.com/code/bulsahkecici/s6e12-gentf-seed-7-fold-0)

**Seed 7 tam kat doğrulaması.** Yerel Apple MPS koşusu 10 Aralık 16.42'de tamamlandı. Kaggle kuyruğu sırasında başlatılan yerel süreç 18. epoch'ta pil için duraklatıldı ve şarjda aynı süreç kaldığı yerden devam etti. Model tohumu, mimari, 20 epoch, 32 değerlendirme sırası ve katlar sabit. MPS ile T4'ün rastgele sayı üretimi ve kayan nokta işlemleri aygıta göre değişebilir. 139.938 doğrulama kimliği, etiketler ve giriş hash'leri eşleşti. Seed 7 eğitim ölçümleri (`artifacts/runs/gentf_full_fold0_seed7_mps/gentf_full_metrics.json`)

| Bölünme ve kat | Mevcut AUC | %25 GenTF ile AUC | AUC farkı |
|---|---:|---:|---:|
| Seed 42, ilk kat, Kaggle T4 | 0,836737701 | 0,837162991 | +0,000425290 |
| Seed 7, ilk kat, Apple MPS | 0,836993381 | 0,837502926 | +0,000509546 |
| Seed 7, ilk kat, Kaggle T4 | 0,836993381 | 0,837491087 | +0,000497706 |

Sabit %25 normal sıra ağırlığı iki bölünmenin ilk katında da iyileşti. Seed 7 T4 çıktısı 10 Aralık 18.08'de arşivlendi. 20 epoch, 32 değerlendirme sırası, 139.938 doğrulama kimliği ve etiketler eşleşti. Tek model AUC'si Apple MPS'te **0,837543935**, T4'te **0,837483722**. Bir sonraki ölçüm seed 42'nin kalan dört katıyla tam OOF ve eşleşen test tahminleri. Seed 42 T4 (`artifacts/runs/gentf_full_fold0_seed42/marginal_comparison.json`) · Seed 7 Apple MPS (`artifacts/runs/gentf_full_fold0_seed7_mps/marginal_comparison.json`) · Seed 7 T4 (`artifacts/runs/gentf_full_fold0_seed7/marginal_comparison.json`)

### Seed 42 tam OOF doğrulaması

10 Aralık akşamı dört kalan kat iki Kaggle T4 yuvasında tamamlandı. Beş katın **699.689** doğrulama kimliği ve etiketleri kayıtlarla eşleşti. **299.867** test kimliği için beş modelin log-olasılık oranlarının ortalaması alındı. Tam OOF ve test tahminleri ayrı ayrı normal sıraya dönüştürüldü. Ağırlıklar önceden belirlenen %75 RealMLP karışımı ve %25 GenTF. [Kat birleştiricisi](../src/assemble_gentf.py) · [Koşu ve gönderim takibi](../src/run_gentf_kaggle.py)

| Ölçüm | Önceki karışım | %25 GenTF ile | AUC farkı |
|---|---:|---:|---:|
| Tam OOF | 0,836641662 | **0,837091985** | **+0,000450323** |
| Kat 0 | 0,836737701 | 0,837160149 | +0,000422448 |
| Kat 1 | 0,837127806 | 0,837563329 | +0,000435523 |
| Kat 2 | 0,835726193 | 0,836132025 | +0,000405832 |
| Kat 3 | 0,837198459 | 0,837719907 | +0,000521447 |
| Kat 4 | 0,836451268 | 0,836915516 | +0,000464248 |

Tek GenTF üyesi **0,836978259** tam OOF AUC aldı. Tablodaki kat değerleri, tam OOF normal sıra karışımının ilgili katında ölçüldü. Önceki tek kat tablolarında normal sıralar yalnız ilgili kat içinde hesaplanmıştı. OOF ölçümleri ve dosya hash’leri (`artifacts/runs/gentf_seed42/metrics.json`) · Tek GenTF üyesi (`artifacts/runs/gentf_seed42/gentf/metrics.json`)

Gönderim **59670834**, **0,83830 public ROC AUC** aldı. RealMLP adayına göre kazanç **+0,00036**. 10 Aralık 2026, 23.48 İstanbul saati kontrolünde **471 / 1.386** sırada. İlk 10 eşiği **0,83901**, fark **0,00071**. Gönderim CSV'si (`submissions/incumbent_75_gentf_25_rank_seed42.csv`) · [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

### Private leaderboard için GenTF ve lojistik başlangıç skoru

13 Aralık'ta GenTF model tohumu 22 ile seed 42'nin beş katı kuyruğa alındı. Mevcut model tohumu 21 ile her `id` için log-olasılık oranı ortalanacak. Seed 7'nin beş katı iki model tohumu ile doğrulama için kullanılacak. Seed 7 model 21'in önceden tamamlanmış ilk katı yeniden kullanılacak. Gönderim adayı için test tahminleri seed 42'de üretilecek. Önceden belirlenen iki ağırlık **%25 ve %60 GenTF**. İkinci tohumun katkısı ayrıca %25 tek tohumlu kontrolle aynı satırlarda ölçülecek. [GPU koşu takibi](../src/run_gentf_validation.py) · [Birleştirici](../src/assemble_gentf.py)

**Lojistik başlangıç skorlu XGBoost.** Model ailesi, 1.619 sabit tur ve derinlik 3 aynı kaldı. Ham sayısal girdiler ve tek-sıcak kategorilerle kurulan lojistik model, eğitim başlangıç skorlarını dört iç katta üretti. Dış doğrulama ve test skorları yalnız dış eğitim verilerinden öğrenildi. XGBoost, mevcut çapraz hedef kodunu da kullandı.

| Bölünme ve karışım referansı | Lojistik XGB tek model AUC | Düz XGB'ye tek model farkı | %15 karışımda düz XGB yerine geçiş farkı |
|---|---:|---:|---:|
| Seed 42, GenTF adayı | 0,836497299 | +0,000058196 | −0,000021907 |
| Seed 7, RealMLP adayı | 0,836491922 | +0,000081776 | −0,000021719 |

Seed 42'de GenTF adayına %15 lojistik XGBoost eklemek **−0,000005756**, düz XGBoost eklemek **+0,000016151** verdi. İki bölünmede de düz sürümün yerini almak karışımı zayıflattı. Lojistik başlangıç skorlu XGBoost finalistlere alınmadı. Seed 42 eşli ölçümler (`artifacts/runs/xgb_value_te_lr_seed42/paired_comparison_gentf_seed42.json`) · Seed 7 eşli ölçümler (`artifacts/runs/xgb_value_te_lr_seed7/paired_comparison_blend_realmlp_token_seed7.json`)

**Yayımlanmış tahminle ön ölçüm.** GoodPJW'nun CC0 model 22 OOF dosyasının daha önce kaydedilen hash'i eşleşti. Kendi model 21 tahminlerimizle ortalanınca seed 42'de %25 ağırlık **0,837094732**, %60 ağırlık **0,837346848** verdi. Aynı %60 ağırlık kendi model 21 ile **0,837312208**. Bu ön ölçüm ağırlık değişiminin ve ikinci modelin etkisini ayrı görmeye yarıyor. Katlarımızda yeniden eğitilen model 22 ile seed 7 sonucu bekleniyor. [Kaynak tahmin arşivi](https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts)

**Çalıştırma.** İlk iki özel T4 koşusu 13.33 İstanbul saatinde gönderildi. Yerel takip süreci hazır katları indirip doğruluyor ve boşalan Kaggle ortamlarında iki katı ayrı GPU'larda çalıştırabiliyor. Kaggle ekibi uzayan kuyruğu kapasiteyle ilişkilendirdi. Mac şebeke elektriğine geçtiğinde sıradaki boş kat yerelde Apple MPS ile çalışabilir. Her tamamlanan epoch diske yazılıyor. Güç kesintisi ve devam etme, küçük MPS denemesinde kesintisiz sonuçla birebir karşılaştırıldı. [Kaggle kapasite duyurusu](https://www.kaggle.com/discussions/product-feedback/766456) · [Yerel çalıştırıcı](../src/run_gentf_mps.py) · Koşu durumu (`artifacts/runs/.gentf_validation/runner.log`)

**Colab Pro+.** 13 Aralık 19.33'te seed 42, model 22, kat 4 Tesla T4'te başladı. Colab çalışma zamanına yalnız proje ZIP'i yüklendi ve 18 giriş/kod hash'i doğrulandı. 559.752 eğitim ve 139.937 doğrulama satırı kayıtlı katla eşleşti. Her epoch'un ara kaydı çalışma zamanı diskine, biten tahminlerin hash'leri doğrulanmış ZIP'i ise Mac'e indirilmek üzere sıraya yazılıyor. Kat 2 aynı anda Mac'te bağımsız olarak çalışıyor. [Colab notebook'u](../notebooks/gentf_colab.ipynb) · [CUDA çalıştırıcısı](../src/run_gentf_cuda.py) · [ZIP içe aktarma](../src/run_gentf_validation.py)

13 Aralık 20.43'te kaydedilen notebook çıktısı, Colab kat 4'ün **0,83667338** doğrulama AUC'si ile bitip test tahminlerini ve doğrulanmış çıktı dizinini ürettiğini gösterdi. Mac'te tamamlanan kat 2 model 22 **0,835941436** AUC aldı. Kat 2'de eşli iki-tohum karışımı, tek tohumlu %25 GenTF kontrolüne göre %25 ağırlıkta **+0,000010232**, %60 ağırlıkta **+0,000220143** AUC verdi. Normal sıralar bu iki karşılaştırmada katın içinde hesaplandı. Mac kat 3'e geçti. Kat 2 model 22 (`artifacts/runs/gentf_full_fold2_seed42_model22/marginal_comparison.json`)

13 Aralık 21.42'de Colab ZIP'i yerel arşive alındı. Üç çıktı hash'i, **139.937** doğrulama kimliği ve etiketi ile **299.867** test kimliği doğrulandı. Kat 4'te iki tohumlu karışım, tek tohumlu %25 kontrole göre %25 GenTF ile **−0,000010617**, %60 GenTF ile **+0,000238372** AUC verdi. Kat 4 eşli ölçüm (`artifacts/runs/gentf_full_fold4_seed42_model22/model_bag_comparison.json`)

**Seed 42 tamamlandı.** İki tohumlu %25 GenTF **0,837090186 OOF AUC**, %60 GenTF **0,837334403 OOF AUC** aldı. %60 aday, tek tohumlu %25 kontrolü **+0,000242418** ile ve iki tohumlu %25 adayı beş katın tamamında geçti. Final değerlendirmesi için seed 7'nin tam OOF'u bekleniyor. Seed 42 ağırlık karşılaştırması (`artifacts/runs/gentf_bag_seed42/alternative/metrics.json`)

**14 Aralık sağlayıcı değişikliği.** S6E12'nin kalan Kaggle Notebook GPU oturumu iptal edildi ve yerel GPU çalıştırıcısı durduruldu. Mac'te kesilen katın 16. epoch ara kaydı korunuyor. Kalan altı seed 7 koşusu Colab Pro+ için tek L4 notebook'unda toplandı. Doğrulanmış ara çıktılar aynı ZIP'te birikiyor. ZIP yerelde içe aktarılınca ikinci bölünme ve finalist karşılaştırması üretilecek. [Colab seed 7 notebook'u](../notebooks/gentf_colab_seed7.ipynb)

Colab NVIDIA L4 ayırdı. Gerekli on dosyanın SHA-256 değeri eşleşti. İlk iş, seed 7 model 22 kat 1, kayıtlı **559.751 eğitim** ve **139.938 doğrulama** satırıyla eğitime başladı. Son hücre `gentf_seed7_outputs.zip` dosyasını bir kez indirir. İndirilenler'deki ZIP yerelde denetlenir ve birleştirilir.

**14 Aralık tam doğrulama.** Colab'dan gelen altı kat 07.36'da içe aktarıldı. ZIP'teki tahmin ve metrik hash'leri arşivle eşleşti. İki bölünmenin her birinde **699.689** OOF kaydı üzerinden AUC yeniden hesaplandı. Üç adayın CSV'sindeki **299.867** test kimliği örnek gönderim sırasıyla eşleşti.

| Aday | Seed 42 OOF AUC | Seed 7 OOF AUC |
|---|---:|---:|
| Gönderilmiş %25 GenTF, tek model tohumu | 0,837091985 | 0,837097935 |
| %25 GenTF, iki model tohumu | 0,837090186 | 0,837106160 |
| **%60 GenTF, iki model tohumu** | **0,837334403** | **0,837358181** |

%60 GenTF iki bölünmenin de bütün katlarında kazandı. Kontrole fark seed 42'de **+0,000242418**, seed 7'de **+0,000260246**. Ana aday, iki bölünmedeki en küçük AUC kazancına göre %60 GenTF. Yedek aday, gönderilmiş **59670834**. Bu iki adayın testte en yüksek puanlı %10'luk gruplarının **%97,51'i** ortak. Finalist karşılaştırması (`artifacts/runs/gentf_bag_seed42/finalists.json`) · Seed 7 ağırlık karşılaştırması (`artifacts/runs/gentf_bag_seed7/alternative/metrics.json`)

14 Aralık'ta %60 GenTF CSV'si Kaggle'a **59854017** numarasıyla gönderildi. Puanlama **0,83851 public ROC AUC** ile tamamlandı. Önceki en iyi gönderime göre fark **+0,00021**. 10.40 İstanbul saati kontrolünde sıra **552 / 1.721**, ilk 10 eşiği **0,83910** ve aradaki fark **0,00059**. Gönderilen CSV (`submissions/gentf_bag_60_realmlp_blend_40_rank_seed42.csv`) · [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

## 14 Aralık public Code ve Discussion taraması

Kaggle Code listesinin dört sayfasında **391** public kayıt bulundu. Listeler, aile ve çıktı kaynağı üzerinden tarandı. Seçili kaynaklarda eğitim kodu, veri bağımlılıkları veya son gönderim hücresi okundu. Discussion'ın **34 konusunun tamamı ve 143 yanıtı** incelendi. 11.14 İstanbul saati sıralamasında mevcut aday **554 / 1.721**, public AUC **0,83851** ve ilk 10 eşiği **0,83910**. [Code](https://www.kaggle.com/competitions/playground-series-s6e12/code) · [Discussion](https://www.kaggle.com/competitions/playground-series-s6e12/discussion) · [Public leaderboard](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

### Mevcut finaliste katkı

Her public üye tabloda belirtilen ağırlıkla **0,837334403** seed 42 finalistine eklendi. Karışımda normal sıralar kullanıldı. **699.689** doğrulama kimliği ve beş kat ataması eşleşti. Etiketi yayımlanan bankalarda etiket de karşılaştırıldı. Dimitrios bankasının 23 tek-model AUC'si, dosya manifestinde yayımlanan altı ondalığa tekrar üretildi. Adaylar seed 42 taramasıyla seçildiği için yeni Colab koşusu seed 7'de sabit ağırlıkla değerlendirilmeli. [Kat sonuçları, kaynak bağlantıları ve dosya hash'leri](../artifacts/runs/public_oof_vs_gentf_60.json)

| Tahmin | Ağırlık | Tek başına OOF AUC | Finaliste AUC farkı | Kazanan kat |
|---|---:|---:|---:|---:|
| Dimitrios ters sıralı GenTF, `m019_r1b_causal_rev` | %10 | 0,835333514 | **+0,000084985** | **5/5** |
| Dimitrios sürücüden başlayan sabit sıra, `m018_r1b_causal` | %10 | 0,835816739 | +0,000058136 | 5/5 |
| Dimitrios özgün CSV sırası, `m021_r1b_causal_csv_order` | %10 | 0,835271805 | +0,000057617 | 5/5 |
| NARWHAL HALNet | %10 | 0,836729479 | +0,000031439 | 5/5 |
| Next2060 ondalık kategori ve iç kat TE'li beş RealMLP | %10 | 0,836812715 | +0,000030565 | 5/5 |
| Next2060 GLMBoost LightGBM | %10 | 0,836708328 | +0,000020880 | 5/5 |
| Masaya GPT-2 Small, hedef önde | %10 | 0,834772641 | −0,000001818 | 2/5 |
| Ters sıralı GenTF ve HALNet birlikte | %10 + %10 | | **+0,000112541** | **5/5** |

Son satır, tekli sonuçlar incelendikten sonra ölçüldü. **0,837446944** keşif AUC'si ortak katlı ikinci bölünmede tekrarlanmayı bekliyor. HALNet'in 13 etkileşim çifti tüm etiketlere bakan bir keşif taramasında seçilmiş. Next2060 RealMLP kodu en iyi epoch'u puanlanan katla seçiyor. GPT-2 Small dosyasının manifest hash'i, beş katı ve AUC'si eşleşti. İki epoch ve dört çıkarım sırasıyla yayımlanan GPT-2 sürümü mevcut karışıma katkı vermedi. [Dimitrios OOF bankası](https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e12-attrition-oof-test-predictions) · [HALNet kaynak notebook'u](https://www.kaggle.com/code/omralinovtllama/narwhal-beat-gbms-at-their-game-eda-my-halnet?scriptVersionId=380910677) · [Next2060 kodu](https://www.kaggle.com/code/next2060/s6e12-own-only-glmboost-realmlp-lb-0-83856) · [GPT-2 koşusu](https://www.kaggle.com/code/masayakawamata/s6e12-gpt2-small-target-first)

**Yerel kontroller.** İki kaydedilmiş bölünmede %60 GenTF, taranan %50, %70, %80, %90 ve %100 ağırlıkların tamamını geçti. En yakın %70 adayının farkı seed 42'de **−0,000012239**, seed 7'de **−0,000011906**. Tanımlı iki yumuşak risk ağırlığı da iki bölünmede hafif eksi verdi. %15 düz XGBoost artışı **+0,000012176 / +0,000001525**. Aynı ağırlıkla lojistik başlangıçlı XGBoost iki bölünmede de eksi verdi. Tekrar risk ağırlığı aramaktansa farklı sıralama üreten üyeleri doğrulamak daha yüksek öncelik aldı. [Yerel eşli ölçümler](../artifacts/runs/public_oof_vs_gentf_60.json) · [Risk etkileşimi fikrinin kaynağı](https://www.kaggle.com/code/qiuqiuh/s6e12-pure-bayes-gentf-catboost-7-family-stack)

### Public kaynaklarda doğrulama

- GoodPJW Part 4'ün **0,83906** olarak yayımladığı ana çıktı Danil V65 ile satır bazında aynı. V65, V64'ün sıralamasına iki önceden eğitilmiş üye arasındaki kırpılmış ve riskle ağırlıklandırılmış farkı ekliyor. Kalidenaiarys son hücresi %94 Part 4 V22 ve %6 önceki arşiv karışımını kullanıyor. Bu kaynakların ortak tahmin zinciri var. [GoodPJW Part 4](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83906) · [Danil V65](https://www.kaggle.com/code/malyshevdanil/s6e12-risk-conditional-attrition-ensemble/versions/65) · [Kalidenaiarys kaynak notebook'u](https://www.kaggle.com/code/kalidenaiarys/s6e12-part-4-halnet-rank-blend-0-83906)
- Vedant'ın denetimi **342 OOF sütununda 36 aynı tohumlu 10 kat üyesi** buldu. Part 4'ün tekrar üretiminde 30 üyenin görünen katkısı **+0,000138**. Samet tarifinin ortak beş katta yeniden eğitildiği iki yığında artış **+0,0000006 ve +0,0000025**. Tarama aynı tohumla iç içe geçen katları ayırt edebiliyor. Bu yarışmada kat sayısını değiştirecek ayrı bir deney için ortak değerlendirme satırları ve eğitim kapsamı kontrol edilmeli. [10 kat denetimi](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/767798)
- Davut, 374 üyeli bankasında L2 lojistik yığının diğer temel karışım yöntemlerini beş katta geçtiğini bildiriyor. En iyi on üye ile hill climbing ve L2 skorları yaklaşık eşit. S6E9'daki yerel arşiv bulgusu **65673**, public skora göre ağırlık seçimini aynı bölünmede tekrar ölçtüğünde gelen iyimserliği gösteren benzer bir deney içeriyor. S6E12 simülasyonunda gerçek OOF kaybı olan küçük değişiklikler, denenen kollara göre public boyutlu örneklerin %15–40'ında pozitif görünmüş. [Davut nested CV](https://www.kaggle.com/code/davutkursun/s6e12-ensembling-shoot-out-8-methods-nested-cv) · [S6E9 kaynak notebook'u](https://www.kaggle.com/code/thisray/s6e9-fisher-blend-from-leaderboard-scores) · [Public 20/80 simülasyonu](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/765716)

### Sonraki deney sırası

1. **Colab Pro+ ters sıralı GenTF.** Dimitrios'un 39 tokenlı, hedefi başa koyan ve bağlam alanlarından güçlü sinyallere doğru ilerleyen sırası ilham kaynağı. Yayımlanan bankayla birlikte tam eğitim tarifi doğrulanamadığı için kendi tokenleştiricimizle kat dışı etiket görmeyen bir varyant kur. Önceden sabitlenen ters sıra ve epoch sayısıyla seed 7'de iki tam kat çalıştır. Aynı satırlarda %10 ek katkıyı ölç. Olumlu sonuçta beş kata tamamla ve seed 42'de yeniden eğit. Ashton, sabit 10 epoch'lu D192 dört katman ve altı başlıkla düşük maliyetli bir başlangıç veriyor. Bu sürümün ters CSV sırası, Dimitrios'un bağlamdan sürücülere sırasından farklı. [Dimitrios yöntem notları](https://www.kaggle.com/code/dimitriostsiakoulias/s6e12-attrition-23-model-oof-bank-and-stack) · [Ashton eğitim kodu](https://www.kaggle.com/code/ashtonpeng/s6e12-gen-fixed-rev)
2. **HALNet.** Ayrık alan gömmeleri, parça parça doğrusal sayısal gömmeler ve artık MLP kullanan sınıflandırıcıyı seed 7'de %10 ağırlıkla ölç. 10 sabit epoch ve iç kat hedef kodlamasıyla başla. Etiketle seçilen etkileşim çiftlerini her dış eğitim bölümünün içinde belirle. İki üye ayrı ayrı katkı verirse birlikte tekrar ölç. [HALNet eğitim kodu](https://www.kaggle.com/code/omralinovtllama/narwhal-beat-gbms-at-their-game-eda-my-halnet)
3. **Alan bazında LLR.** GenTF'nin iki sınıf koşulu arasındaki 39 token katkısını ve sıra skorlarını kaydet. Sabit toplama ile yalnız iç katlarda eğitilen L2 lojistik ağırlıklandırmayı eşli ölç. Samet, on katlı kendi modelinde **0,83698 → 0,83721** bildirdi. Ortak beş katlı yığında gözlenen daha küçük kazanç nedeniyle önce tek model ve mevcut finalist üzerinde ayrı ayrı ölç. [Field-LLR deney ve kod bağlantıları](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/767071)
4. **Düşük maliyetli özellik deneyi.** Masaya, özgün 5.000 satırın 140.000 girdi hücresini yeniden üretmiş. Yarışmada iş-yaşam dengesi için fazla mesai, tükenmişlik ve ulaşım süresi katsayıları değişiyor. Mevcut sığ ağaç koluna yalnız bir özellik ekleyerek gözlenen iş-yaşam dengesi ile eğitim katında tahmin edilen değer arasındaki farkı dene. Özgün veriyi doğrudan ekleyen yerel ve public kontroller kazanç göstermedi. [Veri denklemi ve yorumlar](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/764069)

Bu araştırmadaki yerel ölçümler arşivlenmiş OOF dosyalarıyla yapıldı. Private için aday kararı iki tohumdaki eşli OOF farkına ve katlar arasındaki tutarlılığa dayanacak.

## Uygulama iş akışı

| Sıra | Deney | Ölçüm ve geçiş |
|---|---|---|
| 1 | Colab ters sıralı GenTF | Seed 7'nin kat 0 ve 2'si, D192, 4 katman, 6 başlık, seed 31, sabit 10 epoch ve tek çıkarım sırası. Mevcut finaliste %10 ekle. İki pilot farkı pozitifse seed 7'nin beş katını tamamla. |
| 2 | Ters sıranın ikinci bölünmesi | Seed 7 toplam AUC farkı pozitif ve en az 4/5 kat pozitifse seed 42'nin beş katını ve test tahminlerini üret. Aynı ölçütü seed 42'ye uygula. |
| 3 | HALNet | Aynı pilot katlarda mevcut finaliste %10 sabit katkı. Kat içi hedef kodlama, sabit 10 epoch ve EMA. Pilot geçerse iki bölünmede ölç. |
| 4 | Alan bazında GenTF LLR | Sabit toplamı, dış doğrulama etiketlerinden bağımsız üretilen alan katkılarıyla eğitilmiş L2 lojistik ağırlıklandırmaya karşı karşılaştır. |
| 5 | İş-yaşam dengesi artığı | Sığ LightGBM kolunda bir özellik ekle. Model ve tur sayısını sabit tut. Tahmin denklemini dış eğitim satırlarından öğren. |
| 6 | Finalist | Geçen üyeleri ayrı ayrı ve birlikte ölç. Tam test kimliklerini, skor aralığını ve çıktı hash'ini denetle. |

Pilotun model sırası, daha az doğrudan bağlam alanlarını önce ve önceden seçilmiş yedi sürücüyü sona yerleştiriyor. Dimitrios'un yönünü yerel GenTF ile sınayan bir tasarım. 19 dosyalı Colab paketinde veri hash'leri, iki kayıtlı bölünme, finalist OOF tahminleri ve on katın sabit ayarları doğrulandı. Her tamamlanan kat için kimlik eşlemesi ve AUC yeniden hesaplanıyor. Colab çıktıyı kat başına arşivler ve geçiş ölçütünü kendisi uygular. [Colab pilotu](../notebooks/fixed_order_colab.ipynb) · [Yerel giriş noktası](../src/fixed_order_experiment.py)

### Ters sıralı GenTF tamamlandı

14 Aralık'ta Colab Tesla T4 koşusunun on katı içe aktarıldı. Çıktı hash'leri, model ayarları, kat kimlikleri ve OOF etiketleri yerel referansla eşleşti. Her bölünmede **699.689** satırın AUC'si yeniden hesaplandı.

| Bölünme | Mevcut %60 GenTF karışımı | %10 ters sıralı üye eklenince | AUC farkı | Kazanan kat |
|---|---:|---:|---:|---:|
| Seed 7 | 0,837358181 | 0,837387831 | **+0,000029650** | **5/5** |
| Seed 42 | 0,837334403 | 0,837389291 | **+0,000054888** | **5/5** |

Önceden sabitlenen ölçüt iki bölünmede de karşılandı. Seed 42 test tahmini yerelde tekrar üretildi. **299.867** kimliğin sırası ve bütün tahmin sıraları ZIP'teki CSV ile eşleşti. İki adayın en yüksek puanlı %10'luk grupları **%99,38** örtüşüyor. Aday CSV `submissions/gentf_fixed_order_10_finalist_90_rank_seed42.csv`. Eşli sonuçlar ve SHA-256 `artifacts/runs/gentf_fixed_order/verification.json` dosyasında. Sıradaki deney, aynı pilot katlarda HALNet'in %10 katkısı.

Doğrulanmış CSV, 14 Aralık'ta **59869824** numarasıyla Kaggle'a gönderildi ve **0,83857 public ROC AUC** aldı. Önceki en iyi gönderime fark **+0,00006**. 16.37 İstanbul saati anlık tablosunda sıra **548 / 1.739**, ilk 10 eşiği **0,83911** ve aradaki fark **0,00054**. [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

### 14 Aralık yığın ön ölçümü ve bağımsız denetim

| Yöntem | Seed 42 OOF | Eşli fark | Kat | Seed 7 OOF | Eşli fark | Kat |
|---|---:|---:|---:|---:|---:|---:|
| Logit L2 | 0,837338532 | +0,000004129 | 4/5 | 0,837357739 | −0,000000442 | 3/5 |
| Normal sıra L2 | 0,837338039 | +0,000003636 | 4/5 | 0,837357645 | −0,000000536 | 3/5 |
| Hill climbing | 0,837339523 | +0,000005120 | 4/5 | 0,837359368 | +0,000001187 | 3/5 |

Farklar arşivdeki sabit %60/%40 karışıma göre. Hiçbir arşiv yığını iki bölünmenin geçiş ölçütünü karşılamadı. Seed 7 arşivinde GenTF test tahmini bulunmuyor. Özetler `artifacts/runs/stack_screen_seed42/summary.json` ve `artifacts/runs/stack_screen_seed7/summary.json` altında.

Bağımsız denetim global OOF sıra dönüşümündeki dolaylı etkiyi belirledi. Kat içi dönüşümle yeniden hesaplanan sabit karışım seed 42’de **0,837339063**, seed 7’de **0,837359088** aldı. Ters sıralı kontrolün artışı **+0,000054636** ve **+0,000029968**, her iki bölünmede **5/5**. [Bağımsız denetim](leak_audit.md)

**TabM, seed 42 kat 0.** MPS’te üç tohum ve 10 sabit epoch tamamlandı. Tek-model AUC **0,833241399**, aynı OOF satırlarında GenTF ile Spearman **0,981288757**. Sabit karışıma %10 normal sıra ağırlığıyla katkı **−0,000048019**. Seed 42’nin kalan dört katı çalıştırılıyor. Kat ölçümleri `artifacts/runs/tabm_seed42_folds/fold0/metrics.json` altında.

**TabM, seed 42 tam OOF.** 699.689 OOF ve 299.867 test tahmini doğrulandı. Üç tohumlu TabM’nin AUC’si **0,833011963**, GenTF ile Spearman **0,981194488**. Kat içi sabit %10 sıra karışımı **0,837273105**, marjinal fark **−0,000065958**, kazanan kat **0/5**. Ölçümler `artifacts/runs/tabm_seed42/metrics.json` altında.

TabM eklenince normal sıra L2 ön ölçümü aynı TabM’siz yığına göre **+0,000003404** ve **4/5** kat kazandı. Logit L2’nin marjinal farkı **+0,000003355**, kazanan kat **3/5**. Hill climbing TabM’ye ağırlık vermedi. Normal sıra L2 aynı ayarlarla seed 7’ye taşındı. Ön ölçüm `artifacts/runs/stack_screen_tabm_seed42/` altında.

**TabM, seed 7 doğrulaması.** 699.689 OOF ve 299.867 test tahmini doğrulandı. Tek-model AUC **0,832852504**, GenTF ile Spearman **0,980195429**. Normal sıra L2’nin TabM’siz yığına marjinal katkısı **+0,000000311** ve **3/5** kat. Birleşik AUC **0,837357956**, sabit referansa fark **−0,000000225**. TabM iki bölünmeli geçiş ölçütünü karşılamadı. Ölçümler `artifacts/runs/stack_screen_tabm_seed7/normal/metrics.json` altında.

### 15 Aralık eşli maskeli GenTF pilotu

Seed 42 kat 0’ın denetimli ve maskeli kolları aynı Colab T4 üzerinde 20 epoch tamamladı. Drive’dan iki OOF ve iki test çıktısı alındı. Her kolda 139.938 doğrulama kimliği ve etiketi ile 299.867 test kimliği eşleşti. 39 alan LLR toplamı ve sınıf öncülü model skorunu yeniden üretti.

| Karşılaştırma | Denetimli T4 | Maskeli T4 | Eşli fark |
|---|---:|---:|---:|
| Tek GenTF | 0,836872166 | 0,836931175 | +0,000059009 |
| %60 GenTF karışımı | 0,837324399 | 0,837326495 | +0,000002096 |

Önceden belirlenen aynı cihaz ölçütü geçti. Maskeli karışım arşivdeki 0,837344582 kontrolünün **0,000018088** altında kaldı. Bu fark nedeniyle deney yalnız ikinci pilot katına genişletiliyor. Eşli ölçüm ve çıktı hash’leri `artifacts/runs/gentf_pilot_colab_t4_seed42/paired_pilot.json` altında.

### 15 Aralık kat 2 GenTF doğrulaması

Kaggle T4’te iki kolun 20 epoch çıktısı doğrulandı. Her kolda 139.938 OOF kimliği ve etiketi, 299.867 test kimliği ve 39 token LLR toplamı eşleşti.

| Karşılaştırma | Denetimli T4 | Maskeli T4 | Eşli fark |
|---|---:|---:|---:|
| Tek GenTF | 0,835905184 | 0,836079323 | +0,000174140 |
| %60 GenTF karışımı | 0,836351017 | 0,836394077 | +0,000043060 |

Maskeli karışım kat 2’de arşivdeki kontrole göre **+0,000041975** kazandı. İki pilot da aynı cihaz geçiş ölçütünü karşıladı. Seed 42 model tohumu 21 için kat 1, 3 ve 4 hazırlandı. İlk iki pilotun dosyaları tekrar eğitim gerektirmeden aynı OOF derlemesine bağlandı. [Kaggle kat 2](https://www.kaggle.com/code/bulsahkecici/s6e12-gentf-masked-fold-2) · Eşli ölçüm `artifacts/runs/gentf_pilot_kaggle_t4_seed42/paired_pilot.json`.

### 15 Aralık maskeli GenTF tam OOF

Colab ZIP’lerinden kat 1, 3 ve 4 içe aktarıldı. Beş katta toplam 699.689 OOF ve 299.867 test kimliği, kaydedilmiş etiketler, dosya hash’leri ve 39 token LLR toplamı doğrulandı.

| Karşılaştırma | Maskeli varyant OOF | Referans OOF | Eşli fark | Kazanan kat |
|---|---:|---:|---:|---:|
| Tek GenTF, model 21 | 0,836982790 | 0,836978259 | +0,000004531 | 3/5 |
| %60 GenTF karışımı, arşivdeki denetimli model 22 korunarak | 0,837332726 | 0,837339063 | −0,000006337 | 2/5 |

Karışımın kat 0–4 AUC farkları sırasıyla **−0,000018088**, **−0,000051377**, **+0,000041975**, **+0,000012200** ve **−0,000017519**. İki olumlu pilot tam OOF’a taşınmadı. Maskeli varyant seed 7’ye taşınmayacak. Sıradaki deney Colab’da üçüncü denetimli model tohumu 23 ve mevcut iki tohuma eşli katkısı. Tam tahminler ve hash’ler `artifacts/runs/gentf_masked_model21_seed42/` ve `artifacts/runs/gentf_masked21_supervised22_seed42/` altında.

### 16 Aralık denetimli GenTF model 23 tam OOF

Drive’ın tek dış ZIP’e topladığı beş kat içe aktarıldı. 699.689 OOF ve 299.867 test kimliği, kaydedilmiş etiketler, dosya hash’leri ve 39 token LLR toplamı doğrulandı. Model 23 tek başına **0,836888349** OOF AUC aldı.

Model 21+22 karışımının **0,837339063** AUC’sine karşı, GenTF ağırlığı %60’ta sabitken 21+22+23 **0,837346627** aldı. Eşli fark **+0,000007564**, kazanan kat **4/5**. Kat 0–4 farkları sırasıyla **+0,000024746**, **+0,000002440**, **−0,000003436**, **+0,000014309** ve **+0,000000545**. Artış **+0,000020** eşiğinin altında kaldığından üçüncü tohum seed 7’ye taşınmayacak ve tohum artırma duruyor. İki tohumlu denetimli GenTF korunuyor. Sıradaki deney snapshot’ı hazır büyük CatBoost. Eşli ölçüm ve yerel tahminler `artifacts/runs/gentf_supervised_21_22_23_seed42/` altında.

### 16 Aralık gece koşusu

Ters sıralı GenTF kontrolü seed 42’de **0,837393699**, seed 7’de **0,837389057**. Eşli AUC artışı sabit %60/%40’a karşı sırasıyla **+0,000054636** ve **+0,000029968**, her iki bölünmede **5/5**. Tahminler sabit kabul edildiğinde eşli %95 aralıkları seed 42’de **[+0,000036062, +0,000073211]** ve seed 7’de **[+0,000011527, +0,000048411]**. İki bölünme aynı etiketli satırları puanlıyor. Kimlik ve sıra denetimi `artifacts/runs/overnight_blend_reverse/archive_verification.json`, eşli aralıklar `artifacts/runs/overnight_hybrid/paired_uncertainty.json` altında.

- **Arşiv karışımı.** Seed 42’de öne çıkan %65 sabit karışım, %20 ters sıra ve %15 XGBoost, kontrole karşı **+0,000020229** ve **4/5** aldı. Ağırlıklar sabit tutulduğunda seed 7’de **−0,000015282** ve **2/5** görüldü. [Seed 7 doğrulaması](../artifacts/runs/overnight_blend_reverse/validation.json)
- **HALNet pilotu.** Seed 7’nin önceden seçilen 0 ve 2. katlarında %10 ek ağırlığın kontrol farkı sırasıyla **+0,000025255** ve **−0,000004689**. İki katın da pozitif olması koşulu sağlanmadı. MPS koşuları her epoch sonunda checkpoint yazdı. [Kat 0](../artifacts/runs/overnight_halnet/seed7_fold0/halnet_metrics.json) · [Kat 2](../artifacts/runs/overnight_halnet/seed7_fold2/halnet_metrics.json)
- **Hibrit GenTF.** Public bankanın `m038` üyesi, seed 42’de aynı satırlara %10 kat içi normal sıra ağırlığıyla eklendiğinde kontrolün üstüne **+0,000062889** ve **5/5** verdi. Arşiv kimliği ve etiketleri eşleşti. Yayımlanan tarif sekiz saf olasılık epoch’u ve iki epoch `NLL/alan + 0,25 × BCE` ile eğitiyor. Yerel eşli pilot iki kolu aynı sekizinci epoch checkpoint’inden ayırıyor, son epoch’u sabit kullanıyor ve önce seed 42’nin 0 ve 2. katlarını ölçüyor. Pilot ve tam koşu ölçütleri `artifacts/runs/overnight_hybrid/protocol.json` altında. [Public OOF bankası ve yöntem](https://www.kaggle.com/code/dimitriostsiakoulias/s6e12-attrition-26-model-oof-bank-and-stack) · [Yerel eğitim](../src/gentf_hybrid.py)

Hibrit GenTF’nin %10 katkısı mevcut kontrole göre kat 0’da **+0,000017819**, kat 2’de **+0,000019547**. Aynı checkpoint’ten çıkan saf kayıp koluna göre farklar **−0,000016634** ve **+0,000025668**. İki katta da saf kolu geçme koşulu sağlanmadı. [Yerel pilot](../artifacts/runs/overnight_hybrid/seed42_pilot.json)

| Seed 42 tam OOF deneyi | Kontrole eşli fark | Pozitif kat |
|---|---:|---:|
| [Düzenlileştirilmiş derinlik 4 CatBoost](../artifacts/runs/overnight_cat4_seed42/blend/metrics.json) | +0,000008662 | 2/5 |
| [Derinlik 2 XGBoost](../artifacts/runs/overnight_blend_xgb_b4/seed42/metrics.json) | +0,000003492 | 4/5 |
| [Toplamsal GLM ve dilimli etkileşimler](../artifacts/runs/overnight_glm_seed42/blend/metrics.json) | +0,000004970 | 3/5 |
| [Toplamsal GLM ve yumuşak etkileşimler](../artifacts/runs/overnight_glm_smooth_seed42/blend/metrics.json) | +0,000004996 | 3/5 |
| [İş-yaşam dengesi artığıyla LightGBM değişimi](../artifacts/runs/overnight_wlb_seed42/comparison.json) | −0,000003938 | 2/5 |

Tam veriyle eğitilen GenTF model 21+22 ve RealMLP’nin 299.867 test tahmini doğrulandı. Beş kat ortalamalarıyla Spearman sırasıyla **0,999431** ve **0,999094**. Bu ölçüm test sırasının tutarlılığına ait. [GenTF karşılaştırması](../artifacts/runs/overnight_full/comparison.json) · [RealMLP karşılaştırması](../artifacts/runs/overnight_full/realmlp_comparison.json)

07.30 durum kaydında büyük CatBoost’un ilk dış katında üç iç katın ölçümü tamamlanmıştı. Dördüncü iç kat birkaç saniye sonra bitti. 09.14 kontrolünde beşinci iç kat 3.271/10.000 turdaydı ve checkpoint günceldi. İlk dört iç katta 5.000 tur en yüksek AUC’yi verdi. Bu aşamada büyük CatBoost için dış OOF ölçümü oluşmadı. [07.30 durum kaydı](../artifacts/runs/overnight_hybrid/status.json)

### 16 Aralık büyük CatBoost GPU tam OOF

Colab L4 ZIP’inden beş kat içe aktarıldı. Veri ve dosya SHA-256 değerleri, 699.689 OOF kimliği ve etiketi ile 299.867 test kimliğinin sırası doğrulandı. GPU kat 0 karşılaştırma için 5.000 ağaçla sabitlendi. Kat 1–4’te 5.000, 7.500 ve 10.000 turun iç kat ortalamaları karşılaştırıldı. Dört katın tamamı 5.000 turu seçti. Kat 0’da GPU AUC **0,836533720**, CPU AUC **0,836476287** ve eşli fark **+0,000057434**. [CPU–GPU karşılaştırması](../artifacts/runs/catboost_large_gpu_seed42_folds/cpu_gpu_fold0.json)

Tek GPU modeli **0,836276044** OOF AUC aldı. Arşivdeki CatBoost üyesine karşı kazanç **+0,000678395** ve **5/5** kat. Karışımlar için kontrol, kat içinde normal sıra dönüşümüyle hesaplanan ters sıralı GenTF adayı (**0,837393699**).

| Seed 42 karışımı | OOF AUC | Kontrole fark | Pozitif kat |
|---|---:|---:|---:|
| %10 GPU CatBoost ekle | 0,837404831 | +0,000011131 | 4/5 |
| %25 GPU CatBoost ekle | 0,837370505 | −0,000023195 | 1/5 |
| %50 GPU CatBoost ekle | 0,837176784 | −0,000216915 | 0/5 |
| Mevcut CatBoost üyesini değiştir | 0,837406563 | +0,000012864 | 4/5 |

En yüksek artış, kullanılan **+0,000020** geçiş eşiğinin altında kaldı. CatBoost mevcut finalist karışımını değiştirmedi ve seed 7’ye taşınmadı. Beş katın ayrı metrikleri, birleşik OOF ve test tahminleri ile doğrulanan yerel tek-model CSV’si koşu klasöründe. [Tam ölçümler](../artifacts/runs/catboost_large_gpu_seed42_screen/metrics.json)

### 16 Aralık yerel artefakt karışımı

Yerel arşivden 12 üye kullanıldı. OOF skorları her doğrulama katının kendi içinde normal sıralara dönüştürüldü. Kat içi ağırlıklar sabit tutuldu. Seed 42’de 36 tarif ölçüldü. Tam seed 7 OOF’u bulunan 15 tarif arasındaki seed 42 seçimi, ikinci bölünmeye aynı ağırlıklarla taşındı. Test karışımlarında seed 42 tahminleri ve örnek gönderim sırası kullanıldı.

| Tarif | Seed 42 OOF | Kontrole fark | Pozitif kat | Seed 7 OOF | Kontrole fark | Pozitif kat |
|---|---:|---:|---:|---:|---:|---:|
| Ters sıralı GenTF kontrolü | 0,837393699 | | | 0,837389057 | | |
| %90 kontrol, %10 XGBoost değer hedef kodlaması | 0,837405179 | +0,000011479 | 5/5 | 0,837395400 | +0,000006343 | 3/5 |
| %85 kontrol ve altı arşiv üyesi | 0,837415348 | +0,000021648 | 5/5 | | | |

Altı üyeli ekin toplam ağırlıkları **%3,75 GPU CatBoost**, **%2,25 düzenlileştirilmiş CatBoost**, **%3 B4 XGBoost**, **%3 yumuşak etkileşimli GLM**, **%1,5 GenTF model 23** ve **%1,5 maskeli GenTF**. Seed 42 geçiş ölçütünü karşıladı. Altı üyenin seed 7 arşivi eksik. %10 XGBoost iki bölünmede de pozitif birleşik fark verdi ve iki bölünmeli **+0,000020, en az 4/5 kat** ölçütünü karşılayamadı. [Seed 42 ölçümleri](../artifacts/runs/artifact_blend_20261216/discovery.json) · [Seed 7 ölçümleri](../artifacts/runs/artifact_blend_20261216/validation.json)

İki yerel CSV de 299.867 test kimliğini örnek gönderim sırasıyla içeriyor. Tarifler, kaynak hash’leri ve kat bazında AUC farkları koşu dizininde kayıtlı. [Altı üyeli ek CSV](../artifacts/runs/artifact_blend_20261216/diverse_15/submission.csv) · [%10 XGBoost CSV](../artifacts/runs/artifact_blend_20261216/xgb_10/submission.csv) · [Çalıştırıcı](../src/artifact_blend.py)

Altı üyeli ek içeren CSV, 16 Aralık 2026’da **59965903** numarasıyla Kaggle’a gönderildi ve **0,83858 public ROC AUC** aldı. Önceki en iyi gönderime (**59869824**) fark **+0,00001**. İstanbul saatiyle 15.34’te sıra **609 / 1.933**, ilk 10 eşiği **0,83914**. [Kaggle gönderimleri](https://www.kaggle.com/competitions/playground-series-s6e12/submissions) · [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

### 16 Aralık public artefakt taraması

Public üyelerin her biri, **0,837415348** seed 42 OOF AUC’li 59965903 karışımına **%10** sabit ağırlıkla ayrı ayrı eklendi. Normal sıra dönüşümü kendi doğrulama katında hesaplandı. Aynı seed ile 5 ve 10 kat kullanan dosyalar arasında eğitim kapsamı değiştiğinden bu ön ölçüme yalnız tek bölünmeli 5 kat üyeleri alındı. Public banka ve test dosyası puanları, yerel eşli AUC’den ayrı tutuldu.

| Public üye | Tek OOF AUC | Yerel karışım AUC | Eşli fark | Pozitif kat |
|---|---:|---:|---:|---:|
| Dimitrios ters sıralı GenTF `m019` | 0,835333514 | 0,837484379 | +0,000069032 | 5/5 |
| Dimitrios hibrit ters sıralı GenTF `m038` | 0,836406941 | 0,837475667 | +0,000060319 | 5/5 |
| Dimitrios sürücüden başlayan GenTF `m018` | 0,835816739 | 0,837461267 | +0,000045919 | 5/5 |
| GIRAFFE HybGen 1M Field-LLR | 0,837091388 | 0,837456610 | +0,000041263 | 5/5 |
| GIRAFFE v4 nested | 0,837369998 | 0,837449271 | +0,000033923 | 5/5 |
| GIRAFFE HybGen 1M ortalama | 0,836584510 | 0,837444041 | +0,000028693 | 5/5 |
| Georgy sabit turlu GLMBoost | 0,836891762 | 0,837433307 | +0,000017960 | 5/5 |
| Subodh GenTF D320, 20 epoch | 0,836883664 | 0,837425523 | +0,000010175 | 5/5 |
| Subodh sığ XGBoost, değer/token TE | 0,836563515 | 0,837424696 | +0,000009348 | 4/5 |

Dimitrios’un 9 ve Georgy’nin 8 üyesinin OOF/test kimlikleri ile kat bazında yayımlanan AUC’leri eşleşti. Dimitrios’un yayımlanan hedef etiketleri de doğrulandı. `m019` ve `m038` için yayımlanan eğitim ayarları ikinci bölünmede ölçülmedi. `m038` iki EMA checkpoint’ini birleştiriyor. En iyi checkpoint seçiminin etiket kapsamı ayrıca doğrulanmalı. Georgy’nin GLMBoost kolu 2.440 sabit tur kullanıyor. [Dimitrios bankası](https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e12-attrition-oof-test-predictions) · [Georgy bankası](https://www.kaggle.com/datasets/georgymamarin/s6e12-oof-test-predictions-16-models-one-split) · [Dimitrios yerel metrikleri](../artifacts/runs/public_artifact_screen_20261216/dimitrios_screen.json) · [Georgy yerel metrikleri](../artifacts/runs/public_artifact_screen_20261216/georgy_screen.json)

GIRAFFE Field-LLR çiftinin SHA-256 değerleri ve tek-model AUC’si yayınla eşleşti. NPY’lerde kimlik ve kat sütunu bulunmadığı için hizalama, yayıncının train/test CSV sıra sözleşmesine dayanıyor. İki tek-sıra HybGen çıktısının AUC’si manifestten yaklaşık 0,000003 düşük çıktı. Ön eğitim, train ve test özelliklerini etiket kullanmadan bir araya getiriyor. Nested GIRAFFE dosyası 5 katlı bir üst karışım olarak etiketlenmiş. Kaynaktaki üç HierBoost üyesi 10 kat kullanıyor. Subodh’un daraltılmış altı kolonluk taramasında train ve test kimlikleri eşleşti. Yayımlanan 18 üyede tek ve çok bölünmeli kollar var. [GIRAFFE bankası](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank) · [Subodh bankası](https://www.kaggle.com/datasets/subodhdahal/s6e12-oof-18-models) · [Yerel GIRAFFE metrikleri](../artifacts/runs/public_artifact_screen_20261216/giraffe_screen.json) · [Yerel Subodh metrikleri](../artifacts/runs/public_artifact_screen_20261216/subodh_screen.json)

Jinusun’un kaynakları belirtilen dört public test CSV’si dosya hash’leriyle doğrulandı. Bu dört çıktı arasındaki Spearman **0,999823–0,999978**. Güncel **0,83907** zincirindeki Kalidenaiarys ve Busyaprime, kaynaklarında varsayılan tahminin GoodPJW Part 4 V24’ten geldiğini gösteriyor. GIRAFFE v4’ün public CSV’si de paylaşılan taban tahminlerine sıra düzeltmesi ekliyor. Ham HybGen Field-LLR ayrı bir adaydır ve GoodPJW 0,83906 CSV’siyle test Spearman’ı **0,998097**. [Jinusun dosya ve kaynak listesi](https://www.kaggle.com/datasets/jinusun/s6e12-credited-partner-files) · [GoodPJW](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83907) · [Busyaprime kat denetimi](https://www.kaggle.com/code/busyaprime/lb-0-83907-41-ten-fold-oofs-inflate-your-cv)

**Kaggle sonucu.** %90 yerel 59965903 karışımı ile %10 Dimitrios `m019`, **59966589** numarasıyla gönderildi. Seed 42 OOF AUC **0,837484379**, eşli kazanç **+0,000069032** ve **5/5** kat. 16 Aralık 2026’da public ROC AUC **0,83864** oldu ve önceki en iyi skor **0,83858**’i **+0,00006** geçti. İstanbul saatiyle 15.56’da sıra **585 / 1.933**, ilk 10 eşiği **0,83914**. [Kaggle gönderimleri](https://www.kaggle.com/competitions/playground-series-s6e12/submissions) · [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) · [Yerel OOF ve kaynak kimlikleri](../artifacts/runs/public_m019_10_seed42/metrics.json)
