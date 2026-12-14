# S6E12 veri denetimi ve ilk model karşılaştırması

İlk model adayı **15 yapraklı LightGBM, kat içi tam değer ve kategori hedef kodlaması**. Ham özellikler modelde kalıyor. Bu aday ortak beş katın tamamında ham tabanı geçti ve 0,835674 OOF ROC AUC aldı.

## Veri ve doğrulama

- Eğitimde 699.689, testte 299.867 satır ve 27 model girdisi var. Eğitimde 124.487 ayrılma etiketi var (%17,79). Eksik değer, tam özellik tekrarı ve train–test tam eşleşmesi bulunmadı.
- `id` sırasının on eşit diliminde pozitif oran %17,52–%18,03. `id` hariç, 60.000 doğrulama satırında train ile testi ayırmaya çalışan modelin AUC’si 0,50034. Ölçülen iki sonuç beş katlı stratified doğrulamayı destekliyor. [Veri profili](data_profile.json)
- Tek değişken sıralama AUC’si, doğru yön kullanıldığında, `engagement_score` için 0,77851 ve `burnout_score` için 0,77840. `manager_support_score` 0,71360. Ayrılma oranı `work_mode` gruplarında uzaktan %11,26, hibrit %17,11 ve ofisten %23,79. Bunlar veri içindeki ilişkiler.
- `years_at_company` 2.065 satırda `total_working_years` değerinden büyük. 876 satırda son terfiden geçen süre şirket kıdemini geçiyor. Bu ilişkilerden türeyen özellikler ayrı deney kolunda denendi.

## Deney sonuçları

Beş dış kat sabit ve stratified, karıştırma tohumu 42. Hedef kodlamaları, dış eğitim verisinde dört iç katla oluşturuldu. Dış doğrulama için kodlamalar yalnız ilgili dış eğitim satırlarıyla öğrenildi. LightGBM’de öğrenme oranı 0,05, en az yaprak gözlemi 100. Tablo, önceden belirlenen 450 iterasyondaki sonuçları gösteriyor. 225 iterasyon kontrolü de [deney CSV’sinde](initial_experiments.csv).

| Aday | OOF ROC AUC | Ham 15 yaprağa fark | Ham tabanı geçtiği kat |
|---|---:|---:|---:|
| LightGBM 15 yaprak + tam değer ve kategori hedef kodlaması | **0,835674** | **+0,000389** | **5/5** |
| Aynı hedef kodlamasına basamak anahtarları eklenince | 0,835666 | +0,000381 | 5/5 |
| LightGBM 15 yaprak, ham | 0,835285 | — | — |
| LightGBM 31 yaprak, ham | 0,835062 | −0,000223 | 0/5 |
| LightGBM 15 yaprak + sekiz alan özelliği | 0,834892 | −0,000393 | 0/5 |
| Ham LightGBM 15 yaprak ile spline lojistiğin %50/%50 karışımı | 0,834741 | −0,000544 | 0/5 |
| LightGBM 4 yaprak, ham | 0,834487 | −0,000798 | 0/5 |
| Spline lojistik regresyon | 0,832211 | −0,003074 | 0/5 |

Hedef kodlamasının kazancı kat başına +0,000265 ile +0,000550 arasında. Aynı OOF satırlarında eşli DeLong yaklaşımıyla %95 fark aralığı +0,000275 ile +0,000503. Bu aralık, tahminleri sabit kabul eder. Model seçimi ve kat düzeni değiştiğinde oluşacak belirsizlik ayrı değerlendirilir.

## Önceki yarışmalardan ne taşınıyor?

- **S6E11 ile ortak.** Aynı katlarda karşılaştırma ve kat içi değer kodlaması S6E12’de de işe yaradı. Bu deneyde tam değer ve kategori kodlamaları tek paket olarak ölçüldü. [S6E11 dersleri](../../playground_research/seasons/season_06/competitions/playground-series-s6e11/lessons.md)
- **S6E11’den farklı.** 450 iterasyonda 15 yaprak, 4 ve 31 yaprağı beş katın tamamında geçti. Basamak anahtarlarının yalnız tam değer ve kategori kodlamasına göre farkı −0,000008 ve 1/5 pozitif kat. İlk modelde bu basamak anahtarlarını dışarıda tutmak için yeterli kanıt var.
- **S3E03 ile ortak.** Çalışan ayrılma tahmini ve ağaç tabanı yararlı bir başlangıç benzerliği. S3E03’ten uyarlanan gelir/yaş ve iş değiştirme oranı, kıdem farkları ve skor etkileşimleriyle birlikte tek blokta denendi. Blok 0/5 katta ham tabanı geçti. Tekil etkileşimlerin etkisi için ayrı karşılaştırma gerekir. [S3E03 kod ve çözüm özeti](../../playground_research/seasons/season_03/competitions/playground-series-s3e3/code_analysis.md)
- **Ensemble koşullu.** Spline lojistik ile eşit karışım ham tabanı düşürdü. Yeni model ailesi ancak kat dışı tahminleri güçlü tabana ek katkı sağladığında yığına girmeli.

Karşılaştırmanın kapsamı yarışma eğitim verisi ve yerel CV. Dış veri, daha geniş parametre araması ve Kaggle skorları ayrı deneyler.

## Tekrar üretme

S6E12 klasöründen, mevcut paketleri içeren komşu ortamla çalıştırıldı.

```bash
../playground-series-s6e11/.venv/bin/python src/compare_pipelines.py --threads 4 --jobs 3
```

[Deney kodu](../src/compare_pipelines.py) · Kat kimlikleri (`artifacts/folds/stratified5_seed42.csv`) · OOF tahminleri (`artifacts/oof/initial_comparison.npz`)
