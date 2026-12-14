# S6E12 — Predicting Employee Attrition

Kaggle yarışması, her test kimliği için `attrition` olasılığı istiyor. Metrik ROC AUC. [Yarışma ve veri sayfası](https://www.kaggle.com/competitions/playground-series-s6e12/data)

| Klasör | İçerik |
|---|---|
| `data/` | Kaggle'ın `train.csv`, `test.csv` ve `sample_submission.csv` dosyaları |
| `src/` | Veri denetimi, özellik üretimi, eğitim ve tahmin kodu |
| `artifacts/folds/` | Satır kimlikleriyle doğrulama katları |
| `artifacts/oof/` | İlk karşılaştırmanın eğitim dışı (OOF) tahminleri |
| `artifacts/runs/` | Koşu başına OOF, test tahminleri, metrikler, modeller ve gönderim CSV'si |
| `logs/` | Deney günlüğü, araştırma ve Kaggle takip raporu |
| `notebooks/` | Ortak eğitim kodunu Kaggle ve Colab'da çalıştıran notebook |
| `submissions/` | Final için seçilen gönderimlerin çalışma klasörü |

[Ajan görevleri ve ortak çalışma planı](AGENTS.md) · [Açık kaynak araştırması](logs/research.md)

GitHub kopyası kodu, notebook'ları ve seçili sonuç özetlerini içerir. Yarışma CSV'leri, satır bazlı tahminler ve model dosyaları yerel çalışma klasöründe saklanır. Deney notlarında bunların yerel yolları belirtilir.

10 Aralık gece koşusunda 700 tur, 450 tura göre kayıtlı beş katta +0,000065979 ve seed 7'de +0,000052379 OOF ROC AUC kazandırdı. 700 turluk özel Kaggle notebook'u tamamlandı ve gönderim kimlikleri doğrulandı. [Gece çalışma kaydı](logs/overnight.md) · Kaggle v2 metrikleri (`artifacts/runs/kaggle_reference_v2/metrics.json`)

## Ana aday

Ana aday, iki model tohumlu GenTF'yi %60 ve RealMLP içeren temel karışımı %40 normal sıra ağırlığıyla kullanıyor. Seed 42'de **0,837334403**, seed 7'de **0,837358181** OOF ROC AUC aldı. Gönderilmiş kontrole göre kazanç sırasıyla **+0,000242418** ve **+0,000260246**. Her iki bölünmenin beş katında iyileşti. Gönderilen CSV (`submissions/gentf_bag_60_realmlp_blend_40_rank_seed42.csv`) · Finalist karşılaştırması (`artifacts/runs/gentf_bag_seed42/finalists.json`)

Kaggle gönderimi **59854017**, **0,83851 public ROC AUC** aldı. Önceki en iyi skordan artış **+0,00021**. 14 Aralık 2026, 10.40 İstanbul saati kontrolünde sıra **552 / 1.721** ve ilk 10 eşiği **0,83910**. [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

Yedek aday, RealMLP karışımını %75 ve tek model tohumlu GenTF'yi %25 normal sıra ağırlığıyla kullanıyor. Seed 42'nin beş katında **0,837091985 OOF ROC AUC** ve **+0,000450323** artış sağladı. Test tahmini, beş GenTF modelinin log-olasılık oranı ortalamasını kullanıyor. Tam OOF ölçümleri (`artifacts/runs/gentf_seed42/metrics.json`) · Gönderim CSV'si (`submissions/incumbent_75_gentf_25_rank_seed42.csv`)

Kaggle gönderimi **59670834**, **0,83830 public ROC AUC** aldı. Önceki skordan artış **+0,00036**. 10 Aralık 2026, 23.48 İstanbul saati kontrolünde sıra **471 / 1.386** ve ilk 10 eşiği **0,83901**. [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

Önceki aday, iki üyeli referansı %75 ve dört epoch'luk token RealMLP'yi %25 normal sıra ağırlığıyla kullanıyor. Seed 42'de **0,836641662**, seed 7'de **0,836647971** OOF ROC AUC elde etti. Karışım iki bölünmenin de beş katında iyileşti ve gönderim **59650427**, **0,83794 public ROC AUC** aldı. GenTF'nin seed 7 ilk kat T4 tekrarında bu aday **+0,000497706** kazanç gördü. Önceki adayın CSV'si (`submissions/incumbent_75_realmlp_25_rank_seed42.csv`) · Seed 7 RealMLP doğrulaması (`artifacts/runs/blend_realmlp_token_seed7/metrics.json`) · [Ayrıntılı GenTF sonuçları](logs/research.md#seed-42-tam-oof-doğrulaması)

İki üyeli referans, spline başlangıç skorlu dört yapraklı LightGBM (3.600 tur) %75 ve derinlik 7 CatBoost (650 tur) %25 karışımı. Seed 42'de **0,836351066**, seed 7'de **0,836371395** OOF ROC AUC ve ilk gönderimde **0,83770 public AUC** aldı. İlk gönderim CSV'si (`submissions/lgb_spline4_cat7_blend_seed42.csv`) · İkinci bölünme (`artifacts/runs/lgb_spline4_cat7_blend_seed7/metrics.json`)

## İlk 10 hedefi için deney planı

Başlangıç modeli **15 yapraklı LightGBM + kat içi tam değer ve kategori hedef kodlaması**. 450 turda 0,835674 OOF ROC AUC aldı. Ham modele göre +0,000389 kazanç beş katın tamamında görüldü. Basamak özellikleri, sekiz alan özelliğini birlikte ekleme ve spline ile eşit karışım ilk turda ek kazanç vermedi. [İlk 11 adayın sonuçları](logs/initial_review.md)

```mermaid
flowchart TD
    A["27 girdi · id yalnızca eşleştirme için"] --> F["Kaydedilmiş 5 stratified kat · seed 42"]
    F --> B["Ölçülen referans · LightGBM + hedef kodlama"]
    B --> S["İlk CSV · referansın public AUC ve sırasını kaydet"]
    B --> O["Deney 1 · özgün İK verisinin katkısı"]
    F --> C["Deney 2 · ham kategorilerle CatBoost"]
    B --> T["Deney 3 · LightGBM ayarları"]
    O --> V["Aynı satırlarda kat bazında AUC farkı"]
    C --> V
    T --> V
    B --> V
    V --> E["En güçlü tek model ve katkı veren karışım"]
    E --> R["Seçimleri sabitle · ikinci kat bölünmesinde doğrula"]
    R --> P["Test olasılıkları · son gönderimleri seç"]
```

| Sıra | Yapılacak iş | Karar ölçütü |
|---|---|---|
| 1. Referans CSV | Ölçülen modeli aynı beş katta eğit. Dış eğitim satırlarını dört iç katta kodla. Dış doğrulama ve test için kodlayıcıyı yalnız ilgili dış eğitim etiketleriyle öğren. Beş test olasılığının ortalamasını al. | OOF skorunu yeniden üret. CSV'de 299.867 satır, örnek gönderimle aynı kimlik sırası ve tamamı sonlu, 0–1 aralığında `attrition` olasılıkları beklenir. İlk gönderimin public AUC’sini ve sırasını kaydet. |
| 2. Özgün veri | Yarışmaya kaynak olan İK verisinin şemasını, hedef tanımını ve yarışma satırlarıyla tekrarlarını incele. İlk deneyde özgün veriden hesaplanan değer/kategori bazlı yumuşatılmış ayrılma oranlarını referansa ekle. | Birebir örtüşen satırları dış kaynak istatistiklerinden çıkar. Özellik paketini aynı beş katta açıp kapatarak katkısını ölç. [Özgün veri](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) · [Dış veri kuralları](https://www.kaggle.com/competitions/playground-series-s6e12/rules) |
| 3. CatBoost | Ham kategorik sütunlarla, aynı katlarda CatBoost dene. İlk tur için derinlik 5 ve 7 yeterli. Her adayda kimlik bazlı OOF ve test olasılıklarını sakla. | Hem tek model AUC’sini hem referansa %25 ve %50 ağırlıkla katıldığında oluşan AUC farkını ölç. |
| 4. LightGBM | 15 yaprak ve mevcut kodlama ile önce 300, 450 ve 700 turu aynı eğitim koşusunda karşılaştır. Kazanan tur çevresinde yaprak başına asgari örnek sayısını dene. | Her değişiklikte referansa karşı beş ayrı AUC farkını ve birleşik OOF AUC’yi kaydet. |
| 5. Final seçimi | En güçlü tek model ile umut veren bir karışımın ayarlarını sabitle. İkisini ikinci bir stratified bölünmede baştan eğit. | Kazanç ikinci bölünmede de görülürse karışımı final adayı yap. Uygun iki aday çıkarsa en güçlü tek model ile doğrulanmış karışımı seç. |

## Çalışma ortamı

Yerel yarışma klasörü deneylerin ana kopyasıdır. **PC** üzerinde referans, LightGBM, veri eşleştirme ve son CSV kontrolünü çalıştır. Referans 10 Aralık 2026'da kayıtlı beş katta **0,835673609** OOF ROC AUC'yi yeniden üretti. Metrikler (`artifacts/runs/reference/metrics.json`) · Gönderim CSV'si (`artifacts/runs/reference/submission.csv`)

Yeni bir kopyada Python ortamını hazırla ve yarışma verisini kendi Kaggle oturumundan indir.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt kaggle
mkdir -p data artifacts/folds
kaggle competitions download -c playground-series-s6e12 -p data
unzip -n data/playground-series-s6e12.zip -d data
```

Eğitim CSV'sinin satır sırasını koruyarak iki kat dosyasını oluştur.

```bash
python - <<'PY'
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

train = pd.read_csv("data/train.csv", usecols=["id", "attrition"])
output = Path("artifacts/folds")
output.mkdir(parents=True, exist_ok=True)
for seed in (42, 7):
    folds = np.empty(len(train), dtype=np.int8)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (_, holdout) in enumerate(splitter.split(train["id"], train["attrition"])):
        folds[holdout] = fold
    train[["id"]].assign(fold=folds).to_csv(output / f"stratified5_seed{seed}.csv", index=False)
PY
```

Referansı yeni bir çıktı dizininde çalıştır.

```bash
python src/train_reference.py \
  --threads 4 --jobs 3 --output-dir artifacts/runs/reference_repeat
```

Her koşuda `metrics.json`, `oof.npz`, `test.npz`, `models/` ve `submission.csv` birlikte kaydedilir. Kaydedilmiş LightGBM modellerine doğrudan tahmin yaptırmak için aynı eğitim verisi ve kat dosyasından hedef kodlamalarını yeniden üret. Aynı iç katları yeniden elde etmek için eğitim dosyasındaki satır sırasını koru.

İlk karşılaştırmayı yeniden çalıştıran aşağıdaki komut arşiv OOF dosyasını, kat dosyasını ve skorları yeniden yazar.

```bash
python src/compare_pipelines.py --threads 4 --jobs 3
```

GPU deneylerini **Colab** üzerinde çalıştır. Ters sıralı GenTF paketi, iki tamamlanmış ana aday OOF dosyasını ve seed 42 test tahminlerini yerel arşivden okur. Veriyi ve katları aynı sürümden kullan. [Referans notebook](notebooks/reference.ipynb) · [Ters sıralı GenTF notebook'u](notebooks/fixed_order_colab.ipynb) · [Geçiş ölçütleri](logs/research.md#uygulama-iş-akışı)

```bash
python src/fixed_order_experiment.py prepare artifacts/runs/.fixed_order_colab/fixed_order_inputs.zip
```

Ortamlar arasında deney taşırken model ayarlarını, paket sürümlerini, kat dosyasını ve tahminleri birlikte sakla. OOF ve test dosyalarını yerelde `id` ile birleştir.

### Kaggle takibi

macOS kullanıcı görevi Discussion ve Code'u İstanbul saatiyle **03.00, 06.00, 10.00, 14.00, 19.00 ve 23.00**'te kontrol eder. Öncelikli forum başlıklarının yorumlarından deney fikirleri, seçili notebook kaynaklarından yöntem ve sayısal ayarlar çıkarır. Yerel Kaggle CLI oturumunu kullanır ve **1 Ocak 2027, 02.59** yarışma kapanışından sonra yeni sorgu yapmaz. Mac kullanıcı oturumu açıkken çalışır. Güncel takip raporu (`logs/kaggle_watch/latest.md`)

```bash
python3 src/watch_kaggle.py
launchctl print "gui/$(id -u)/local.kaggle.s6e12.watch"
```

## Sıralamayı nasıl takip edeceğiz?

9 Aralık 2026 kontrolünde public tablonun 10. satırı **0,83899** AUC idi. İlerlemeyi aynı tabloda ölçmek için ilk referans gönderimini kullan. Yerel OOF ile public skor farklı satırlarda hesaplanır. Final sırasını private tablo belirler. Yarışmada günde en fazla 5 gönderim ve en fazla 2 final seçimi var. [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) · [Yarışma kuralları](https://www.kaggle.com/competitions/playground-series-s6e12/rules)

Arşivden benzer yarışmaları ve kaynaklı önerileri getiren komut (`../playground_research/docs/USING_FROM_A_COMPETITION.md`)
