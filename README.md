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

## Son durum ve deney kayıtları

16 Aralık 2026 saat 15.56 İstanbul kontrolünde en iyi gönderim **59966589**, **0,83864 public ROC AUC** ve **585 / 1.933** sıra aldı. İlk 10 eşiği **0,83914**, fark **0,00050**. Karışım %90 yerel blend ve %10 Dimitrios ters sıralı GenTF `m019` kullanıyor. [Kaggle sıralaması](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) · [Aday ve doğrulama kaydı](logs/final.md)

| Çalışma | Sonuç | Kayıt |
|---|---|---|
| Büyük CatBoost GPU ZIP’i | Beş kat doğrulandı. Tek-model seed 42 OOF AUC **0,836276044**. En iyi karışım katkısı **+0,000012864**. | [Deney ve kat sonuçları](logs/research.md#16-aralık-büyük-catboost-gpu-tam-oof) · [GPU süreleri](logs/gpu_budget.md) |
| Yerel artefakt karışımları | 36 tarif seed 42’de ölçüldü. En iyi yerel tarif **0,837415348** OOF AUC ve **59965903** numarasıyla **0,83858** public AUC aldı. | [Ağırlıklar, seed 7 karşılaştırması ve CSV’ler](logs/research.md#16-aralık-yerel-artefakt-karışımı) |
| Public artefakt taraması | Dört bankadan 29 üye ölçüldü. %10 `m019` katkısı seed 42’de **+0,000069032** ve **5/5** kat. | [Kaynaklar, eşli ölçümler ve sınırlar](logs/research.md#16-aralık-public-artefakt-taraması) · [Kaggle taraması](logs/kaggle_watch/latest.md) |
| `%10 m019` gönderimi | **59966589**, seed 42’de **0,837484379** OOF AUC ve Kaggle’da **0,83864** public AUC. Seed 7 tahmini eksik. | [Koşu metrikleri](artifacts/runs/public_m019_10_seed42/metrics.json) · [Gönderim CSV’si](artifacts/runs/public_m019_10_seed42/submission.csv) |

10 Aralık gece koşusunda 700 tur, 450 tura göre kayıtlı beş katta +0,000065979 ve seed 7'de +0,000052379 OOF ROC AUC kazandırdı. 700 turluk özel Kaggle notebook'u tamamlandı ve gönderim kimlikleri doğrulandı. [Gece çalışma kaydı](logs/overnight.md) · Kaggle v2 metrikleri (`artifacts/runs/kaggle_reference_v2/metrics.json`)

## Önceki karışımlar

14 Aralık karışımı, iki model tohumlu GenTF'yi %60 ve RealMLP içeren temel karışımı %40 normal sıra ağırlığıyla kullanıyor. Seed 42'de **0,837334403**, seed 7'de **0,837358181** OOF ROC AUC aldı. Gönderilmiş kontrole göre kazanç sırasıyla **+0,000242418** ve **+0,000260246**. Her iki bölünmenin beş katında iyileşti. Gönderilen CSV (`submissions/gentf_bag_60_realmlp_blend_40_rank_seed42.csv`) · Finalist karşılaştırması (`artifacts/runs/gentf_bag_seed42/finalists.json`)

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

### Eşli yığın ve yeni üyeler

Arşivdeki OOF tahminleriyle CPU ön ölçümü al. Kat dosyaları bu komutlarda salt okunur. GenTF, TabM ve CatBoost eğitimleri için ayrıca `torch`, `pytabkit==1.7.3` ve `catboost==1.2.10` kur.

```bash
python src/stack.py --mode screen --seed 42 --output-dir artifacts/runs/stack_screen_seed42
python src/stack.py --mode screen --seed 7 --output-dir artifacts/runs/stack_screen_seed7
```

Sonuç seçimi için `--mode strict` ve her üyenin `oof`, `test`, `calibration` yollarını belirten bir JSON liste kullan. Üye adı `name`, isteğe bağlı skor alanı `key` olarak verilir. Field-LLR denemesinde `key` değeri `field_llr` olur. Üye ekleme deneyinde `--control-run` ile aynı yöntemleri içeren eksiltme koşusunu göster. `calibration/foldN` çıktısını GenTF için `src/gentf.py --kind calibration`, tabular üyeler için `src/tabular_members.py --kind calibration` üretir. Birden fazla GenTF tohumu için izole çıktıları `src/gentf_experiment.py calibrate` ile birleştir.

```bash
python src/gentf_notebooks.py --colab-input-package artifacts/runs/s6e12-gentf-pilot-inputs.zip
python src/gentf_experiment.py --seed 42 pilot --fold 0 \
  --control artifacts/runs/gentf_pilot_control/fold0 \
  --masked artifacts/runs/gentf_pilot_masked/fold0 \
  --report artifacts/runs/gentf_pilot_fold0.json

python src/tabular_members.py --model tabm --device mps --seed 42 --fold 0 \
  --stop-after-epoch 1 --output-dir artifacts/runs/tabm_seed42_folds/fold0
```

GenTF GPU koşularını Colab’da çalıştır. Seed 42 maskeli GenTF ve denetimli model 23’ün beş katı tamamlandı. Model 23’ün katkısı +0,000020 eşiğinin altında kaldı. [Model 23 notebook’u](notebooks/colab/gentf_colab_seed42_model23_all_folds.ipynb)

Drive’daki `S6E12 GenTF Colab/Semi-supervised` klasöründe girdi ZIP’i, `notebooks/`, `runs/` ve `exports/` bulunur. Notebook girdi ZIP’ini ve kayıtlı katları hash ile doğrular, kat başına 20 epoch çalışır ve checkpoint’leri `runs/` altında tutar. Kesinti olursa aynı GPU türü ve çalışma zamanı sürümüyle notebook’u tekrar çalıştır. Tamamlanmış katları doğrulayıp atlar. Her kat biter bitmez sonuç ZIP’i `exports/` altında oluşur.

Sonuç ZIP’lerini açmadan yerelde `artifacts/runs/colab_inbox/` klasörüne koy. Drive kat ZIP’lerini tek bir dış ZIP içinde indirdiyse o dosyayı doğrudan `import-colab` komutuna ver. İçe aktarma, dosya hash’lerini ve OOF/test kimliklerini doğrular, mevcut kat dosyalarını korur.

```bash
python src/gentf_experiment.py --seed 42 import-colab \
  artifacts/runs/colab_inbox/seed42_supervised_model23_fold*.zip \
  --variant supervised --model-seed 23 --output-dir artifacts/runs/gentf_supervised_model23_seed42_folds
```

`src/gentf_experiment.py assemble` ve `src/tabular_members.py --kind assemble` beş katı birleştirir. Tam eğitim için `--kind full` kullan. `src/final_candidates.py` denetim kaydını ve iki bölünmenin çıktısını doğrulayıp yerel CSV’leri üretir. Yeni aday manifestinde `name`, `seed42`, `seed7` ve tam model dizinlerini içeren `full_models` alanları yer alır. [GPU bütçesi](logs/gpu_budget.md) · [Bağımsız sızıntı denetimi](logs/leak_audit.md)

### Büyük CatBoost Colab koşusu

Tek notebook, Drive’daki mevcut `S6E12 GenTF Colab/Semi-supervised/s6e12-gentf-pilot-inputs.zip` girdisini doğrular. Önce 300 ağaçla GPU süresini ölçer, kat 0’ı CPU karşılaştırması için 5.000 turla çalıştırır, ardından kat 1–4’ü iç katlarda tur seçerek eğitir. Checkpoint’ler ve kat ZIP’leri Drive’daki `S6E12 GenTF Colab/CatBoost GPU/<RUN_NAME>/` altında kalır. GPU belleğine göre eğitim ayarı değişirse yeni bir `RUN_NAME` kullan. [CatBoost Colab notebook’u](notebooks/colab/catboost_large_seed42_gpu_folds_1_to_4.ipynb)

Toplu ZIP’i yerelde içe aktar. CPU kat 0 tamamlanmışsa aynı kimliklerdeki GPU farkı `cpu_gpu_fold0.json` dosyasına yazılır.

```bash
python src/catboost_gpu.py import-colab artifacts/runs/colab_inbox/catboost_large_gpu_seed42_colab.zip
```

Colab L4’ün beş katı doğrulandı. Büyük CatBoost tek başına **0,836276044** OOF ROC AUC aldı. Mevcut CatBoost üyesi değiştirildiğinde en yüksek karışım kazancı **+0,000012864** ve **4/5** kat oldu. Artış **+0,000020** eşiğinin altında kaldı. [Deney sonuçları](logs/research.md#16-aralık-büyük-catboost-gpu-tam-oof)

### Kaggle takibi

Bu deney planı sırasında `local.kaggle.s6e12.watch` macOS görevini kapalı tut. Son tarama arşivi `logs/kaggle_watch/latest.md` altında.

## Sıralamayı nasıl takip edeceğiz?

9 Aralık 2026 kontrolünde public tablonun 10. satırı **0,83899** AUC idi. İlerlemeyi aynı tabloda ölçmek için ilk referans gönderimini kullan. Yerel OOF ile public skor farklı satırlarda hesaplanır. Final sırasını private tablo belirler. Yarışmada günde en fazla 5 gönderim ve en fazla 2 final seçimi var. [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) · [Yarışma kuralları](https://www.kaggle.com/competitions/playground-series-s6e12/rules)

Arşivden benzer yarışmaları ve kaynaklı önerileri getiren komut (`../playground_research/docs/USING_FROM_A_COMPETITION.md`)
