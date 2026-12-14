# S6E12 ajan planı

Amaç, çalışan ayrılma olasılığı için yerel ROC AUC'yi güvenilir biçimde artırmak ve Kaggle'da ilk 10'u hedeflemek. Yarışma yapısı ve çalıştırma komutları [README.md](README.md) içinde.

## Görevler

| Ajan | Sorumluluk | Teslim |
|---|---|---|
| Koordinatör | Deney sırası, ortak eğitim kodu, çalıştırma ve sonuç seçimi | `src/` ve koşu başına `artifacts/runs/` |
| Kaggle takipçisi | Discussion ve Code'daki yeni veya güncellenen adayları, yöntem ve kaynak bağlantısıyla derle | `logs/kaggle_watch/latest.md` |
| Notebook | Ortak Python giriş noktasını Kaggle ve Colab'a taşı. GPU deneyleri gerektiğinde aynı katları ve çıktı sözleşmesini kullan | `notebooks/reference.ipynb` |
| Açık kaynak | Özgün İK verisini, GitHub ve yazıları, komşu `../playground_research` arşivini incele. Her bulguyu tek bir ölçülebilir deneye bağla | [Araştırma notları](logs/research.md) |
| Doğrulama | `id` eşleşmesini, kat içi kodlamayı, OOF kapsamını ve CSV'yi bağımsız kontrol et | Koşunun `metrics.json` dosyası ve inceleme sonucu |

Koordinatör her alt ajana ayrı dosya veya inceleme alanı verir. Bağımsız işleri paralel yürüt. Bulguları mevcut notta birleştir, her öneri için yeni dosya açma. Elle çalışan alt ajanları yalnız ilgili iş olduğunda başlat. Arka plan taramasını yerel takvim yürütür.

## Deney sırası

1. **Referans.** `src/train_reference.py` ile kayıtlı katlardan 15 yapraklı LightGBM ve tam değer/kategori hedef kodlamasını 450 turda üret. Tekrar üretim ölçütü, arşivdeki **0,835673609** OOF ROC AUC ve satır bazlı OOF tahminleri. Gönderim için örnek dosyanın `id` sırasını ve 299.867 olasılığı kontrol et.
2. **Özgün veri.** 5.000 kaynak satırından yumuşatılmış değer/kategori oranlarını çıkar ve destek sayısını izle. Kullanımdan önce yarışma satırlarıyla birebir eşleşmeyi kontrol et. Yalnız bu özellik paketini açıp kapatarak karşılaştır.
3. **Model çeşitliliği.** Ham kategorilerle CatBoost derinlik 5 ve 7. Referansla %25 ve %50 karışımları aynı OOF satırlarında ölç. Katkı belirsiz kalırsa araştırma notundaki XGBoost adayını değerlendir.
4. **LightGBM.** Tek koşuda 300, 450 ve 700 turu kıyasla. Sonra kazanan turun çevresinde yaprak başına asgari örnek sayısını değiştir. İzole edilen her değişiklik için birleşik AUC ve beş ayrı farkı sakla.
5. **Final.** En güçlü tek modelin ve katkı veren karışımın ayarlarını sabitle. İkinci stratified bölünmede doğrula. Kaggle'a yükleme ve final seçimini kullanıcının açık talebiyle yap.

## Ortak çalışma kuralları

- Katları `artifacts/folds/stratified5_seed42.csv` dosyasından `id` ile birleştir. `id` model girdisi değildir. Dış eğitim satırlarında dört iç kat kullan. Dış doğrulama ve test kodlarını ilgili dış eğitim etiketleriyle öğren.
- Her deney için ayrı çıktı dizini kullan. OOF ve test tahminlerini `id` ile sakla. Deney kaydında ayarlar, paket sürümleri, veri ve kat kimliği, kat bazında AUC ve referansa fark bulunsun.
- Dış kaynak iddialarını yerel OOF sonuçlarından ayır. Public skor ve sıra varsa tarihiyle kaydet. Yeni deneyi önceliklendirmeden önce takip raporunu ve arşiv kullanım kılavuzunu (`../playground_research/docs/USING_FROM_A_COMPETITION.md`) kontrol et.
