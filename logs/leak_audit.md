# S6E12 bağımsız etiket sızıntısı denetimi

Durum: PASS

14 Aralık 2026. Onay, incelenen eğitim ve `strict` OOF kodu ile mevcut iki yerel kontrol adayını kapsar. Tam ölçekli yeni yığın, yarı denetimli GenTF ve tam eğitim artefaktları bulunmadığı için bu koşuların çıktıları henüz doğrulanmadı.

## Dış doğrulama etiketlerinin akışı

- **Hedef kodlama.** `id` ve `attrition` özellik tablosundan çıkarılıyor. LightGBM'in dış eğitim kodları dört iç katta öğreniliyor. Dış doğrulama ve test kodlarının sayımları, hedef toplamları ve yumuşatma öncülleri dış eğitim etiketlerinden geliyor. Spline başlangıç skorunda aynı sınır uygulanıyor. Seed 42 ve 7'nin beş katının her birinde, hem normal koşu hem kalibrasyon ayrımı için dış etiketleri ters çevirdiğim 20 kontrolde kat üyeliği, GenTF maskesi ve hedef kodları aynen kaldı. [Veri ve kat sözleşmesi](../src/experiment.py) · [Hedef kodlama](../src/compare_pipelines.py) · [Tabular üyeler](../src/tabular_members.py)
- **Epoch ve tur seçimi.** Kod, GenTF'yi önceden sabitlenen son epoch'ta puanlıyor. Yarı denetimli sürüm dış doğrulama, kalibrasyon ve test özelliklerini maskeli örnek olarak kullanıyor. Gerçek hedef yalnız etiketli eğitim satırlarının koşul tokenına ve sınıf öncülüne giriyor. CatBoost büyük varyantı tur sayısını etiketli eğitim kısmındaki beş iç katta seçiyor. Diğer tabular üyelerde eğitim uzunluğu sabit. Gerçek veriden 500 eğitim ve 64 test satırıyla yaptığım dört eşli CPU mikro koşusunda dış etiketler değiştiğinde GenTF logitleri, olasılıkları ve alan katkıları bit düzeyinde aynı kaldı. [GenTF](../src/gentf.py) · [Tabular üyeler](../src/tabular_members.py)
- **Yığın ağırlıkları.** `strict` temel modelleri ilgili dış katın dışında kalan eğitim kısmında öğreniyor. Meta model, bu temel modellerin ayrı kalibrasyon bölümündeki tahminlerini ve etiketlerini kullanıyor. Rank dönüşümü, ölçekleme ve lojistik düzenlileştirme ya da sıra ağırlığı seçimi kalibrasyon içinde gerçekleşiyor. Dış etiket takası mikro koşularda lojistik ve sıra yığını ayarlarını ve tahminini değiştirmedi. Yanlış koşu türü ve yanlış eğitim etiketi hash'i taşıyan kalibrasyon dosyası reddedildi. [Yığın](../src/stack.py)
- **Ekranlama yığını.** `screen` modunda meta eğitim satırlarının temel tahminleri, puanlanan dış katın etiketleriyle eğitilmiş modellerden gelebiliyor. Sentetik 500 satırda dış etiketleri ters çevirdiğimde ham dış kat tahminleri aynı kaldı ve yığın olasılığındaki en büyük değişim **0,238387** oldu. Arşivdeki iki ekranlama koşusu finalist uygunluğu taşımıyor. [Yığın](../src/stack.py) · [Finalist seçimi](../src/final_candidates.py)
- **Global OOF sıraları.** Eski sabit karışımlar, bir dış katın skorunu diğer katların skorlarına göre sıralıyordu. Bu diğer skorlar dış katın etiketleriyle eğitilmiş modellerden geldiği için dolaylı bağımlılık oluşuyordu. Sentetik kontrolde aynı 100 ham dış skorun 99 global sırası değişirken kat içi sıraları aynı kaldı. Yeni finalist yolu iki kontrolü ham üyelerden kat içinde yeniden hesaplıyor. Arşiv AUC'leri tarihsel karşılaştırma olarak saklanıyor. [Eski karışım](../src/assemble_gentf.py) · [Kat içi kontroller](../src/baseline.py) · [Finalist seçimi](../src/final_candidates.py)

## Kat içi yeniden hesaplanan OOF

| Bölünme | Sabit %60/%40 | %10 ters sıralı GenTF | Fark | Kazanan kat |
|---|---:|---:|---:|---:|
| Seed 42 | 0,837339063 | 0,837393699 | +0,000054636 | 5/5 |
| Seed 7 | 0,837359088 | 0,837389057 | +0,000029968 | 5/5 |

İki bölünmede her temel üyenin 699.689 OOF kimliği, etiketi ve katı kayıtla eşleşti. İki arşiv test CSV'sinin 299.867 kimliği örnek gönderim sırasıyla birebir eşleşti ve tüm olasılıklar sonlu, [0, 1] aralığında. Test CSV'lerinde sıra dönüşümü test skorlarının kendi dağılımını kullanıyor.

| Test CSV | SHA-256 |
|---|---|
| Ters sıralı GenTF | `464c20f055e6d6625ff409d40d3d0c8ca345a58fa07fbedff6e30a81561b7502` |
| Sabit %60/%40 | `b9d93384c2686b4ae21fcda79fe90d6ad28889ad4c008eb13e66cbed4b4d4bb4` |

Pilot AUC'leri sonraki deneylerin seçimini etkiledi. Seed 42 ve 7 aynı yarışma satırlarının iki farklı kat ataması olduğundan bu skorlar aday seçimi için kullanılmış iç doğrulama ölçümleridir. Public OOF bankalarının eğitim zincirleri bu denetimin kapsamı dışındadır.
