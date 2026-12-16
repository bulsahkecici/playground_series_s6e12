# Kaggle S6E12 takip özeti

Son kontrol 16.12.2026 15.51 (Türkiye saati).

- Code’da 60 güncel ve 60 yüksek skorlu liste kaydı tarandı. Listeler örtüşebilir. Seçilen 18 notebook’un çıktı envanteri ve 20 güncel Discussion kaydı incelendi.
- S6E12 veri setlerinde 19 doğrudan eşleşme bulundu. OOF ile test tahminini birlikte yayımlayan dört banka için kaynak sözleşmeleri ve seçili tahmin kolonları incelendi.

## Public tahminler

- **GIRAFFE HybGen 1M Field-LLR.** 15 Aralık güncellemesi ham OOF/test logitlerini içeriyor. Yazar seed 42’nin beş katını ve CSV sıra sözleşmesini bildiriyor. %10 sabit katkı yerel 59965903 kontrolünde **+0,000041263** ve **5/5** kat verdi. [GIRAFFE bankası](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank)
- **Dimitrios.** 15 Aralık güncellemesinde 26 ham üye, kat vektörü ve OOF/test parquet çifti var. Yerel kontrolde %10 ters sıralı GenTF `m019` **+0,000069032**, hibrit `m038` **+0,000060319** verdi. İkisi de **5/5** kat kazandı. `m038`, 8 saf olasılık epoch’u ve 2 BCE ekli epoch ile eğitilmiş. Checkpoint ortalamasının dış etiketlerden bağımsızlığı ayrıca doğrulanmalı. [26 model notebook’u](https://www.kaggle.com/code/dimitriostsiakoulias/s6e12-attrition-26-model-oof-bank-and-stack) · [Tahmin bankası](https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e12-attrition-oof-test-predictions)
- **Subodh ve Georgy.** 16 Aralık güncellemelerinde OOF/test kolonları ve üye manifestleri var. Subodh’un 18 üyeli bankasında 5/10 kat ve birden çok bölünme kullanılıyor. Georgy’nin 55 üyeli bankasında sabit tur ve puanlanan katta durdurma kolları etiketli. [Subodh](https://www.kaggle.com/datasets/subodhdahal/s6e12-oof-18-models) · [Georgy](https://www.kaggle.com/datasets/georgymamarin/s6e12-oof-test-predictions-16-models-one-split)
- **Simar ve Yekenot.** Üye OOF/test dosyaları listeleniyor. Simar’ın boosted kolları puanlanan katta tur seçiyor. Yekenot dış doğrulama etiketlerini RealMLP’ye veriyor ve en iyi epoch seçimini açık bırakıyor. [Simar](https://www.kaggle.com/code/simarbirsinghsandhu/s6e12-generator-a-tighter-glm-penalty) · [Yekenot](https://www.kaggle.com/code/yekenot/ps-s6-e12-realmlp-pytabkit)
- **Public 0,83907 zinciri.** Kalidenaiarys ve Busyaprime GoodPJW Part 4 V24 çıktısını paylaşıyor. Busyaprime ayrıca 41 olası 10 kat OOF kolu raporluyor. Denpugovkin’in kontratı, Davut ve Part 4 üzerine kurulan meta tahminlerin eğitim kapsamına ilişkin sınırlamaları belgeliyor. [GoodPJW V24](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83907) · [Kat denetimi](https://www.kaggle.com/code/busyaprime/lb-0-83907-41-ten-fold-oofs-inflate-your-cv) · [Meta tahmin kontratı](https://www.kaggle.com/code/denpugovkin/attrition-which-of-three-updates-survives-oof)

[Yerel eşli ölçümler ve doğrulama kapsamı](../research.md#16-aralık-public-artefakt-taraması)
