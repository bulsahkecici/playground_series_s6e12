# 10 Aralık gece çalışması

Kaggle taraması İstanbul saatiyle 03.00, 06.00, 10.00, 14.00, 19.00 ve 23.00. Bu geceki özel notebook kontrolleri 07.15'e kadar planlandı. Beş dakikalık yerel toplayıcı Mac oturumu açıkken durum, hata günlükleri ve tamamlanan deneylerin karşılaştırmalarını kaydeder. Toplayıcı durumu (`artifacts/overnight/2026-12-10/status.json`)

03.00 ve 06.00 taramaları başarılı. Yerel toplayıcı GPU ve CPU sonuçlarını arşivledi ve 07.15'te kapandı. Alt ajanlar kullanım sınırına ulaştı. 10.00 taramasındaki CLI erişim hatası 10.09 tekrarında düzeldi. 03.00 (`artifacts/overnight/2026-12-10/discussion-code_03h.md`) · 06.00 (`artifacts/overnight/2026-12-10/discussion-code_06h.md`) · Kapanış (`artifacts/overnight/2026-12-10/closed.json`)

## Sabah değerlendirmesi

- **En iyi tek model** dört yapraklı spline + LightGBM, 3.000 turda **0,836168163** OOF ROC AUC. Dört yapraklı koşu seed 42'de ölçüldü. Metrikler (`artifacts/runs/lgb_spline_leaves4_extended/metrics.json`)
- **En iyi karışım** dört yapraklı 3.600 turluk spline + LightGBM %75 ve derinlik 7 CatBoost %25. Seed 42'de **0,836351066** OOF ROC AUC, kendi LightGBM üyesine +0,000208851, 5/5 kat. CSV'nin 299.867 kimliği ve olasılık aralığı kontrol edildi. Aday CSV (`submissions/lgb_spline4_cat7_blend_seed42.csv`) · [İkinci bölünme](#10-aralık-gönderimi-ve-ikinci-bölünme)

## Yerel deneyler

| Deney | OOF ROC AUC | Eşli fark | Yükselen kat |
|---|---:|---:|---:|
| 450 tur, seed 42 | 0,835673609 | | |
| 700 tur, seed 42 | 0,835739588 | +0,000065979 | 4/5 |
| 450 tur, seed 7 | 0,835699922 | | |
| 700 tur, seed 7 | 0,835752301 | +0,000052379 | 4/5 |
| 700 tur ve en az 300 yaprak satırı, seed 42 | 0,835738905 | +0,000065296 | 4/5 |
| Özgün veri hedef oranları, seed 42 | 0,835638450 | −0,000035158 | 1/5 |
| Work mode × commute minutes hedef kodlama, seed 42 | 0,835676716 | +0,000003108 | 4/5 |

Her fark aynı seed ile 450 turluk referansa göre. Seed 42'deki 700 tur koşusu, 450 turluk kontrolün her satırını aynı modelden yeniden üretti. Seed 7'de 700 turun katkısı tekrarlandı. Asgari 300 yaprak satırı aynı turda 100'e göre 0,000000683 geride kaldı. Özgün veri ve ulaşım etkileşimi ayrı deney olarak kaldı. Seed 42 (`artifacts/runs/lgb_rounds/metrics.json`) · Seed 7 (`artifacts/runs/lgb_rounds_seed7/metrics.json`) · [Arşiv araştırması](research.md)

850 ve 1.000 tur, 700 turun sırasıyla 0,000028619 ve 0,000084402 gerisinde kaldı. Her iki aday da beş katın tamamında düştü. Sabit OOF tahminleri üzerinden 700 turun 450'ye AUC farkı için eşli %95 aralık seed 42'de [0,000021084, 0,000110875], seed 7'de [0,000007157, 0,000097602]. Uzun tur karşılaştırması (`artifacts/runs/lgb_rounds_extended/metrics.json`)

Performans notunu maaş artışı ve terfi aralığıyla eşleştiren iki hedef kodlaması birlikte 700 turluk modelde 0,835699037 aldı. Aynı koşuldaki düz hedef kodlamaya fark −0,000040551. Çift kodlama deney metrikleri (`artifacts/runs/lgb_performance_pair_te/metrics.json`)

## Kaggle koşuları

- **CPU LightGBM v1** 0,835673609 OOF AUC ile tamamlandı. Veri ve kat hash'leri doğrulandı, 299.867 olasılık örnek gönderim kimlikleriyle eşleşti. [Kaggle notebook](https://www.kaggle.com/code/bulsahkecici/s6e12-reference-reproduction) · Yerel v1 çıktı arşivi (`artifacts/runs/kaggle_reference_v1/metrics.json`)
- **CPU LightGBM v2** 700 turda 0,835739588 OOF AUC ile tamamlandı. 450 turdaki OOF referansla aynı ve 700 turdaki 299.867 olasılık doğrulandı. [Kaggle notebook](https://www.kaggle.com/code/bulsahkecici/s6e12-reference-reproduction) · Yerel v2 çıktı arşivi (`artifacts/runs/kaggle_reference_v2/metrics.json`)
- **GPU GPT-2 Storyteller** 80.000 eğitim satırı, bir epoch ve 16.000 doğrulama kimliğiyle tamamlandı. Tek başına **0,835873832** AUC. %10 rank-logit karışım, aynı kimliklerde 7 yapraklı Kaggle spline v2'ye +0,000182447 ve en güçlü CatBoost karışımına +0,000017278 ekledi. %25 GPT-2, en güçlü karışımı 0,000291241 düşürdü. Alan başına tek token kullanan pilot notebook yerelde hazırlandı, Kaggle koşusu bekliyor. [Kaggle pilotu](https://www.kaggle.com/code/bulsahkecici/s6e12-gpt2-storyteller-pilot) · Eşli karşılaştırma (`artifacts/overnight/2026-12-10/gpt2_pilot/updated_comparison.json`) · [S6E11 deney kaydı](../../playground-series-s6e11/NOTLAR.md)
- **CPU CatBoost** iki derinlikte 650 tur tamamladı. Derinlik 5 için OOF AUC 0,835635342, derinlik 7 için 0,835597649. Derinlik 7, LightGBM karışımlarına katkı verdi. [Kaggle notebook](https://www.kaggle.com/code/bulsahkecici/s6e12-catboost-depth5-vs-depth7) · Eşli karşılaştırmalar (`artifacts/overnight/2026-12-10/catboost/paired_comparison.json`)
- **CPU spline başlangıç skoru** 700 turda 0,835823836 OOF AUC aldı. Aynı 700 turluk düz modele fark +0,000084248 ve 5/5 kat. Seed 7 yerel tekrarı 0,835842644, fark +0,000090343 ve 3/5 kat. Kaggle 299.867 olasılık ile beş LightGBM ve spline model çiftini doğruladı. [Kaggle notebook](https://www.kaggle.com/code/bulsahkecici/s6e12-spline-offset-ablation) · Kaggle metrikleri (`artifacts/runs/kaggle_spline_offset/metrics.json`) · Seed 7 metrikleri (`artifacts/runs/lgb_spline_seed7/metrics.json`)
- **Spline v2** için 7 yaprak ve 1.350 tur seçildi. Seed 42'de 0,835992553 ve 15 yapraklı spline modeline +0,000168717, seed 7'de 0,836010495 ve +0,000167850. İki bölünmede de 5/5 kat arttı. Özel Kaggle v2 **0,835996449** ile tamamlandı. Yerel ve Kaggle paket sürümleri ve bazı olasılıklar farklıydı, veri ve kat hash'leri aynıydı. 299.867 olasılık doğrulandı. Kaggle v2 metrikleri (`artifacts/runs/kaggle_spline_offset_v2/metrics.json`) · Seed 42 metrikleri (`artifacts/runs/lgb_spline_leaves7_extended/metrics.json`) · Seed 7 metrikleri (`artifacts/runs/lgb_spline_leaves7_seed7/metrics.json`)

## 10 Aralık gönderimi ve ikinci bölünme

Seed 42 karışımı Kaggle gönderimi **59640960** olarak **0,83770** public ROC AUC aldı. İstanbul saatiyle 10.23'teki tablo 600 / 1.314 sırayı ve 10. sıra için 0,83901 AUC gösterdi. Gönderim CSV'si (`submissions/lgb_spline4_cat7_blend_seed42.csv`) · [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

| Aday | Seed 42 OOF ROC AUC | Seed 7 OOF ROC AUC |
|---|---:|---:|
| Spline + LightGBM, 4 yaprak, 3.000 tur | 0,836168163 | 0,836165608 |
| Spline + LightGBM, 4 yaprak, 3.600 tur | 0,836142215 | 0,836160371 |
| CatBoost, derinlik 7, 650 tur | 0,835597649 | 0,835655163 |
| **Sabit %75 LightGBM (3.600 tur) + %25 CatBoost** | **0,836351066** | **0,836371395** |

Karışım, her bölünmede 3.000 turluk tek modeli 5/5 katta geçti. OOF kazancı seed 42'de **+0,000182903**, seed 7'de **+0,000205787** oldu. Bu yüzden ilk gönderilen karışım ana aday olarak seçildi. İkinci bölünmede 699.689 OOF kimliği ve 299.867 test kimliği doğrulandı. Seçim ve kat karşılaştırmaları (`artifacts/runs/lgb_spline4_cat7_blend_seed7/metrics.json`) · Seed 7 doğrulama CSV'si (`artifacts/runs/lgb_spline4_cat7_blend_seed7/submission.csv`)
