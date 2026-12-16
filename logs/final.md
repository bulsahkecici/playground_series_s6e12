# S6E12 final adayları

16 Aralık 2026 itibarıyla en yüksek public skor **0,83864**. Final gönderimlerinin seçimi açık kullanıcı talebiyle yapılır.

## Son Kaggle gönderimleri

| Gönderim | Karışım | Seed 42 OOF ROC AUC | Public ROC AUC | Public sıralama anlık kaydı |
|---|---|---:|---:|---|
| **59966589** | %90 `59965903` + %10 Dimitrios `m019` | **0,837484379** | **0,83864** | 16 Aralık 15.56 · 585 / 1.933 |
| **59965903** | %85 ters sıralı GenTF kontrolü + %15 altı yerel üye | 0,837415348 | 0,83858 | 16 Aralık 15.34 · 609 / 1.933 |
| **59869824** | Ters sıralı GenTF kontrolü | 0,837393699 | 0,83857 | 14 Aralık 16.37 · 548 / 1.739 |

`59966589` ve `59965903` için tam seed 7 OOF çıktısı eksik. İki CSV’nin 299.867 test kimliği ve örnek gönderim sırası doğrulandı. Tablodaki sıralamalar İstanbul saatine göre kaydedildi. Son anlık kayıtta ilk 10 eşiği **0,83914**. [Kaggle gönderimleri](https://www.kaggle.com/competitions/playground-series-s6e12/submissions) · [Public sıralama](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard)

- **59966589** [Gönderim CSV’si](../artifacts/runs/public_m019_10_seed42/submission.csv) · [OOF, ağırlık ve kaynak hash’leri](../artifacts/runs/public_m019_10_seed42/metrics.json)
- **59965903** [Gönderim CSV’si](../artifacts/runs/artifact_blend_20261216/diverse_15/submission.csv) · [OOF ve ağırlıklar](../artifacts/runs/artifact_blend_20261216/diverse_15/metrics.json)

[Yerel deneyler ve public artefakt taraması](research.md#16-aralık-büyük-catboost-gpu-tam-oof)

## İki bölünmede doğrulanan yerel kontroller

### Aday 1 — Ters sıralı GenTF kontrolü

Seed 42 OOF **0.837393699**, seed 7 OOF **0.837389057**.
Arşivdeki kontrol adayı.

Ağırlıklar

- %60/%40 ana aday 0.900000
- ters sıralı GenTF 0.100000

CSV SHA-256 `464c20f055e6d6625ff409d40d3d0c8ca345a58fa07fbedff6e30a81561b7502`.
Yerel dosya `artifacts/runs/final_fallback_verified/candidate1/submission.csv`.


### Aday 2 — Sabit %60/%40

Seed 42 OOF **0.837339063**, seed 7 OOF **0.837359088**.
Arşivdeki kontrol adayı.

Ağırlıklar

- iki tohumlu GenTF 0.600000
- temel karışım 0.400000

CSV SHA-256 `b9d93384c2686b4ae21fcda79fe90d6ad28889ad4c008eb13e66cbed4b4d4bb4`.
Yerel dosya `artifacts/runs/final_fallback_verified/candidate2/submission.csv`.
