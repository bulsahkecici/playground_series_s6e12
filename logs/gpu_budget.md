# S6E12 GPU bütçesi

| Tarih | Koşu | Sağlayıcı | Ölçülen ilk epoch | Eğitim tahmini | Durum |
|---|---|---|---:|---:|---|
| 14 Aralık | GenTF seed 42, kat 0, denetimli | Colab T4 | 120,68 sn | 40 dk 14 sn, 20 epoch | Drive checkpoint’i doğrulandı. |
| 14 Aralık | GenTF seed 42, kat 0, maskeli | Colab T4 | 238,71 sn | 79 dk 34 sn, 20 epoch | 559.751 etiketli ve 439.805 maskeli eğitim satırı. Drive checkpoint’i doğrulandı. |
| 14 Aralık | TabM seed 42, kat 0, model tohumu 31 | Yerel MPS | 6,70 sn | 201 sn, üç tohum ve 30 epoch | İlk epoch checkpoint’i doğrulandı. |

Colab kaynak paneli 14 Aralık 19.54 İstanbul saati civarında **990,9 birim** ve bağlı T4 için saat başına yaklaşık **1,32 birim** gösterdi. İki kolun toplam eğitim tahmini **119 dk 48 sn**, yaklaşık **2,64 birim**. L4 bulunamadığı için iki kol aynı T4 üzerinde çalışıyor. Her iki koşu ilk epoch checkpoint’inden 20 epoch’a devam edecek şekilde başlatıldı. Kaggle haftalık GPU kotası henüz doğrulanmadı. Süre tahmini ilk epoch’un sabit epoch sayısıyla çarpımıdır. Çıkarım, veri aktarımı ve checkpoint yazımı ayrıca ölçülür.

Kota sırası seed 42 tam GenTF, seed 7 doğrulaması, ek GenTF tohumları, tam eğitim ve TabM. CPU CatBoost dış eğitimindeki ilk iç kat ayrıca çalıştırılıyor.

Yerel pil %24’e düştüğünde büyük CatBoost’un ilk iç katı snapshot korunarak duraklatıldı. TabM seed 7 MPS doğrulamasına öncelik verildi. CatBoost için bu aşamada OOF ölçümü oluşmadı.

14 Aralık 20.22 İstanbul saati checkpoint’i bağımsız olarak açıldı. Denetimli GenTF kolunda tamamlanan **9 epoch**, seed 42, kat 0 ve model tohumu 21 doğrulandı.

15 Aralık’ta Colab pilotunun iki kolu ve test tahminleri Drive’dan doğrulandı. Denetimli eğitim 2.636,8 sn, maskeli eğitim 4.746,4 sn sürdü. Her kolda doğrulama yaklaşık 710 sn, test çıkarımı yaklaşık 762 sn sürdü. İkinci pilot için bu süreler toplam GPU bütçesine dahil edilecek.

15 Aralık’ta Kaggle hesabında **27,19 saat** GPU kotası doğrulandı. Özel kat veri setinden iki CSV tekrar indirilip yerel dosyalarla byte düzeyinde karşılaştırıldı. Seed 42 kat 2 için denetimli ve maskeli GenTF’nin birer epoch’luk süre ölçümü T4 kuyruğuna alındı ve `RUNNING` durumu görüldü. [Kaggle kat 2 süre ölçümü](https://www.kaggle.com/code/bulsahkecici/s6e12-gentf-masked-fold-2-timing)

Kat 2’nin Kaggle T4 süre ölçümü tamamlandı. Denetimli epoch **118,22 sn**, maskeli epoch **218,37 sn**. Her iki checkpoint açılarak seed, kat, model tohumu, veri ve kod hash’leri doğrulandı. Kalan eğitim ve iki kolun çıkarımı için tahmin **2,59 saat**. Haftalık kalan kota ölçümden sonra **27,08 saat**. İki kolu 20 epoch’a taşıyan özel devam koşusu, ilk notebook’un checkpoint çıktısını girdi olarak alıyor. [Kaggle kat 2 devam koşusu](https://www.kaggle.com/code/bulsahkecici/s6e12-gentf-masked-fold-2)

Kat 2’nin tam Kaggle çıktıları 15 Aralık’ta doğrulandı. Maskeli kolun eğitim ve çıkarımı **1,57 saat**, denetimli kolunki **1,03 saat** sürdü. Kalan üç maskeli kat için yaklaşık **4,70 GPU saati** ayrıldı. Kullanılabilir kota **24,55 saat**. Kat 1 ve 3 yürütmeye alındı. Kaggle en fazla iki batch GPU oturumuna izin verdiği için kat 4 hazır bekliyor. [Kat 1](https://www.kaggle.com/code/bulsahkecici/s6e12-gentf-masked-seed-42-model-21-fold-1) · [Kat 3](https://www.kaggle.com/code/bulsahkecici/s6e12-gentf-masked-seed-42-model-21-fold-3)

15 Aralık’ta kullanıcı GPU iş akışını Colab’a taşıdı. Kaggle kat 1 ve 3 oturumlarının iptali doğrulandı. Kat 4 Kaggle’da başlatılmadı. Kat 0 ve 2’nin tamamlanmış pilot çıktıları yerel bankada duruyor. Seed 42, model tohumu 21 için kat 1, 3 ve 4 notebook’ları Drive’a yüklendi. Kullanıcı notebook’ları Colab’da çalıştıracak ve `exports/` altındaki sonuç ZIP’lerini yerel `artifacts/runs/colab_inbox/` klasörüne koyacak. [Colab çalışma klasörü](https://drive.google.com/drive/folders/1ujCAD7RPDsm19BixfGdr7fyN6VF_rWDY)

16 Aralık CatBoost kat 0’ın 5.000 ağaçlık dış eğitimi Mac CPU’da **51 dk 06 sn**, Colab L4’te **5 dk 30 sn** sürdü. Kat 1’in ilk 10.000 ağaçlık iç eğitimi **9 dk 53 sn** sürdü. Toplu ZIP’teki beş GPU katı içe aktarıldı. Kat 0’da aynı doğrulama kimlikleriyle yeniden hesaplanan AUC, CPU’da **0,836476287**, GPU’da **0,836533720**. Eşli fark **+0,000057434**. [İçe aktarma sonrası ölçüm](../artifacts/runs/catboost_large_gpu_seed42_folds/cpu_gpu_fold0.json)
