# vLLM-GR araştırma notları · Decision Head Graph Replay

**CLEF Flash · Ascend 950DT · BF16 · Tek NPU**

CLEF Flash'ın karar katmanında aynı şekilli girdiler için graph replay kullanmak,
katman gecikmesini **%65,17–80,72** azalttı. İstek süresindeki kazanç daha küçük.
Dört soruluk tekrar deneyinde gecikme **83,27 ms'den 79,55 ms'ye** indi.
Aynı senaryonun ilk ölçümünde ise %2,88 gerileme gördük.
Bu nedenle genel kullanıma açmadan önce model ve trafik bazında doğrulama gerekiyor.

[Taslak PR #26636](https://github.com/vllm-project/vllm-ascend/pull/26636) ·
[Taslak PR kodu](https://github.com/tgrhn/vllm-ascend/tree/b7ab656d8874a08c4d39d8fe3f11ec594125b07c) ·
[Fork ana sayfası](README.md)

Bu çalışma vLLM-Ascend'in pooling yolundaki `JointSchemaHead` üzerine.
Ölçümler CLEF Flash'a ait. OneRec ve diğer vLLM-GR öneri modellerine genellenemez.

## Nasıl çalışıyor?

Ana modelin grafiği dışında çalışan karar katmanı, aynı girdi şekli beşinci kez
görüldüğünde ayrı bir grafik kaydediyor. Sonraki çağrılarda güncel gizli durumlar,
sözcük temsilleri ve şema tensörleri sabit tamponlara kopyalanıyor. İlk replay
sonucu eager ile birebir eşleşirse grafik tekrar kullanılıyor. Her katman en fazla
dört şekli saklıyor. Testte beşinci şekil eager yolunda kaldı.

## Ascend 950DT ölçümleri

### Karar katmanı

Gerçek CLEF ağırlıkları ve sentetik girdilerle her şekil için 10 tur ölçüldü.
Her turda iki yolun sırası değiştirildi ve 25 çağrı cihaz senkronizasyonuyla
zamanlandı. Tablo çağrı başına medyan süreyi gösteriyor.

| Girdi uzunluğu | Soru | Seçenek / soru | Eager (µs) | Replay (µs) | Gecikme azalması |
|---:|---:|---:|---:|---:|---:|
| 227 | 2 | 2 | 3.070,87 | 677,69 | %77,93 |
| 512 | 4 | 3 | 3.939,71 | 759,57 | %80,72 |
| 1.024 | 8 | 4 | 3.472,96 | 874,33 | %74,82 |
| 2.048 | 16 | 4 | 3.096,14 | 1.078,50 | %65,17 |

### Uçtan uca API gecikmesi

Ölçüm, vLLM 0.34.0'a uyarlanan prototiple `/v1/systemone` üzerinden yapıldı.
Her senaryoda aynı süreçte iki yol dönüşümlü çalıştı. Her yol için 6 turda
16'şar istek gönderildi. Süreler ısınma sonrası tur medyanlarının medyanı.
Grafiğin ilk kayıt maliyeti hariç. Eksi değer yavaşlama anlamına geliyor.

| Soru | Eşzamanlı istek | Eager (ms) | Replay (ms) | Gecikme azalması |
|---:|---:|---:|---:|---:|
| 2 | 1 | 80,64 | 77,02 | %4,49 |
| 4 | 1 | 80,92 | 83,24 | −%2,88 |
| 8 | 1 | 164,57 | 161,27 | %2,01 |
| 2 | 4 | 190,36 | 187,17 | %1,67 |
| 2 | 8 | 320,72 | 317,06 | %1,14 |
| 4 (ayrı tekrar) | 1 | 83,27 | 79,55 | %4,46 |

Ayrı tekrarda replay 20 eşleştirilmiş turun 19'unda daha hızlıydı.
Karar katmanı toplam istek süresinin yalnızca bir bölümünü oluşturuyor.

## Doğruluk ve testler

- **1.728/1.728** kararda en yüksek olasılıklı seçenek aynı kaldı.
- **474/480** API yanıtı birebir eşleşti. Eşzamanlılık 8 iken altı yanıtta
  olasılıklar değişti. En büyük mutlak fark 0,000284 oldu. İki eager koşusu
  arasındaki fark da 0,000223'e çıktı. Replay'in katkısı kesin olarak ayrıştırılamadı.
- Eager'a dönen şekiller dahil **32/32** ek istek ve **100/100** izole
  katman karşılaştırması birebir eşleşti.

İlk CPU koşularında HDK, eksik çalışma zamanı kütüphanesi ve paylaşılan port
sorunları temiz `main` üzerinde de görüldü. Ayrı ağ alanlarında tekrarlanan
yerel testlerin sonuçları aşağıda. Referans commit `fdc6fdf5`.

| vLLM | Temiz main geçen | Prototip geçen | Başarısız (iki tarafta) | Atlanan / beklenen hata (taraf başına) |
|---|---:|---:|---:|---:|
| 0.35.0 | 28.360 | 28.363 | 0 | 78 / 1 |
| `ebf0f0c` | 28.413 | 28.416 | 0 | 42 / 1 |

Değişen dosyalarda Ruff, biçimlendirme ve mypy geçti. Depo genelindeki
**14 mypy hatası** temiz main ile aynıydı. Yerel tam pre-commit çalışması
hook kurulumu aşamasında durdu. Bu tablo yalnızca yerel testleri kapsıyor.

## Kapsam ve sonraki adımlar

- Sadece tek rank, graph açık, LoRA kapalı CLEF Flash ölçüldü. CLEF Omni aynı
  sınıfı kullanıyor ancak doğrulanmadı. D3 ve sonraki token üzerinden karar veren
  modeller kapsam dışında.
- Basit doğrusal katmanda replay **yaklaşık 7 kat daha yavaştı**.
  Batch 1/8/32 için eager 9,19–9,47 µs, replay 65,49–66,67 µs sürdü.
  Bu yüzden optimizasyonu bütün karar katmanlarına uygulamıyoruz.
- Öncelik, güncel vLLM revizyonunda NPU regresyon testi ve uçtan uca tekrar.
  Ardından ilk kayıt süresi, ek HBM kullanımı, ağırlık yenileme, stream ömrü
  ve kayıt hatasında güvenli eager dönüşü doğrulanmalı.
