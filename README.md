#  Ames Iowa House Price Prediction

> Kaggle "Intro to Machine Learning" kursu kapsamında, konut özelliklerini kullanarak ev satış fiyatlarını tahmin eden uçtan uca bir makine öğrenmesi projesi.

---

## Proje Hakkında
Bu proje, Ames (Iowa) bölgesindeki evlerin özelliklerini (arsa alanı, yapım yılı, oda sayısı vb.) analiz ederek piyasa değerlerini (`SalePrice`) tahmin etmek amacıyla geliştirilmiştir. Süreç boyunca veri ön işleme, model doğrulama (validation) ve test verisi üzerinden tahmin üretme adımları uygulanmıştır.

##  Kullanılan Teknolojiler ve Kütüphaneler
* **Python**
* **Pandas** (Veri manipülasyonu ve analizi)
* **Scikit-Learn** (Model eğitimi ve performans değerlendirmesi)
* **Random Forest Regressor** (Makine öğrenmesi algoritması)

##  Kullanılan Özellikler (Features)
Modelin tahmin yaparken baz aldığı temel değişkenler:
* `LotArea`: Arsa alanı (fit kare cinsinden)
* `YearBuilt`: Binanın inşa edildiği yıl
* `1stFlrSF`: 1. Kat alanı
* `2ndFlrSF`: 2. Kat alanı
* `FullBath`: Tam banyo sayısı
* `BedroomAbvGr`: Zeminin üstündeki yatak odası sayısı
* `TotRmsAbvGrd`: Toplam oda sayısı (banyo hariç)

##  Model Performansı
* **Algoritma:** Random Forest Regressor (`random_state=1`)
* **Değerlendirme Metriği:** Ortalama Mutlak Hata (MAE - Mean Absolute Error)
* **Validation MAE Skoru:** **21,857**

---

##  Projeyi Kendi Bilgisayarınızda Çalıştırma

1. Projeyi klonlayın:
   ```bash
   git clone [https://github.com/ceydailbilgi/iowa-house-prices.git](https://github.com/ceydailbilgi/iowa-house-prices.git)