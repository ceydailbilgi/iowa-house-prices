import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

print("1. Veriler yükleniyor...")
# Veri yolları (dosyalarla aynı klasörde olduğunu varsayıyoruz)
train_file_path = 'train.csv'
test_file_path = 'test.csv'

home_data = pd.read_csv(train_file_path)
test_data = pd.read_csv(test_file_path)

# Hedef değişken ve özellikler (features)
y = home_data.SalePrice
features = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF', 'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']

X = home_data[features]
test_X = test_data[features]

print("2. Model doğrulaması (Validation) yapılıyor...")
# Veriyi eğitim ve doğrulama olarak ayır
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

# Random Forest modelini kur ve eğit
rf_model = RandomForestRegressor(random_state=1)
rf_model.fit(train_X, train_y)

# Doğrulama verisiyle MAE (hata payı) hesapla
rf_val_predictions = rf_model.predict(val_X)
rf_val_mae = mean_absolute_error(rf_val_predictions, val_y)
print(f"Validation MAE for Random Forest Model: {rf_val_mae:,.0f}")

print("3. Tüm veri ile model eğitiliyor ve test verisi tahmin ediliyor...")
# Tüm veriyle modeli yeniden eğit (Kaggle'a göndereceğimiz final tahmin için)
rf_model_on_full_data = RandomForestRegressor(random_state=1)
rf_model_on_full_data.fit(X, y)

# Test verisi üzerinden tahmin yap
test_preds = rf_model_on_full_data.predict(test_X)

print("4. submission.csv dosyası oluşturuluyor...")
# Sonucu CSV dosyası olarak kaydet
output = pd.DataFrame({'Id': test_data.Id, 'SalePrice': test_preds})
output.to_csv('submission.csv', index=False)
print("İşlem tamam! 'submission.csv' dosyası başarıyla oluşturuldu.")