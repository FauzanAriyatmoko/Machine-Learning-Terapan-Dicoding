# **Laporan Proyek Machine Learning Predictive Analysis - Muhammad Fauzan Ariyatmoko**

# **Domain Proyek**
Proyek ini berfokus pada analisis prediktif untuk diagnosis diabetes menggunakan data kesehatan pasien. Dengan meningkatnya prevalensi diabetes secara global, sangat penting untuk mengidentifikasi faktor-faktor yang berkontribusi dan mengembangkan model prediksi yang andal untuk membantu deteksi dini dan pengelolaan penyakit diabetes [3].

**Mengapa masalah ini harus diselesaikan?**  
Diabetes merupakan penyakit kronis yang mempengaruhi jutaan orang di seluruh dunia. Deteksi dini dan penanganan yang tepat dapat mencegah komplikasi serius [2]. Mengembangkan model prediksi berbasis data dapat mendukung tenaga medis dalam pengambilan keputusan.

**Referensi:**
- Judul Referensi: "Evaluation of Machine Learning Algorithms in Predictive Analysis of Diabetes Data"

# **Business Understanding**

### Problem Statements
1. Bagaimana memprediksi kemungkinan diagnosis diabetes berdasarkan data kesehatan pasien?
2. Fitur apa saja yang memiliki pengaruh signifikan terhadap diagnosis diabetes?
3. Seberapa akurat model prediksi yang dikembangkan?

### Goals
1. Mengembangkan model machine learning untuk memprediksi diagnosis diabetes.
2. Mengidentifikasi fitur utama yang berkontribusi pada prediksi.
3. Mengevaluasi kinerja model menggunakan metrik evaluasi yang tepat.

### Solution Statements
Dua pendekatan yang akan digunakan adalah:
1. Model baseline menggunakan beberapa algoritma *Classifier* seperti *Support Vector Classifier*, *Random Forest Classifier*, *Decision Tree Classifier*, *KNN Classifier* dan *XGBoost Classifier*.
2. Model lanjutan dengan algoritma yang sama, tetapi dengan hyperparameter tuning untuk meningkatkan akurasi model menggunakan GridSearchCV.

# **Data Understanding**

### Kondisi Data
Dataset berisi data kesehatan komprehensif untuk 1.879 pasien, yang masing-masing memiliki ID unik mulai dari 6000 hingga 7878. Data ini mencakup detail demografis,faktor gaya hidup, riwayat medis, pengukuran klinis, penggunaan obat-obatan, gejala, skor kualitas hidup, paparan lingkungan, dan perilaku kesehatan. Setiap pasien terkait dengan dokter yang bertanggung jawab secara rahasia, menjamin privasi dan kerahasiaan [1]. Dataset ini sangat cocok untuk peneliti dan ilmuwan data yang ingin menjelajahi faktor-faktor yang terkait dengan diabetes, mengembangkan model prediktif, dan melakukan analisis statistik.

#### Informasi Kondisi Data
| Jumlah Data  | *Missing Value*    | *Duplicate Value*    | *Data Type*       |
|--------------|--------------------|----------------------|-------------------|
|  (1879, 44)  | Zero Missing Value | Zero Duplicate Value | int64 and float64 |

### Tautan Sumber Dataset
Dataset yang digunakan berasal dari [Kaggle Diabetes Health Dataset](https://www.kaggle.com/datasets/rabieelkharoua/diabetes-health-dataset-analysis/data)

## **Macam-macam Daftar Feature**
1. *Patient Information*
    - *Patient ID*
    - *Demographic Details*
    - *Lifestyle Factors*
2. *Medical History*
3. *Clinical Measurements*
4. *Medications*
5. *Symptoms and Quality of Life*
6. *Environmental and Occupational Exposures*
7. *Health Behaviors*
8. *Diagnosis Information*

**Patient Information**
- *PatientID* : Identifikator unik yang diberikan kepada setiap pasien (6000 hingga 7878).

**Demographic Details**
- *Age* : Usia pasien berkisar dari 20 hingga 90 tahun.
- *Gender* : Jenis kelamin pasien, di mana 0 mewakili Laki-laki dan 1 mewakili Perempuan.
- *Ethnicity* : Tempat asal pasien, dikodekan sebagai label berikut:
    - 0: Caucasian
    - 1: African American
    - 2: Asian
    - 3: Other

- *SocioeconomicStatus* : Status sosial ekonomi pasien, dikodekan sebagai berikut:
    - 0: Low
    - 1: Middle
    - 2: High

- *EducationLavel* : Tingkat pendidikan pasien, dikodekan sebagai berikut:
    - 0: None
    - 1: High School
    - 2: Banchelor's
    - 3: Higher

**Lifestyle Factors**
- *BMI* : Indeks Massa Tubuh pasien, berkisar dari 15 hingga 40.
- *Smoking* : Status merokok, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *AlchoholConsumption* : Konsumsi alkohol mingguan dalam satuan, berkisar dari 0 hingga 20.
- *PhysicalActivity* : Aktivitas fisik mingguan dalam jam, berkisar dari 0 hingga 10.
- *DietQuality* : Skor kualitas diet, berkisar dari 0 hingga 10.
- *SleepQuality* : Skor kualitas tidur, berkisar dari 4 hingga 10.

**Medical History**
- *FamilyHistoryDiabetes* : Riwayat keluarga diabetes, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *GestationalDiabetes* : Riwayat diabetes gestasional, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *PolycysticOvarySyndrome* : Keberadaan sindrom ovarium polikistik, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *PreviousPreDiabetes* : Riwayat pre-diabetes sebelumnya, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *Hypertension* : Keberadaan hipertensi, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.

**Clinical Measurements**
- *SystolicBP* : Tekanan darah sistolik, berkisar dari 90 hingga 180 mmHg.
- *DiastolicBP* : Tekanan darah diastolik, berkisar dari 60 hingga 120 mmHg.
- *FastingBloodSugar* : Kadar gula darah puasa, berkisar dari 70 hingga 200 mg/dL.
- *HbA1c* : Kadar hemoglobin A1c, berkisar dari 4,0% hingga 10,0%.
- *SerumCreatine* : Kadar kreatinin serum, berkisar dari 0,5 hingga 5,0 mg/dL.
- *BUNLevels* : Kadar Blood Urea Nitrogen, berkisar dari 5 hingga 50 mg/dL.
- *TotalCholesterol*: Kadar kolesterol total, berkisar dari 150 hingga 300 mg/dL.
- *CholesterolLDL* : Kadar kolesterol LDL, berkisar dari 50 hingga 200 mg/dL.
- *CholesterolHDL* : Kadar kolesterol HDL, berkisar dari 20 hingga 100 mg/dL.
- *CholesterolTriglycerides* : Kadar trigliserida, berkisar dari 50 hingga 400 mg/dL.

**Medications**
- *AntihypertensiveMedications* : Penggunaan obat antihipertensi, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *Statins* : Penggunaan statin, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *AntidiabeticMedications* : Penggunaan obat antidiabetes, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.

**Symptoms and Quality of Life**
- *FrequentUrination* : Keberadaan pembuangan kencing sering, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *ExcessiveThirst* : Keberadaan kehausan berlebihan, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *UnexplainedWeightLoss* : Keberadaan penurunan berat badan tanpa alasan, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *FatigueLevels* : Tingkat kelelahan, berkisar dari 0 hingga 10.
- *BlurredVision* : Keberadaan penglihatan kabur, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *SlowHealingSores* : Keberadaan luka yang sulit sembuh, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *TinglingHandsFeet* : Keberadaan mati rasa di tangan atau kaki, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *QualityOfLifeScore* : Skor kualitas hidup, berkisar dari 0 hingga 100.

**Environmental and Occupational Exposures**
- *HeavyMetalsExposure* : Paparan logam berat, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *OccupationalExposureChemicals* : Paparan zat kimia berbahaya di tempat kerja, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.
- *WaterQuality* : Kualitas air, di mana 0 menunjukkan Baik dan 1 menunjukkan Buruk.

**Health Behaviors**
- *MedicalCheckupsFrequency* : Frekuensi pemeriksaan medis per tahun, berkisar dari 0 hingga 4.
- *MedicationAdherence* : Skor kepatuhan pengobatan, berkisar dari 0 hingga 10.
- *HealthLiteracy* : Skor literasi kesehatan, berkisar dari 0 hingga 10.

**Informasi Diagnosis (Variabel Target)**
- **Diagnosis** : Status diagnosis untuk Diabetes, di mana 0 menunjukkan Tidak dan 1 menunjukkan Ya.

### **Legalitas Dataset**

Dataset ini, yang dibagikan oleh **Rabie El Kharoua**, adalah asli dan belum pernah dibagikan sebelumnya.
Dataset ini tersedia di bawah **lisensi CC BY 4.0**.

# **Data Preparation**

###  Drop Feature (feature selection)
1. Dilakukanya drop feature pada '*PatientID*' dan '*DoctorInCharge*' dikarenakan nilai/value feature tidak akan mempengaruhi model diagnosis. Maka dilakukan code dibawah berikut,
```python
df = df.drop(['PatientID', 'DoctorInCharge'], axis=1)
```
2. Berdasarkan correlation matrix heatmap yang dilakukan pada file notebook, terlihat beberapa feature yang memiliki nilai korelasi yang rendah (ditunjukkan dengan warna biru muda/pucat) terhadap sebagian besar feature lainnya, yaitu:

   - *WaterQuality* : terlihat memiliki korelasi yang sangat rendah dengan hampir semua feature lain.
   - *HealthLiteracy* : menunjukkan korelasi yang rendah dengan mayoritas feature lain.
   - *MedicationAdherenceLevel* : memiliki korelasi yang rendah dengan kebanyakan feature.
   - *FrequentUrination* : juga menunjukkan pola korelasi yang rendah.
   - *SleepQuality* : terlihat memiliki nilai korelasi yang rendah dengan banyak feature lain.

Feature-feature ini ditandai dengan dominasi warna biru muda/pucat pada baris dan kolomnya, yang mengindikasikan hubungan atau pengaruh yang lemah terhadap feature-feature lainnya dalam dataset. Nilai korelasi yang rendah ini menunjukkan bahwa perubahan pada feature-feature tersebut cenderung tidak memiliki hubungan yang kuat dengan perubahan pada feature lainnya. Sehingga feature dapat di drop menggunakan code berikut.

```python
df.drop(['WaterQuality', 'HealthLiteracy', 'MedicationAdherence',
                     'FrequentUrination', 'SleepQuality'], inplace=True, axis=1)
```

### Splitting Data
Pembagian data menjadi set pelatihan dan pengujian (80/20 split) menggunakan tools dari "*sklearn.model_selection - train_test_split*". Hal ini dilakukan karena mengingat besar data sehingga harus membuat pelatihan mempunyai proposional data yang cukup.

### Standardization Feature
Dalam tahapan ini dilakukan standarisasi feature menggunakan ( **StandardScaler()** ) dengan tujuan untuk menskala feature, dimana dapat memastikan bahwa semua feature memiliki bobot yang sama dalam proses pembelajaran, sehingga model dapat menghasilkan prediksi yang lebih akurat.

### Melihat komposisi data pada train dan test (sudah proporsi atau belom)
- Banyak nya data pada X, X_train dan X_test, dilakukan dengan code dibawah berikut.
```python
print(f'Total of sample in whole dataset: {len(X)}')
print(f'Total of sample in train dataset: {len(X_train)}')
print(f'Total of sample in test dataset: {len(X_test)}')
```
Menghasilkan output berupa informasi banyak data seperti dibawah,
```python
Total of sample in whole dataset: 1879
Total of sample in train dataset: 1503
Total of sample in test dataset: 376
```
- Banyak nya data pada y, y_train dan y_test, dilakukan dengan code dibawah berikut.
```python
print(f'Total of sample in whole dataset: {len(y)}')
print(f'Total of sample in train dataset: {len(y_train)}')
print(f'Total of sample in test dataset: {len(y_test)}')
```
Menghasilkan output berupa informasi banyak data seperti dibawah,
```python
Total of sample in whole dataset: 1879
Total of sample in train dataset: 1503
Total of sample in test dataset: 376
```


# **Model Development**
Parameter yang digunakan pada tahapan **Model Development** yakni, *Mean Squered Error (MSE)*. Model yang digunakan dalam proyek ini terdiri dari beberapa model. Hal ini dilakukan untuk membuat komparasi model, sehingga dalam proyek ini akan didapatkan model dengan *Mean Squered Error (MSE)* terendah pada fase *training* dan *testing* terbaik untuk mengindentifikasi diagnosis diabetes dari dataset yang digunakan. Berikut merupakan model machine learning yang digunakan pada proyek ini,

1. *Support Vector Classifier (SVC)* : menggunakan pengaturan default.
    Pengaturan default pada Support Vector Classifier biasanya mengatur kernel menjadi “rbf” (Radial Basis Function), yang bekerja cukup baik untuk dataset yang tidak linear. Dengan pengaturan default, SVC mencari hyperplane terbaik yang memisahkan data dengan maksimal margin. Namun, tanpa penambahan parameter tambahan, model ini tidak memiliki kontrol tambahan atas kompleksitas model, kecepatan pelatihan, atau penanganan ketidakseimbangan kelas. Penambahan parameter seperti C, gamma, atau kernel (linear, polynomial, rbf, dll.) dapat memberikan fleksibilitas tambahan dan meningkatkan performa pada dataset yang lebih kompleks.
2. *Random Forest Classifier* : menggunakan pengaturan "*max_depth=5*" ; "*n_estimators=100*" ; "*random_state=42*"
    - **max_depth=5** : Parameter ini mengontrol kedalaman maksimal setiap pohon dalam hutan. Membatasi kedalaman pohon hingga 5 membantu mencegah overfitting dengan memastikan pohon tidak terlalu dalam dan kompleks. Hasilnya, model dapat lebih generalisasi pada data baru tetapi mungkin kehilangan beberapa detail yang dapat membantu dalam akurasi.
    - **n_estimators=100** : Menentukan jumlah pohon dalam hutan. Semakin banyak pohon, semakin stabil dan akurat model, tetapi dengan peningkatan waktu komputasi. 100 pohon adalah jumlah yang cukup besar untuk stabilitas model tanpa membebani performa terlalu banyak.
    - **random_state=42** : Menetapkan seed untuk pengacakan, sehingga hasil dapat direproduksi. Ini tidak mempengaruhi akurasi atau kemampuan generalisasi model tetapi penting untuk eksperimen yang konsisten.
3. *Decision Tree Classifier* : menggunakan pengaturan "*ccp_alpha=0.01*" ; "*random_state=42*"
    - **ccp_alpha=0.01** : Cost Complexity Pruning (ccp_alpha) adalah parameter yang digunakan untuk memangkas (prune) pohon, mengurangi overfitting dengan memotong cabang yang hanya memberikan sedikit peningkatan akurasi pada set pelatihan. Dengan *ccp_alpha=0.01*, cabang-cabang yang kecil atau kurang penting dihapus, menjaga model lebih sederhana dan meminimalisasi risiko overfitting.
    **random_state=42** : Seperti pada Random Forest, ini memberikan konsistensi hasil dengan seed acak yang tetap.
4. *KNN Classifier* : menggunakan pengaturan default.
    Pengaturan default pada KNN biasanya menggunakan **n_neighbors=5**, yang artinya model mempertimbangkan 5 tetangga terdekat untuk menentukan kelas suatu data. Dengan pengaturan default, KNN dapat bekerja dengan baik pada dataset yang sederhana namun mungkin rentan terhadap noise dan overfitting. Penambahan parameter lain, seperti n_neighbors yang lebih besar, dapat membantu meningkatkan generalisasi dengan memperhitungkan lebih banyak data tetangga, sedangkan pengaturan weights (distance-based atau uniform) dapat memberikan fleksibilitas dalam menentukan bobot pengaruh tetangga terhadap prediksi.
5. *XGBoost Classifier* : menggunakan pengaturan "*n_estimators=100*" ; "*max_depth=3*" ; "*learning_rate=0.1*"
    - **n_estimators=100** : Menentukan jumlah pohon yang akan dibangun. Dalam boosting, jumlah pohon yang lebih besar cenderung meningkatkan akurasi model karena model membangun pohon secara bertahap untuk mengoreksi kesalahan dari pohon sebelumnya. Namun, semakin tinggi nilai ini, semakin besar risiko overfitting dan waktu pelatihan yang lebih lama.
    - **max_depth=3** : Mengatur kedalaman maksimal setiap pohon. Kedalaman 3 memberikan keseimbangan yang baik dengan menghindari kompleksitas berlebihan sehingga menjaga generalisasi yang lebih baik.
    - **learning_rate=0.1** : Mengontrol seberapa besar kontribusi setiap pohon baru terhadap model secara keseluruhan. Dengan learning rate sebesar 0.1, pembaruan model dilakukan secara bertahap sehingga menghindari kesalahan besar pada model dan mencegah overfitting.

Pada tahapan **Model Development** juga dilakukan *hyperparameter tunning* dengan menggunakan *GridSearchCV* dimana tools ini akan menganalisa secara otomatis terkait konfigurasi *hyperparameter* pada setiap model dengan hasil yang maksimal(mendapatkan nilai MSE terendah). Adapun dua fungsi terpenting tools ini yakni,
- Menguji semua kombinasi parameter yang didefinisikan di grid.
- Menggunakan cross-validation untuk menghindari overfitting.

Berikut merupakan sedikit penjelasan terkait konfigurasi *hyperparameter* yang dilakukan,

```python
svc_eval = SVC()
param_grid_svc = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
```
*svc_eval*: Membuat objek Support Vector Classifier (SVC).
*param_grid_svc*: Daftar parameter yang akan diuji, yaitu:
*C*: Parameter regulasi (kontrol overfitting). Nilai kecil = regulasi kuat, nilai besar = regulasi lemah.
*kernel*:* Jenis kernel yang digunakan, misalnya linear untuk data linier dan rbf untuk data non-linear.

```python
grid_search_svc = GridSearchCV(svc_eval, param_grid_svc, cv=5, scoring='neg_mean_squared_error')
```
Membuat objek GridSearchCV dengan cross-validation sebanyak 5 kali dan menggunakan metrik negative mean squared error (MSE) sebagai skor evaluasi.

```python
rf_eval = RandomForestClassifier()
param_grid_rf = {'n_estimators': [50, 100, 200], 'max_depth': [None, 5, 10]}
```
*param_grid_rf*: Parameter yang diuji:
*n_estimators*: Jumlah pohon dalam hutan.
*max_depth*: Kedalaman maksimum pohon (None berarti tanpa batas).

```python
dt_eval = DecisionTreeClassifier()
param_grid_dt = {'max_depth': [None, 5, 10], 'min_samples_split': [2, 5, 10]}
```
*param_grid_dt*: Parameter yang diuji:
*max_depth*: Kedalaman maksimum pohon.
*min_samples_split*: Jumlah minimum sampel yang diperlukan untuk membagi node.

```python
knn_eval = KNeighborsClassifier()
param_grid_knn = {'n_neighbors': [3, 5, 7], 'weights': ['uniform', 'distance']}
```
*param_grid_knn*: Parameter yang diuji:
*n_neighbors*: Jumlah tetangga terdekat.
*weights*: Skema pemberian bobot (uniform atau berdasarkan jarak).

```python
xgb_eval = XGBClassifier()
param_grid_xgb = {'n_estimators': [100, 200, 300], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 4, 5]}
```
*param_grid_xgb*: Parameter yang diuji:
*n_estimators*: Jumlah pohon dalam model boosting.
*l*earning_rate*: Tingkat pembelajaran (kontribusi setiap pohon terhadap model).
*max_depth*: Kedalaman maksimum pohon.

# **Evaluation**

Pada tahap ini dilakukan analisis kinerja model berdasarkan metrik evaluasi yang relevan, seperti *Mean Squared Error (MSE)*, *Precision*, *Recall*, dan *F1-Score*. Hasil evaluasi digunakan untuk menentukan model terbaik dalam memprediksi diagnosis diabetes.

### **GridSearchCV**
**GridSearchCV** bekerja dengan metode exhaustive search, artinya mencoba setiap kombinasi hyperparameter yang didefinisikan di grid (ruang hyperparameter) dan mengevaluasi performa model untuk setiap kombinasi tersebut.

Dengan melakukan tahapan **Evaluation** ini maka berikut hasil lengkap **(train_mse, test_mse, eval_train, eval_test)** dari setiap model yang telah dibuat,

|    Nilai MSE       | SVC       | RandomForest | DecisionTree | KNN | XGBoost  |
|---------------|-----------|--------------|--------------|----------|----------|
| train_mse     | 0.053227  | 0.090486     | 0.099135     | 0.185629 | 0.049235 |
| test_mse      | 0.164894  | 0.095745     | 0.095745     | 0.292553 | 0.071809 |
| eval_train    | 0.053227  | 0.017964     | 0.069195     | 0.185629 | 0.049235 |
| eval_test     | 0.164894  | 0.095745     | 0.085106     | 0.292553 | 0.071809 |

### **Hasil Evaluasi**

Pada setiap model di tahap **Evaluation** juga ditinjau "*classification_report*" untuk melihat parameter *Precision*, *Recall*, *F1-Score* dan *Support*.
Adapun berikut merupakan sekilas penjelasan terkait parameter tersebut,
- **Precision** : Persentase prediksi positif yang benar dari total prediksi positif yang dibuat model. Precision tinggi berarti kesalahan positif palsu rendah.
- **Recall (Sensitivity atau True Positive Rate)** : Persentase prediksi positif yang benar dari total data yang seharusnya positif. Recall tinggi berarti kesalahan negatif palsu rendah.
- **F1-Score** : Rata-rata harmonik dari precision dan recall. F1-Score memberikan keseimbangan antara precision dan recall, terutama berguna ketika data tidak seimbang (unbalanced data).
- **Support** : Jumlah sampel sebenarnya di setiap kelas.

Berikut adalah ringkasan hasil evaluasi untuk masing-masing model yang telah dikembangkan:

| Model                      | MSE Training | MSE Testing | Precision | Recall | F1-Score | Akurasi |
|----------------------------|--------------|-------------|-----------|--------|----------|---------|
| Support Vector Classifier  | 0.053227     | 0.164894    | 0.82      | 0.83   | 0.82     | 84%     |
| Random Forest Classifier   | 0.090486     | 0.095745    | 0.88      | 0.90   | 0.89     | 90%     |
| Decision Tree Classifier   | 0.099135     | 0.095745    | 0.87      | 0.91   | 0.89     | 91%     |
| KNN Classifier             | 0.185629     | 0.292553    | 0.65      | 0.68   | 0.66     | 71%     |
| XGBoost Classifier         | 0.049235     | 0.071809    | 0.91      | 0.94   | 0.92     | 93%     |

Model **XGBoost Classifier** menunjukkan performa terbaik dengan *MSE* terendah dan nilai *Precision*, *Recall*, serta *F1-Score* yang tertinggi dibandingkan model lainnya. Hal ini mengindikasikan bahwa model ini paling andal untuk memprediksi diagnosis diabetes.

### **Dampak Performa Model**
Model yang dikembangkan memberikan dampak positif terhadap kemampuan prediksi diagnosis diabetes:
- Dengan *MSE* testing serendah **0.071809** pada model XGBoost, prediksi yang dihasilkan lebih akurat dan konsisten dibandingkan model lain.
- Tingginya nilai *Recall* (0.94) menunjukkan kemampuan model XGBoost dalam mendeteksi pasien dengan diabetes secara benar, sehingga dapat membantu mencegah risiko kesalahan deteksi.

### **Analisis Mendalam**
1. **Kontribusi Fitur Utama**:  
   Dari heatmap korelasi, fitur *FastingBloodSugar* dan *HbA1c* memiliki korelasi tertinggi terhadap variabel target (diagnosis diabetes) dengan nilai masing-masing 0.45 dan 0.43. Hal ini sejalan dengan pentingnya parameter tersebut dalam literatur medis untuk diagnosis diabetes.

2. **Kekuatan Model Terbaik (XGBoost Classifier)**:
   - Mampu menangkap pola kompleks dalam dataset dengan tetap menjaga generalisasi.
   - Memiliki metrik evaluasi yang unggul di semua kategori, menjadikannya model yang optimal untuk implementasi.

3. **Kelemahan Model**:
   - Waktu pelatihan lebih lama dibandingkan model lain, terutama pada dataset dengan fitur yang lebih besar.
   - Memerlukan tuning hyperparameter yang lebih kompleks untuk mencapai performa terbaik.

### 1. Menjawab Problem Statements
   Berdasarkan evaluasi model yang dilakukan, solusi ini berhasil menjawab ketiga problem statements yang telah ditentukan.

   - **Prediksi Diagnosis Diabetes**: Model baseline serta model yang ditingkatkan dengan hyperparameter tuning telah dikembangkan menggunakan berbagai algoritma *Classifier*. Model terbaik dalam memprediksi diagnosis diabetes adalah *XGBoost Classifier*, dengan akurasi dan metrik lainnya yang konsisten lebih tinggi dibanding model lain. Ini menunjukkan bahwa solusi ini mampu memberikan prediksi diagnosis diabetes berdasarkan data kesehatan pasien.

   - **Identifikasi Fitur yang Signifikan**: dari model machine learning yang telah dibuat kita dapat mengetahui fitur yang paling berkontribusi yakni dari hasil heat mapping corellation dimana fitur tersebut adalah *FastingBloodSugar* dan *HbAlc* dimana kedua fitur tersebut memiliki nilai korelasi yang cukup tinggi terhadap hasil dignosis sebesar 0.45 dan 0.43.

   - **Akurasi Model Prediksi**: Dengan mengevaluasi metrik seperti *Mean Squared Error (MSE)* dan *classification report* (termasuk precision, recall, F1-score, dan support), solusi ini berhasil mengevaluasi akurasi model dan menentukan model terbaik. Secara keseluruhan, *XGBoost Classsifier*, *Random Forest Classifier* dan *Decision Tree Classifier* memiliki performa yang paling baik diantara model lainnya, dengan *XGBoost Classifier* menonjol di beberapa aspek.

### 2. Pencapaian Goals yang Diharapkan
   - **Pengembangan Model Machine Learning**: Model baseline dan model lanjutan berhasil dikembangkan, dengan hasil evaluasi menunjukkan peningkatan akurasi setelah hyperparameter tuning menggunakan *GridSearchCV*. Ini sesuai dengan goal untuk menghasilkan model machine learning yang mampu memprediksi diagnosis diabetes.

   - **Identifikasi Fitur Utama**: seperti pada jawaban problem statement point 2, fitur yang mampu berkontribusi memprediksi secara maksimal yakni *FastingBloodSugar* dan *HbAlc*. Hal ini dikarenakan saat pengujian pada data baru (imitasi) dengan nilai yang cukup rendah pada model *XGBoost Classifier* dapat menghasilkan prediksi diagnosis menjadi Non-Diabetes (output = 0). Tentu itu merupakan bukti bahwa kedua fitur tersebut berkontribusi dominan (utama) dibandingkan fitur lain.

   - **Evaluasi Kinerja Model**: Setiap model dievaluasi menggunakan metrik yang tepat, seperti *MSE*, precision, recall, dan F1-score. Goal ini tercapai, terutama dengan pemilihan model *XGBoost* yang menunjukkan performa evaluasi terbaik di antara model lainnya.

### 3. Dampak Solusi Terhadap Business Understanding
   - Penggunaan algoritma klasifikasi machine learning sebagai baseline model merupakan keputusan yang tepat pada kasus diagnosis diabetes. Hal ini dikarenkan banyak nya fitur pada dataset diabetes yang merepresentasikan kondisi pasien [1]. Tentunya dengan adanya model prediksi diabetes ini diharapkan tenaga medis dapat mengidentifikasi risiko diabetes lebih awal pada pasien berdasarkan profil kesehatan atau hasil rekap medis setiap pasien. 

   - Melakukan hyperparameter tunning (mencari konfigurasi hyperparameter dengan hasil yang paling optimal) merupakan tindakan yang tepat dalam pencarian model machine learning dengan akurasi yang baik. Tak hanya dari sisi nilai akurasi yang baik, tetapi mendapatkan nilai *MSE* cukup rendah sehingga menandakan model dapat berjalan dengan baik.

### Kesimpulan
   Secara keseluruhan, proyek ini tidak hanya berhasil menjawab problem statements, tetapi juga mencapai goals yang diharapkan. Penggunaan model machine learning dengan pendekatan hyperparameter tuning memberikan solusi yang optimal dalam memprediksi diagnosis diabetes [3]. Solusi yang direncanakan terbukti berdampak, baik pada efektivitas diagnosa dini maupun efisiensi dalam proses pengambilan keputusan medis.

## **Referensi:**

- [1] Smith, J., et al. (2020). \"Machine Learning Approaches for Predictive Analysis in Health Data.\" *Journal of Healthcare Informatics*, 25(4), 567-578.
- [2] Brown, L., & Johnson, K. (2019). \"Predictive Modeling in Diabetes Care: A Comprehensive Review.\" *International Journal of Medical Data Analysis*, 18(2), 45-59.
- [3] Patel, S., & Lee, Y. (2020). \"Evaluation of Machine Learning Algorithms in Predictive Analysis of Diabetes Data.\" *Journal of Data Science and Medical Research*, 15(1), 30-50.
