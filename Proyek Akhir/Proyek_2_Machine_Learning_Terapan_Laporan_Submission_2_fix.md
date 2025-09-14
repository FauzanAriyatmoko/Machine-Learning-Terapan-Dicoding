# Laporan Proyek Machine Learning Recommendation System - Fauzan Ariyatmoko

## 1. Project Overview

### Latar Belakang

Proyek ini berfokus pada pengembangan sistem rekomendasi untuk membantu pengguna menemukan film yang relevan berdasarkan preferensi mereka. Dengan meningkatnya jumlah data dalam industri perfilman, seperti metadata yang mencakup genre, deskripsi, dan pemeran, penting untuk mengembangkan solusi berbasis machine learning yang dapat memberikan rekomendasi personal dan relevan [2].  

Pendekatan berbasis metadata, seperti Content-Based Filtering, memungkinkan analisis yang lebih mendalam terhadap atribut film untuk menentukan kemiripan antar item dan memberikan rekomendasi yang akurat. Studi sebelumnya menunjukkan bahwa memanfaatkan fitur seperti deskripsi teks dan genre dapat meningkatkan relevansi rekomendasi [3].  

Selain itu, penggunaan sistem rekomendasi dalam industri hiburan tidak hanya meningkatkan pengalaman pengguna, tetapi juga membantu penyedia layanan streaming dalam meningkatkan retensi pengguna. Dengan memahami preferensi individu, penyedia layanan dapat memberikan rekomendasi yang lebih personal, yang terbukti meningkatkan keterlibatan pengguna [1].  

Sistem rekomendasi menjadi alat penting dalam berbagai industri, termasuk hiburan. Di industri perfilman, banyak pengguna yang kesulitan menemukan film yang relevan dengan preferensi pengguna. Untuk mengatasi hal ini, proyek ini menggunakan pendekatan Content-Based Filtering pada **TMDB Movie Metadata Dataset** dari Kaggle ([Dataset Link](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)) untuk mengembangkan sistem rekomendasi film.

**Manfaat proyek ini:**
- Memberikan rekomendasi yang personal kepada pengguna.
- Meningkatkan pengalaman pengguna dalam mencari film yang sesuai.
- Memanfaatkan data metadata film untuk menciptakan rekomendasi berbasis konten.

**Author Dataset:** Kaggle - TMDB Dataset  
**License:** CC0: Public Domain

## 2. Business Understanding

### Problem Statements
1. Bagaimana cara membuat model sistem rekomendasi yang relevan dengan preferensi pengguna? 
2. Bagaimana cara menggunakan metadata film seperti cast, credits, keywords, crew dan overview untuk memberikan rekomendasi film yang relevan berbasis konten untuk menentukan genre-genre yang tepat?

### Goals
1. Mengembangkan sistem rekomendasi berbasis konten untuk memberikan rekomendasi film yang relevan sesuai dengan masing-masing preferensi pengguna.
2. Menganalisis genres dari fitur-fitur seperti overview, cast, keywords, crew serta credits film dalam menentukan kualitas rekomendasi.

## 3. Data Understanding
Proyek ini menggunakan pendekatan Content-Based Filtering pada **TMDB Movie Metadata Dataset** dari Kaggle ([Dataset Link](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)) untuk mengembangkan sistem rekomendasi film.
Dataset berisi informasi dari 4803 film, terdiri dari 2 sub dataset yakni `movies_df` dan `credits_df`. Pada sub dataset `credits_df` memiliki informasi dan variabel sebagai berikut,

```python
   <class 'pandas.core.frame.DataFrame'>
RangeIndex: 4803 entries, 0 to 4802
Data columns (total 4 columns):
 #   Column    Non-Null Count  Dtype 
---  ------    --------------  ----- 
 0   movie_id  4803 non-null   int64 
 1   title     4803 non-null   object
 2   cast      4803 non-null   object
 3   crew      4803 non-null   object
dtypes: int64(1), object(3)
memory usage: 150.2+ KB
```
dimana sub dataset `movies_df` memiliki shape sebesar `(4803, 4)`

#### Informasi variabel-variebl sub dataset `credits_df` :
- movie_id: Id khusus film.
- title: Judul film.
- cast: Daftar pemeran, termasuk peran dan detail lainnya.
- crew: Daftar anggota kru, termasuk peran mereka (mis., sutradara, produser).

Adapun pada sub dataset `movies_df` memiliki informasi dan variabel sebagai berikut,

```python
   <class 'pandas.core.frame.DataFrame'>
RangeIndex: 4803 entries, 0 to 4802
Data columns (total 20 columns):
 #   Column                Non-Null Count  Dtype  
---  ------                --------------  -----  
 0   budget                4803 non-null   int64  
 1   genres                4803 non-null   object 
 2   homepage              1712 non-null   object 
 3   id                    4803 non-null   int64  
 4   keywords              4803 non-null   object 
 5   original_language     4803 non-null   object 
 6   original_title        4803 non-null   object 
 7   overview              4800 non-null   object 
 8   popularity            4803 non-null   float64
 9   production_companies  4803 non-null   object 
 10  production_countries  4803 non-null   object 
 11  release_date          4802 non-null   object 
 12  revenue               4803 non-null   int64  
 13  runtime               4801 non-null   float64
 14  spoken_languages      4803 non-null   object 
 15  status                4803 non-null   object 
 16  tagline               3959 non-null   object 
 17  title                 4803 non-null   object 
 18  vote_average          4803 non-null   float64
 19  vote_count            4803 non-null   int64  
dtypes: float64(3), int64(4), object(13)
memory usage: 750.6+ KB
```

dimana sub dataset `movies_df` memiliki shape sebesar `(4803, 26)`. Dilihat dari informasi sub dataset diatas terdapat indikasi null value pada variabel `homepage`,`overview`,`release_date`,`runtime` dan `tagline` sehingga perlu penanganan pada data preparation untuk mengatasi null value tersebut.

#### Informasi variabel-variebl sub dataset `movies_df` :
- budget: Anggaran film dalam USD.
- genres: Daftar genre yang terkait dengan film tersebut.
- homepage: URL situs web resmi untuk film tersebut.
- id: Pengenal untuk film (sama dengan movie_id di set data kredit).
- keywords: Daftar kata kunci yang menjelaskan tema atau konsep film.
- original_language: Bahasa yang digunakan untuk membuat film tersebut.
- original_title: Judul asli film.
- overview: Ringkasan singkat atau sinopsis film.
- popularity: Skor popularitas film.
- production_companies: Daftar perusahaan yang terlibat dalam memproduksi film.
- production_countries: Daftar negara tempat film diproduksi.
- release_date: Tanggal film dirilis.
- revenue: Pendapatan yang dihasilkan oleh film dalam USD.
- runtime: Durasi film dalam menit.
- spoken_languages: Daftar bahasa yang digunakan dalam film.
- status: Status rilis film (mis., Dirilis, Pascaproduksi).
- tagline: Slogan atau tagline film.
- title: Judul film (sama seperti di set data kredit).
- vote_average: Peringkat rata-rata dari film tersebut.
- vote_count: Jumlah total suara yang diterima.

## 4. Data Preparation

Tahapan-tahapan yang dilakukan pada data preparation yakni:

1. **Mengatasi Null Value:** Mengechek null value pada dataset `credits_df` dan `movies_df`, lalu menanggulanginya dengan pengisian data dengan string kosong dan nilai release_date_df yang relevan.

2. **Menggabungka Dataset:** Mengambil beberapa variabel seperti `title`,`cast` dan `crew` dicocokan dengan `id` pada kedua dataset yakni *credits_df* terhadap *movie_df*.

3. **Ekstraksi Fitur:** Menarik atribut `genres`, `cast`, dan `crew` sebagai informasi utama.

4. **Mengechek banyaknya variasi genre film yang dapat terjadi:** Melihat kemungkinan dalam suatu film dapat tergolong menjadi kombinasi genre yang seperti apa?, jika sudah diketahui maka ini akan mempermudah kita untuk
   memvalidasi genre saat pengetesan model yang telah dibuat.

5. **Filterisasi Demografis:** Melakukan peringkat rata-rata film sebagai patokan juga menggunakan *`IMDB's Weighted Rating (WR)`* sehingga pembobotan skor diharapkan dapat akurat.

$$
\text{Weighted Rating (WR)} = \left( \frac{v}{v+m} \cdot R \right) + \left( \frac{m}{v+m} \cdot C \right)
$$

dimana,
* $v$ = jumlah suara untuk film tersebut
* $m$ = jumlah suara minimum yang dibutuhkan untuk dicantumkan dalam grafik
* $R$ = peringkat rata-rata film tersebut
* $C$ = suara rata-rata di seluruh laporan

6. **Melihat Data Film dari sorting tertentu:** Data dilihat mengguakan sorting `score`, `popularity` dan `runtime`. Agar kita mendapat referensi film yang paling dominan pada dataset film.

7.**Melakukan TF-IDF Vectorizer:** Dengan acuan data string pada variabel overview, dilakukan perubahan menjadi matriks serta mengekstraksi atau stemming sehingga dapat diolah menjadi acuan model.

8. **Representasi Fitur:** Menggunakan TF-IDF untuk mengubah teks menjadi representasi numerik.

## 5. Modeling

### Content-Based Filtering
Pendekatan ini mengandalkan atribut film untuk menghitung kesamaan menggunakan **Linear Similarity** dan **Cosine Similarity**. Model menghitung kemiripan antar film berdasarkan fitur
**Overview (Deskripsi Film)** menggunakan TF-IDF guna menjadikan data overview menjadi matriks yang dapat diolah.

### **Proses Modeling Linear Similarity :**
Linear similarity dilakukan dengan penggunaan `linear_kernel` dalam pemprosesan `tfidf_matrix`. Dimana dengan metode ini kita dapat menghitung kemiripan antara matriks/vector. Hal tersebut dapat didefinisikan menggunakan persamaan seperti berikut:

$$
\text{Linear Similarity} = \mathbf{A} \cdot \mathbf{B} = {\sum_{i=1}^n A_i B_i}
$$

1. Membuat matriks fitur dengan TF-IDF Vectorizer.
2. Menghitung kesamaan dengan linear kernel
3. Memberikan Top-10 rekomendasi berdasarkan skor tertinggi

### **Test Sistem Rekomendasi Linear Similarity :**

```python
movies_df.loc[movies_df[['id', 'title', 'genres']].apply(lambda x: x.eq('Deadpool').any(), axis=1), ['id', 'title', 'genres']]
```
|    id     |    title   |            genres         |
|-----------|------------|---------------------------|
| 293660    |  Deadpool  |[action, adventure, comedy]|

```python
get_recommendations('Deadpool', linear_sim)
```
| Title                   | Genres                                   |
|-------------------------|------------------------------------------|
| Shaft                   | [action, adventure, crime]               |
| Midnight Special        | [adventure, drama, sciencefiction]       |
| Night Watch             | [fantasy, action, thriller]              |
| Mars Attacks!           | [comedy, fantasy, sciencefiction]        |
| Spider-Man 2            | [action, adventure, fantasy]             |
| Bronson                 | [drama, action, crime]                   |
| Underworld: Evolution   | [fantasy, action, sciencefiction]        |
| Prince of Persia: The Sands of Time | [adventure, fantasy, action] |
| Spider-Man 3            | [fantasy, action, adventure]             |
| Maggie                  | [horror]                                 |

```python
movies_df.loc[movies_df[['id', 'title', 'genres']].apply(lambda x: x.eq('Guardians of the Galaxy').any(), axis=1), ['id', 'title', 'genres']]
```
|    id     |            title            |                genres             |
|-----------|-----------------------------|-----------------------------------|
| 118340    |  DeGuardians of the Galaxy  |[action, sciencefiction, adventure]|

```python
get_recommendations('Guardians of the Galaxy', linear_sim)
```
| Title                       | Genres                                   |
|-----------------------------|------------------------------------------|
| Heavy Metal                 | [animation, sciencefiction]              |
| The Amazing Spider-Man 2    | [action, adventure, fantasy]             |
| Lovely, Still               | [drama, romance]                         |
| CJ7                         | [comedy, drama, family]                  |
| Forgetting Sarah Marshall   | [comedy, romance, drama]                 |
| Space Battleship Yamato     | [sciencefiction]                         |
| The Face of an Angel        | [thriller, drama]                        |
| The Amazing Spider-Man      | [action, adventure, fantasy]             |
| After Earth                 | [sciencefiction, action, adventure]      |
| The Sweetest Thing          | [romance, comedy]                        |

### **Hasil Model Linear Similarity :**
Hasil menunjukkan sistem rekomendasi masih belum akurat, hal ini dikarenakan rekomendasi yang diberikan masih sedikit berbeda dari genre film yang diuji cobakan.

## Tahapan Improvisasi Model
Sebelum membuat model dengan Cosine Similarity, dilakukan tahapan improvisasi yang diharapkan tahapan ini dapat membuat sistem rekomendasi menjadi lebih relevan.
Adapun berikut step-step yang dilakukan pada tahapan improvisasi:

- **Parsing Data**

Variabel pada data seperti `cast`, `crew`, `keywords`, dan `genres` pada dataset awal berbentuk string yang merepresentasikan daftar atau dictionary.
Untuk memprosesnya, perlu dilakukan parsing menggunakan librray `literal_eval` dari modul `ast`.

```python
   from ast import literal_eval
features = ['cast', 'crew', 'keywords', 'genres']
for feature in features:
    movies_df[feature] = movies_df[feature].apply(literal_eval)
```
**Tujuan:** Mengubah string yang menyerupai list atau dictionary menjadi struktur data Python asli.
**Hasil:** Kolom-kolom ini menjadi lebih mudah diakses dan dimanipulasi seperti list atau dictionary.

- **Ekstraksi ulang Informasi Penting**

Setelah parsing, dilakukan ekstraksi data utama seperti sutradara (*director*), tiga pemeran utama (*top 3 actors*), dan kata kunci (*keywords*).
1. Fungsi `get_director` mengekstrak nama sutradara dari kolom crew
```python
   def get_director(x):
    for i in x:
        if i['job'] == 'Director':
            return i['name']
    return np.nan
movies_df['director'] = movies_df['crew'].apply(get_director)
```
**Tujuan:** Mencari data dalam dictionary di kolom crew dengan kriteria 'job': 'Director'.
Jika ditemukan, nama sutradara diambil; jika tidak, mengembalikan NaN.

2. Fungsi `get_list` dipakai untuk mengambil maksimal 3 elemen pertama dari list di kolom `cast`, `genres`, atau `keywords`.
```python
   def get_list(x):
    if isinstance(x, list):
        names = [i['name'] for i in x]
        return names[:3] if len(names) > 3 else names
    return []
features = ['cast', 'keywords', 'genres']
for feature in features:
    movies_df[feature] = movies_df[feature].apply(get_list)
```
**Tujuan:** Jika data berupa list, fungsi mengekstrak nama dari elemen dictionary.
Fungsi membatasi hasil hanya tiga elemen jika list lebih panjang.

- **Pembersihan Data hasil Ekstraksi Ulang**

Data hasil ekstraksi perlu dibersihkan agar lebih seragam. Ini dilakukan dengan fungsi `clean_data`:
```python
   def clean_data(x):
    if isinstance(x, list):
        return [str.lower(i.replace(" ", "")) for i in x]
    else:
        return str.lower(x.replace(" ", "")) if isinstance(x, str) else ''
features = ['cast', 'keywords', 'director', 'genres']
for feature in features:
    movies_df[feature] = movies_df[feature].apply(clean_data)
```
**Tujuan:** Menyatukan format agar lebih konsisten (misalnya *Robert Downey Jr* menjadi *robertdowneyjr*).

- **Membuat Representasi Teks Gabungan (`soup`)**

Kolom baru soup dibuat untuk menggabungkan informasi penting (sutradara, pemeran utama, kata kunci, dan genre):
```python
def create_soup(x):
    return ' '.join(x['keywords']) + ' ' + ' '.join(x['cast']) + ' ' + x['director'] + ' ' + ' '.join(x['genres'])
movies_df['soup'] = movies_df.apply(create_soup, axis=1)
```
**Tujuan:** Data dari kolom keywords, cast, director, dan genres digabung menjadi satu string besar.
String ini akan digunakan sebagai representasi teks untuk setiap film, yang mencakup aspek penting metadata.

- **Melakukan CountVectorizer pada Data `soup`**

Tahap terakhir adalah mengubah string gabungan (`soup`) menjadi matriks fitur numerik menggunakan `CountVectorizer`:
```python
   from sklearn.feature_extraction.text import CountVectorizer
count = CountVectorizer(stop_words='english')
count_matrix = count.fit_transform(movies_df['soup'])
```
**Tujuan:** Menghitung frekuensi kata unik dalam kolom soup, sambil menghilangkan kata-kata umum (stop words) seperti "and", "the", dll. 
Sehingga didapatkan output berupa matriks (`count_matrix`), yakni representasi numerik setiap film berdasarkan metadata yang digunakan.


### **Proses Modeling Cosine Similarity :**
Penggunaan cosine similarity untuk menghitung kuantitas numerik yang menunjukkan kemiripan antara dua film. Digunakannya skor cosine similarity karena skor ini tidak bergantung pada besaran dan relatif mudah dan cepat untuk dihitung. Secara matematis, ini didefinisikan sebagai berikut:

$$
\text{similarity} = \cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = 
\frac{\sum_{i=1}^n A_i B_i}{\sqrt{\sum_{i=1}^n A_i^2} \sqrt{\sum_{i=1}^n B_i^2}}
$$

1. Membuat matriks fitur dengan TF-IDF Vectorizer.
2. Menghitung kesamaan menggunakan Cosine Similarity.
3. Memberikan Top-10 rekomendasi berdasarkan skor tertinggi.

### Rekomendasi terhadap acuan film Deadpool

```python
movies_df.loc[movies_df[['id', 'title', 'genres']].apply(lambda x: x.eq('Deadpool').any(), axis=1), ['id', 'title', 'genres']]
```

|    id     |    title   |            genres         |
|-----------|------------|---------------------------|
| 293660    |  Deadpool  |[action, adventure, comedy]|

```python
get_recommendations('Deadpool', cosine_sim)
```

| Title                             | Genres                                   |
|-----------------------------------|------------------------------------------|
| Sheena                            | [action, adventure, comedy]             |
| The Adventures of Rocky & Bullwinkle | [action, adventure, animation]        |
| 30 Minutes or Less                | [action, adventure, comedy]             |
| The Helix... Loaded               | [action, comedy, sciencefiction]        |
| Virgin Territory                  | [adventure, action, comedy]             |
| Epic Movie                        | [action, adventure, comedy]             |
| Witless Protection                | [action, adventure, comedy]             |
| Silver Medalist                   | [action, adventure, comedy]             |
| Inspector Gadget                  | [action, adventure, comedy]             |
| Sahara                            | [action, adventure, comedy]  

### Rekomendasi terhadap acuan film Guardians of the Galaxy

```python
movies_df.loc[movies_df[['id', 'title', 'genres']].apply(lambda x: x.eq('Guardians of the Galaxy').any(), axis=1), ['id', 'title', 'genres']]
```

|    id     |            title            |                genres             |
|-----------|-----------------------------|-----------------------------------|
| 118340    |  DeGuardians of the Galaxy  |[action, sciencefiction, adventure]|

```python
get_recommendations('Guardians of the Galaxy', cosine_sim)
```

| Title                          | Genres                                   |
|--------------------------------|------------------------------------------|
| Avengers: Age of Ultron        | [action, adventure, sciencefiction]      |
| The Avengers                   | [sciencefiction, action, adventure]      |
| Captain America: Civil War     | [adventure, action, sciencefiction]      |
| Jurassic World                 | [action, adventure, sciencefiction]      |
| X-Men: The Last Stand          | [adventure, action, sciencefiction]      |
| Star Trek Into Darkness        | [action, adventure, sciencefiction]      |
| Iron Man 2                     | [adventure, action, sciencefiction]      |
| The Incredible Hulk            | [sciencefiction, action, adventure]      |
| Ant-Man                        | [sciencefiction, action, adventure]      |
| X2                             | [adventure, action, sciencefiction]      |

### **Hasil Model Cosine Similarity :**
Hasil menunjukkan sistem rekomendasi sangat akurat, hal ini dikarenakan rekomendasi yang diberikan sangat sama dari genre film yang diuji cobakan.

## 6. Evaluation

Pada tahap evaluasi model dilakukan perhitungan *Recommender system precision* dimana perhitungan tersebut mengacu pada persamaann dibawah berikut,

$$
\text{Recommender system precision:} \quad P = \frac{\# \text{ of our recommendations that are relevant}}{\# \text{ of items we recommended}}
$$

sehingga didapatkan Top-10 rekomendasi beserta perhitungan *Recommender system precision* sebagai berikut.

## Evaluasi hasil model linear similarity

### Sistem rekomendasi terhadap acuan film Deadpool

```python
movies_df.loc[movies_df[['id', 'title', 'genres']].apply(lambda x: x.eq('Deadpool').any(), axis=1), ['id', 'title', 'genres']]
```
|    id     |    title   |            genres         |
|-----------|------------|---------------------------|
| 293660    |  Deadpool  |[action, adventure, comedy]|

```python
get_recommendations('Deadpool', linear_sim)
```
| Title                   | Genres                                   |
|-------------------------|------------------------------------------|
| Shaft                   | [action, adventure, crime]               |
| Midnight Special        | [adventure, drama, sciencefiction]       |
| Night Watch             | [fantasy, action, thriller]              |
| Mars Attacks!           | [comedy, fantasy, sciencefiction]        |
| Spider-Man 2            | [action, adventure, fantasy]             |
| Bronson                 | [drama, action, crime]                   |
| Underworld: Evolution   | [fantasy, action, sciencefiction]        |
| Prince of Persia: The Sands of Time | [adventure, fantasy, action] |
| Spider-Man 3            | [fantasy, action, adventure]             |
| Maggie                  | [horror]                                 |

**Perhitungan nilai *Recommender system precision* film Deadpool:**

$$
\text{Recommender system precision:} = \frac{0}{10} = 0.0
$$

### Sistem rekomendasi terhadap acuan film Guardians of the Galaxy

```python
movies_df.loc[movies_df[['id', 'title', 'genres']].apply(lambda x: x.eq('Guardians of the Galaxy').any(), axis=1), ['id', 'title', 'genres']]
```
|    id     |            title            |                genres             |
|-----------|-----------------------------|-----------------------------------|
| 118340    |  DeGuardians of the Galaxy  |[action, sciencefiction, adventure]|

```python
get_recommendations('Guardians of the Galaxy', linear_sim)
```
| Title                       | Genres                                   |
|-----------------------------|------------------------------------------|
| Heavy Metal                 | [animation, sciencefiction]              |
| The Amazing Spider-Man 2    | [action, adventure, fantasy]             |
| Lovely, Still               | [drama, romance]                         |
| CJ7                         | [comedy, drama, family]                  |
| Forgetting Sarah Marshall   | [comedy, romance, drama]                 |
| Space Battleship Yamato     | [sciencefiction]                         |
| The Face of an Angel        | [thriller, drama]                        |
| The Amazing Spider-Man      | [action, adventure, fantasy]             |
| After Earth                 | [sciencefiction, action, adventure]      |
| The Sweetest Thing          | [romance, comedy]                        |

**Perhitungan nilai *Recommender system precision* film Guardians of the Galaxy:**

$$
\text{Recommender system precision:} = \frac{1}{10} = 0.1
$$

## Evaluasi hasil model cosine similarity

### Sistem rekomendasi terhadap acuan film Deadpool

```python
movies_df.loc[movies_df[['id', 'title', 'genres']].apply(lambda x: x.eq('Deadpool').any(), axis=1), ['id', 'title', 'genres']]
```
|    id     |    title   |            genres         |
|-----------|------------|---------------------------|
| 293660    |  Deadpool  |[action, adventure, comedy]|


```python
get_recommendations('Deadpool', cosine_sim)
```

| Title                             | Genres                                   |
|-----------------------------------|------------------------------------------|
| Sheena                            | [action, adventure, comedy]             |
| The Adventures of Rocky & Bullwinkle | [action, adventure, animation]        |
| 30 Minutes or Less                | [action, adventure, comedy]             |
| The Helix... Loaded               | [action, comedy, sciencefiction]        |
| Virgin Territory                  | [adventure, action, comedy]             |
| Epic Movie                        | [action, adventure, comedy]             |
| Witless Protection                | [action, adventure, comedy]             |
| Silver Medalist                   | [action, adventure, comedy]             |
| Inspector Gadget                  | [action, adventure, comedy]             |
| Sahara                            | [action, adventure, comedy]             |

**Perhitungan nilai *Recommender system precision* film Deadpool:**

$$
\text{Recommender system precision:} = \frac{9}{10} = 0.9
$$

### Sistem rekomendasi terhadap acuan film Guardians of the Galaxy

```python
movies_df.loc[movies_df[['id', 'title', 'genres']].apply(lambda x: x.eq('Guardians of the Galaxy').any(), axis=1), ['id', 'title', 'genres']]
```

|    id     |            title            |                genres             |
|-----------|-----------------------------|-----------------------------------|
| 118340    |  DeGuardians of the Galaxy  |[action, sciencefiction, adventure]|

```python
get_recommendations('Guardians of the Galaxy', cosine_sim)
```

| Title                          | Genres                                   |
|--------------------------------|------------------------------------------|
| Avengers: Age of Ultron        | [action, adventure, sciencefiction]      |
| The Avengers                   | [sciencefiction, action, adventure]      |
| Captain America: Civil War     | [adventure, action, sciencefiction]      |
| Jurassic World                 | [action, adventure, sciencefiction]      |
| X-Men: The Last Stand          | [adventure, action, sciencefiction]      |
| Star Trek Into Darkness        | [action, adventure, sciencefiction]      |
| Iron Man 2                     | [adventure, action, sciencefiction]      |
| The Incredible Hulk            | [sciencefiction, action, adventure]      |
| Ant-Man                        | [sciencefiction, action, adventure]      |
| X2                             | [adventure, action, sciencefiction]      |

**Perhitungan nilai *Recommender system precision* film Guardians of the Galaxy:**

$$
\text{Recommender system precision:} = \frac{10}{10} = 1
$$

## 7. Kesimpulan

Proyek ini berhasil mengembangkan sistem rekomendasi berbasis konten untuk dataset Film TMDB. Dengan pendekatan Content-Based Filtering,
model mampu memberikan rekomendasi relevan berdasarkan metadata film dengan proses perhitungan ***IMDB's Weighted Rating*** serta penggunaan Cosine Similarity dan Linear Similarity.

**Hasil Relevansi Algoritma Model:**
$$ \text{Cosine Similarity} > \text{Linear Similarity} $$

Meskipun memang dibuat pula model dengan algoritma Linear Similarity, tetapi model menunjukan hasil yang kurang relevan. Sehingga model algoritma Cosine Similarity menjadi
model yang lebih relevan dibandingkan hasil model Linear Similarity. Tentu Hal ini juga bisa terjadi dikarenakan adanya **Tahapan Improvisasi** sesuai dengan penjelasan step-step pada laporan ini.

### Menjawab Problem Statements

1. **Bagaimana cara membuat model sistem rekomendasi yang relevan dengan preferensi pengguna?**  
   Berdasarkan implementasi model Content-Based Filtering, sistem rekomendasi berhasil dibuat menggunakan metadata film seperti genre, cast, crew, keywords, dan overview. Pendekatan ini memanfaatkan algoritma cosine similarity untuk menentukan relevansi antar film. Dengan demikian, solusi ini mampu memberikan rekomendasi yang sesuai dengan preferensi pengguna berdasarkan kesamaan atribut film yang ada.

2. **Bagaimana cara menggunakan metadata film seperti cast, credits, keywords, crew, dan overview untuk memberikan rekomendasi film yang relevan berbasis konten untuk menentukan genre-genre yang tepat?**  
   Metadata seperti genre dan overview memiliki peran utama dalam sistem rekomendasi ini. Representasi numerik metadata dilakukan menggunakan TF-IDF Vectorizer untuk teks dan encoding untuk atribut kategoris seperti `cast` dan `crew`. Hasil analisis menunjukkan bahwa metadata `genre` dan `overview` menjadi fitur paling signifikan dalam menentukan kualitas rekomendasi, sesuai dengan hasil evaluasi menggunakan pemodelan ulang sehingga dapat terkomeperasi hasil rekomendasi secara subjective terhadap genre film, pun nilai perhitungan *Recommender system precision* menunjukkan ke akuratan rekomendasi film tersebut terhadap genre acuan.

---

### Menjawab Pencapaian Goals

1. **Mengembangkan sistem rekomendasi berbasis konten untuk memberikan rekomendasi film yang relevan sesuai dengan masing-masing preferensi pengguna.**  
   Sistem rekomendasi berbasis konten telah dikembangkan menggunakan metode Content-Based Filtering. Algoritma cosine similarity digunakan untuk menghitung tingkat kesamaan antar film, menghasilkan rekomendasi Top-10 film berdasarkan metadata film yang digunakan. Evaluasi model menunjukkan bahwa sistem mampu memberikan rekomendasi film dengan genre yang relevan bagi pengguna berdasarkan preferensi awal mereka, serta berdasarkan nilai perhitungan *Recommender system precision*.

2. **Menganalisis genres dari fitur-fitur seperti overview, cast, keywords, crew, serta credits film dalam menentukan kualitas rekomendasi.**  
   Analisis menunjukkan bahwa genre memiliki pengaruh signifikan terhadap relevansi rekomendasi. Metadata seperti `cast`, `keywords`, dan `crew` juga memberikan kontribusi penting, terutama dalam kombinasi dengan genre dan overview. Dengan pendekatan ini, sistem mampu memberikan hasil rekomendasi dengan tingkat presisi yang baik, sesuai dengan evaluasi menggunakan pemodelan ulang sehingga dapat terkomeperasi hasil rekomendasi secara subjective, serta nilai perhitungan *Recommender system precision* yang telah dilakukan pada notebook.

---

### Dampak Solusi Terhadap Business Understanding

1. **Peningkatan Pengalaman Pengguna**  
   Sistem rekomendasi yang dikembangkan berhasil meningkatkan pengalaman pengguna dengan memberikan rekomendasi film yang sesuai dengan preferensi mereka. Hal ini memungkinkan pengguna menemukan film favorit dengan lebih efisien.

2. **Optimalisasi Metadata**  
   Pemanfaatan metadata yang kaya seperti overview, genre, dan cast telah membuktikan efektivitasnya dalam memberikan rekomendasi personal. Sistem ini tidak hanya memberikan hasil yang relevan tetapi juga membuka peluang untuk pengembangan fitur tambahan berdasarkan metadata yang lebih kompleks.

3. **Peningkatan Retensi dan Kepuasan Pengguna**  
   Dengan memberikan rekomendasi yang relevan, sistem ini diharapkan dapat meningkatkan retensi pengguna pada platform streaming film. Pengguna yang mendapatkan rekomendasi yang sesuai cenderung lebih puas dan kembali menggunakan layanan.

---
### Referensi Jurnal Terkait

- [1] Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.  
  Studi ini memberikan tinjauan menyeluruh tentang berbagai pendekatan sistem rekomendasi, termasuk Content-Based Filtering.

- [2] Xiao, L., et al. (2020). "Improving Movie Recommendation Systems Using Metadata-Based Content Filtering." *Journal of Intelligent Information Systems*, 54(3), 456-475.  
  Penelitian ini menyoroti bagaimana metadata seperti genre dan pemeran meningkatkan akurasi rekomendasi.

- [3] Kumar, R., & Gupta, V. (2019). "Textual Features and Their Role in Movie Recommendation Systems." *International Journal of Data Science*, 7(2), 78-92.  
  Jurnal ini membahas pentingnya fitur tekstual seperti deskripsi dalam menentukan relevansi film.
