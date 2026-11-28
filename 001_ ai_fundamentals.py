# AI

# 1.2 Machine Learning
# Makine Öğrenimi, bilgisayarın kuralları doğrudan programcı tarafından değil de verilen örüntüler halinde öğrenmesi

# weight, modelin eğitim verilerinden öğrendiği sayısal değerdir.

# 1.3 Deep Learning
# Deep Learning, çok katmanlı yapay sinir ağları kullanarak verilerden karmaşık 
# ilişkiler öğrenen Machine Learning yöntemidir

# Neutral Network, yapay sinir ağı 
# Layer, katman
# Neuron, nöron

# YAPAY SİNİR AĞLARI ÇALIŞMA MANTIĞI
# Input Layer, girdi
# Hidden Layers , gizli katmanlar
# Output Layer, çıktı

# Input Layerlar, hidden layers ile birleşerek çıktıyı oluşturur.

# Mini Test: Deep Learning kısmında Deep temel olarak neyi ifade eder?
# Yapay sinir ağlarının birden fazla öğrenebilir işlem katmanı içermesini

#*******************************************************
# 1.5 Supervised Learning (Denetimli Öğrenme)
# Bir öğretmenin soruları ve cevapları vererek öğrenciyi eğitmesi gibi
# Mesala Feature("You won a prize", "Hello, John")
# Label("spam", "normal") aradaki örüntüyü anlamaya çalışır

# Mini Test => Bir yapay zeka modelinde 20.000 tane hayvan fotoğrafı veriliyor 
# ve her fotonun yanında hangi hayvana ait olduğu yazılıyor
# Bu hangi öğrenme yöntemidir? (Supervised Learning)

#*********************************************************
# 1.6 Unsupervised Learning (Denetimsiz Öğrenme)
# Bu sefer doğru cevaplar verilmeden sadece veri ile öğrenme yöntemidir.

# Clustering (Kümeleme)
# 

from sklearn.cluster import KMeans

customers = [
    [50],
    [950],
    [70],
    [850],
    [450],
    [480]
]

model = KMeans(n_clusters=3, random_state=42)
# n_clusters=3 Üç grup oluştur demekmiş
# random_state = belli bir sırayla gelmesi için

model.fit(customers)
# verileri öğren

print(model.labels_)
# Her müşterinin ait olduğu grup

print(model.cluster_centers_)
# Grupların merkez değerleri (ortalaması)

#**********************************************************
# 1.7 Self-Supervised Learning (Kendinden Denetimli Öğrenme)
# Eğitimde Kullancılacak doğru cevapların kendisinden oluşturulduğu öğrenme yöntemidir.
# Mesala I love girdi ise doğru cevap label ne olabilir mesala learning olabilir 
# Model tahmini English olabilir fakat doğru cevap Python olabilir.
# Tahmin ile gerçek cevabın karşılaştırılması

text = "I love learning Python"

words = text.split()

for i in range(1, len(words)):
    feature = " ".join(words[:i])
    label = words[i]

    print(f"I: {i}, Input: {feature} | Label: {label}")

#******************************************************
# 1.8 Reinforcement Learning (Pekiştirmeli Öğrenme)
# Mesala puan kazanma ve puan kaybetme yoluyla öğrenme şeklidir

#*****************************************************
# 1.9 Dataset, Sample, Feature ve Label
# Dataset => veri seti (Aşağıdakilerin bütününe deniyor)
# Sample => örnek (Kaç tane örnek verildiği) # 4 Örnek
# Feature => Modelin kullandığı girdi bilgisi (m2, oda, yaş) # 3 Feature
# Label => Modelin çıkartmasını istediğimiz sonuç (fiyat) # her örnek için tek label

X = [
    [80, 2, 10],
    [120, 3, 5],
    [150, 4, 2],
    [200, 5, 1]
]

y = [150000, 250000, 350000, 450000]

print("Sample sayısı: ", len(X))
print("Feature sayısı: ", len(X[0]))
print("İlk örneğin özellikleri: ", X[0])
print("İlk örneğin label değeri: ", y[0])

# Shape (Boyut) Mantığı
# X mesala [4, 3], y mesala [4, ] 

#*****************************************************
# Classification ve Regression
# Classification => kategori olarak tahmin eder
# Regression => sayısal olarak tahmin eder

# Binary Clasification => İki sınıflı sınıflandırma (spam, normal)
# Multi-class Classification => İkiden fazla sınıf arasından seçim (kuş, kaplumbağa, sincap)

def classification(probability):
    return "Spam" if probability >= 0.5 else "Normal"

def regression(size):
    return size * 2000

#****************************************
# 1.11 Model Parameters ve Hyperparameters
# Parameter, model eğitim aşamasında öğrenir
# Hyperparameter, geliştirici eğitim için belirler

# Parameter, weight ve bias
# Hyperparameter, (learning rate, epoch, batch size, hidden layers, hidden size)
# Learning Rate, parametrenin hangi adım büyüklüğü ile güncelleneceği
# Epoch, eğitim verilerinin üzerinden kaç defa geçileceği
# Batch size, bir eğitim alanında kaç tane örneğin inceleneceği
# Hidden Layers, gizli katman sayısı
# Hidden size, gizli katmandaki birim sayısı

learning_rate = 0.5
epochs = 5

# Model parameter
weight = 0.0

target = 10

for epoch in range(epochs):
    error = target - weight
    weight = weight + learning_rate * error

    print(f"Epoch {epoch + 1}: {weight}")

#****************************************************
# 1.12 Training ve Inference
# Training, modelin eğitilmesi
# Inference, öğrenilen bilgilerin kullanılması

def train(sizes, prices):
    weight = sum(prices) / sum(sizes)
    return weight


def predict(size, weight):
    return size * weight


sizes = [50, 100, 150]
prices = [100, 200, 300]

weight = train(sizes, prices)

print("Öğrenilen weight:", weight)

print(predict(120, weight))
print(predict(200, weight))
print(predict(250, weight))

#*************************************
# 1.13 
weight = 3
bias = 2

def predict(x):
    return x * weight + bias

print(predict(6))
print(predict(10))
print(predict(100))

# Dikkat et! Eğitim verilerinde 6, 10 ve 100 değerleri bulunmuyordu.
# Ancak model, öğrendiği ilişkiyi kullanarak bu yeni girdiler için tahmin üretebiliyor.
# Buna Generalization (Genelleme) denir. Modelin daha önce görmediği verilerde de başarılı olabilmesidir.

# Proje: Ev fiyatı tahmin sistemi
1️⃣ Geleneksel programlama
traditional_predict(size) isimli bir fonksiyon oluştur.

Metrekare fiyatını sabit olarak 2000 kabul et ve evin fiyatını hesapla.
2️⃣ Machine Learning
train(X, y) isimli bir fonksiyon oluştur. Eğitim verilerinden weight değerini hesapla ve döndür.

Ardından predict(size, weight) isimli bir fonksiyon oluşturarak öğrenilen parametre üzerinden tahmin yap.
3️⃣ Modelleri karşılaştır
Her iki yöntemi de 120 m² büyüklüğündeki bir ev için çalıştır.

X = [50, 100, 150, 200]
y = [150000, 300000, 450000, 600000]

def tradional_predict(size):
    return size * 2000

def train(X, y):
    return sum(y) / sum(X)

def predict(size):
    return size * weight

size = 120
weight = train(X, y)

print("Genenelsel tahmin: ", tradional_predict(size))
print("Öğrenilen weight: ", weight)
print("ML tahmini: ", predict(size))













