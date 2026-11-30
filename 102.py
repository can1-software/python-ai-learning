from operator import truediv
import torch

# Yapay Zekâ İçin Matematik
# 2.1 Scalar
# Scalar, tek bir sayısal değeri ifade eder.
temperature = 25
weight = 85.5
age = 29
learning_rate = 0.001
# Bunların hepsi scalar

# tensor(5) => Sclar
# tensor([5]) => Vektor














#*********************************
# 2.7 Element-wise Operations (Eleman bazlı işlemler)
# toplama, çıkarma, çarpma vektörel olarak görüldü

#**************************************
# 2.8 Dot Product (Nokta Çarpımı)
# Elemanların çarpılır sonra toplanması

a = torch.tensor([2, 3, 4])
b = torch.tensor([5, 6, 7])

print(torch.dot(a, b)) # (2*5) + (3*6) + (4*7) = 56
print((a * b).sum())

#*********************************************
# 2.9 Matrix Multiplication (Matris Çarpımı)
a = torch.tensor([
    [1, 2]
    [3, 4]
])

b = torch.tensor([
    [5, 6]
    [7, 8]
])

result = a @ b
# (1*5) + (2*7) = 19

print(result)
print(result.shape)
# tensor([[19, 22],
#         [43, 50]])

# torch.Size([2, 2])

# Not = Matris çarpımlarında shape kuralı var
# Birinci matris sütun sayısı, ikinci matrisin satır sayısına eşit olmalı
# Mesala (2, 3) * (3, 4) = burada 3 ve 3 olarak aynı 

#********************************************************
# 2. Transpose (Transpoz / Matrisin Devrilmesi)
# Bir matrisin sütunlarını satır, sütunlarını sayı yapmaktır.
a = torch.tensor([
    [1, 2, 3]
    [4, 5, 6]
])

result = a.T # 1.yol
result = a.t() # 2.yol
result = a.transpose(0, 1) # 3.yol
# Hepsi aynı

print(result)
tensor([
    [1, 4]
    [2, 5]
    [3, 6]
])

print(a.shape) # torch.Size([2, 3])
print(result.shape) # torch.Size([3, 2])

#************************************************
# 2.11 Vector Magnitude ve Norm (Vektör Uzunluğu ve Norm)

# L1 Norm = Mutlak değerlerin toplamı
# L2 Norm = Kareler toplamının karekökü
# l∞ Norm = En büyük mutlak değer

v = torch.tensor([4, 3])

print(torch.linalg.vector_norm(v, ord=1)) # 4+3 = tensor(7.)
print(torch.linalg.vector_norm(v, ord=2)) # sqrt(4² + 3²) = sqrt(25) = tensor(5.)
print(torch.linalg.vector_norm(v, ord=float("inf"))) # tensor(4.)

#****************************************************
# 2.12 Cosine Similarity (Kösinüs Benzerliği)
# İki vektörün birbirine ne kadar benzediğine bakar, tabi bunu aralarındaki açıya odaklanır

a = [3, 4]
b = [6, 8]

# Adım 1 - Dot Product = (3*6) + (4*8) = 50

# Adım 2 - L2 Normleri
# l2 a = sqrt(3² + 4²) = sqrt(25) = 5
# l2 b = sqrt(6² + 8²) = sqrt(100) = 10

# Adım 3 - Cosine Similarity = 50 / (5 * 10) = 1

# Soru:
import torch
import torch.nn.functional as F

a = torch.tensor([3.0, 4.0])
b = torch.tensor([6.0, 8.0])

similarity = F.cosine_similarity(a, b, dim=0)

print(similarity) # tensor(1.)
print(similarity.shape) # torch.Size([])

#******************************************************
# 2.13 Matematik Fonksiyonlar
# Bu normal bildiğimiz matematik o yüzden geçtim

#*************************************************
# 2.14 Function Graphs (Fonksiyon Grafikleri)
import torch
import matplotlib.pyplot as plt

x = torch.tensor([-3, -2, -1, 0, 1, 2, 3])

y = x ** 2

print(y)

plt.plot(x.tolist(), y.tolist(), marker="o")
plt.xlabel("x")
plt.ylabel("f(x)")  
plt.grid(True)
plt.show()

# tensor([9, 4, 1, 0, 1, 4, 9])

#**************************************************
# 2.15 Slope (Eğim)
# Bir fonksiyonun girdisi değiştiğinde çıktısının ne kadar değiştiğini gösterir

x1= 2
y1 = 10

x2 = 6
y2 = 2

slope = (y2 - y1) / (x2 - x1)
# -8 / 4 = -2

#*************************************************
# 2.16 Derivative (Türev)

x = torch.tensor(2.0, requires_grad=True)

y = x ** 3

y.backward()

print(y.item()) # 2 ** 3 = 8
print(x.grad.item()) #12
# Neden 12
# tensor üzeri 3 demiş
# o 3 kopyalanıp başa gelir ve tepedeki 3 - 1 yapılıp 2 olur 
# yani 3 * 2² = 12

#******************************************************
# 2.17 Partial Derivative (Kısmi Türev)
# Normal türev bir önceki derste öğrendim fakat 
# Partial Derivative (Kısmı Türev) yani birden fazla değişken varsa ?
# Aslında öncekinin aynısı

import torch 

weight = torch.tensor(1.0, requires_grad=True)
bias = torch.tensor(5.0, requires_grad=True)

loss = (weight - 3) ** 2 + (bias - 2) ** 2

loss.backward()
# burada mesala bias için verilen gerçek formül bias -2 olduğundan
# 2 * (bias - 2) = (2*5) (2*-2) = 6

print(loss.item()) # (1-3) ** 2 + (5-3) ** 2 = 13
print(weight.grad.item()) #  -4.0
print(bias.grad.item()) # 6.0

#**********************************************************
# 2.18 Gradient (Gradyan)
# Aslında çarpı 2 yapmak

x = torch.tensor(
    [3.0, 4.0]
    required_grad=True
)

result = (x**2).sum()

result.backward()

print(result) # tensor(25.,)
print(x.grad) # tensor([6., 8])
print(x.grad.shape) # tensor.Size([2])

#********************************************
# 2.19 Chain Rule (Zincir Kuralı)
x = torch.tensor(3.0, requires_grad=True)

a = x * 2
y = a ** 2

y.backward()

print(y.item()) # 36.0
print(x.grad.item()) # 24.0
# BUNU PEK ANLAMADIM
 
#********************************************
# 2.20 




































































# 2.18 Gradient(Gradyan)
# Kendi içindekilerin 2 ile çarpılması

x = torch.tensor(
    [3.0, 4.0],
    requires_grad=True
)

result = (x ** 2).sum()

result.backward()

print(result) # tensor(25)
print(x.grad) # tensor([6., 8.])
print(x.grad.shape) # tensor.Size([2])

#*********************************************





