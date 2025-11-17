import cv2
import numpy as np
import matplotlib.pyplot as plt

# clear all; close all;
# Python'da bu, bir dosyanın başlangıcında gereksizdir, ancak plot'ların sonunda plt.show()
# ve plot'ların kapatılması gereklidir.

# [A,map] = imread('Cicek.jpg');
# OpenCV varsayılan olarak BGR olarak okur. MATLAB ile tutarlı olması için RGB'ye çeviriyoruz.
try:
    img_bgr = cv2.imread('Cicek.jpg')
    if img_bgr is None:
        raise FileNotFoundError(f"'{'Cicek.jpg'}' dosyası bulunamadı.")
    
    A = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
except Exception as e:
    print(f"Hata: Görüntü yüklenemedi. Lütfen 'Cicek.jpg' dosyasının mevcut olduğundan emin olun.")
    print(e)
    # Hata durumunda, sadece kodu göstermek için örnek bir görüntü oluşturabiliriz
    # ancak kullanıcı sadece çeviri istediği için durdurmak daha uygun.
    # Eğer bu satır çalışırsa, kodun geri kalanı çalışır ancak kullanıcı bir görüntü sağlamalıdır.
    A = None # Hata durumunda A None kalır.

if A is not None:
    # R=A(:,:,1); G=A(:,:,2); B=A(:,:,3);
    # NumPy dilimleme ile kanal ayırma.
    R = A[:, :, 0]
    G = A[:, :, 1]
    B = A[:, :, 2]

    # I = rgb2gray(A);
    # Matlab fonk (OpenCV karşılığı)
    I = cv2.cvtColor(A, cv2.COLOR_RGB2GRAY)

    # --- Gri Ölçekli Dönüşümler ---

    # I1=0.299*R+0.587*G+0.114*B;
    # Ağırlıklı ortalama yöntemi (PAL)
    # float64 ile hesaplama yapıp, sonuçları [0, 255] aralığına klipsleyip uint8'e dönüştürme
    I1 = (0.299 * R.astype(np.float64) + 0.587 * G.astype(np.float64) + 0.114 * B.astype(np.float64))
    I1 = np.clip(I1, 0, 255).astype(np.uint8)

    # I2=(1/3)*R+(1/3)*G+(1/3)*B;
    # Aritmetik ortalama
    I2 = (1/3.0) * (R.astype(np.float64) + G.astype(np.float64) + B.astype(np.float64))
    I2 = np.clip(I2, 0, 255).astype(np.uint8)

    # --- Maksimum Değer ve Eşikleme (Thresholding) ---

    # M = cat(3, R, G, B);
    # MaxMatrix = max(M, [], 3);
    # Her pikselin RGB kanallarındaki maksimum değeri bulma
    MaxMatrix = np.maximum.reduce([R, G, B])
    
    # Esik=150;
    Esik = 150

    # for i=1:596, for j=1:400, ... end, end
    # Binary image (Python'da vektörize işlemlerle daha hızlı yapılır)
    # MaxMatrix > Esik ifadesi boolean bir dizi döndürür.
    # Bunu 255 ile çarpıp uint8'e çevirmek, true (1) olanları 255, false (0) olanları 0 yapar.
    CicekBolge = ((MaxMatrix > Esik) * 255).astype(np.uint8)

    # --- Görüntüleri Görüntüleme (Plotlama) ---

    # MATLAB'daki figure() fonksiyonları Python'da plt.figure() ile eşleşir.
    # image() ve imshow() için plt.imshow() kullanılır.
    
    # figure(1) - Orjinal Resim
    plt.figure(1)
    plt.imshow(A)
    plt.colorbar()
    plt.title('Orjinal Resim')

    # figure(2) - R kanal
    plt.figure(2)
    plt.imshow(R, cmap='gray') # Grayscale olarak göstermek için cmap='gray'
    plt.colorbar()
    plt.title('R kanal')

    # figure(3) - G kanal (MATLAB'da figure(3) G ve B için tekrar kullanılmıştı, biz ayırıyoruz)
    plt.figure(3)
    plt.imshow(G, cmap='gray')
    plt.colorbar()
    plt.title('G kanal')

    # figure(4) - B kanal (MATLAB'daki figure(3) tekrarını figure(4) olarak düzelttik)
    plt.figure(4)
    plt.imshow(B, cmap='gray')
    plt.colorbar()
    plt.title('B kanal')

    # figure(5) - Matlab fonk (rgb2gray)
    plt.figure(5)
    plt.imshow(I, cmap='gray')
    plt.title('Matlab fonk (cv2.cvtColor)')

    # figure(6) - Ağırlıklı Ortalama PAL
    plt.figure(6)
    plt.imshow(I1, cmap='gray')
    plt.colorbar()
    plt.title('Ağırlıklı Ortalama PAL')

    # figure(7) - Aritmetik Ortalama (MATLAB'daki muhtemel I1 yerine I2 kullandık)
    plt.figure(7)
    plt.imshow(I2, cmap='gray')
    plt.colorbar()
    plt.title('Aritmetik Ortalama')

    # figure(8) - Maximum Değer
    plt.figure(8)
    plt.imshow(MaxMatrix, cmap='gray')
    plt.title('Maximum Değer')

    # figure(9) - Ağır. ortalama ve arit. ortalama fark
    # Farkı göstermek için I2'den I1'i çıkarıyoruz (Sonuç float veya int olabilir)
    fark = I2.astype(np.float64) - I1.astype(np.float64)
    plt.figure(9)
    # cmap olarak 'coolwarm' gibi bir renk haritası kullanmak farkı görselleştirmede daha iyidir.
    plt.imshow(fark, cmap='coolwarm') 
    plt.title('Ağır. ortalama ve arit. ortalama fark')
    plt.colorbar()

    # figure(10) - Binary image
    plt.figure(10)
    plt.imshow(CicekBolge, cmap='gray')
    plt.title('Binary image ')
    plt.colorbar()

    # Tüm plot'ları göstermek için
    plt.show()