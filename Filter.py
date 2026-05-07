import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def apply_spatial_filters(image_path):
    # 1. Baca citra
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"❌ Citra tidak ditemukan di: {image_path}")

    # Konversi ke grayscale agar filter spasial bekerja konsisten
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Mean Filter (Rata-rata)
    # Menggunakan kernel 5x5
    mean_filtered = cv2.blur(gray, (5, 5))

    # 3. Gaussian Filter
    # Kernel 5x5, sigmaX=0 (otomatis dihitung dari ukuran kernel)
    gaussian_filtered = cv2.GaussianBlur(gray, (5, 5), sigmaX=0)

    # 4. Median Filter
    # Ukuran kernel harus ganjil (5)
    median_filtered = cv2.medianBlur(gray, 5)

    # 5. Sharpening Filter (Kernel konvolusi eksplisit)
    sharpen_kernel = np.array([[ 0, -1,  0],
                               [-1,  5, -1],
                               [ 0, -1,  0]], dtype=np.float32)
    # Gunakan CV_64F dulu agar tidak terjadi clipping saat konvolusi
    sharpened = cv2.filter2D(gray, cv2.CV_64F, sharpen_kernel)
    sharpened = cv2.convertScaleAbs(sharpened)  # Kembalikan ke uint8 [0-255]

    # 6. Laplacian Filter (Deteksi tepi/second derivative)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_abs = cv2.convertScaleAbs(laplacian)  # Ambil nilai absolut & scale ke 0-255

    # 7. Visualisasi hasil
    titles = ['Original (Grayscale)', 'Mean Filter (5x5)', 'Gaussian Filter (5x5)',
              'Median Filter (5)', 'Sharpening Filter', 'Laplacian Filter']
    images = [gray, mean_filtered, gaussian_filtered, median_filtered, sharpened, laplacian_abs]

    plt.figure(figsize=(12, 8))
    for i in range(6):
        plt.subplot(2, 3, i + 1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i], fontsize=10)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

# ========================
# Cara Menggunakan:
# Ganti 'sample.jpg' dengan path citra Anda.
# ========================
if __name__ == "__main__":
    # Contoh: gunakan citra apa saja di folder yang sama
    IMAGE_PATH = "buah.jpeg"  # ⚠️ Ganti dengan path citra Anda
    
    # Opsional: buat citra dummy jika file tidak ada (untuk testing)
    if not os.path.exists(IMAGE_PATH):
        print(f"⚠️ File '{IMAGE_PATH}' tidak ditemukan. Membuat citra uji coba...")
        dummy = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(dummy, (50, 50), (200, 200), 255, -1)
        cv2.circle(dummy, (128, 128), 40, 128, -1)
        cv2.imwrite(IMAGE_PATH, dummy)

    apply_spatial_filters(IMAGE_PATH)