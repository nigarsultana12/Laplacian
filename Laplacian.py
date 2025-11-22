import cv2 
import numpy as np 
import matplotlib.pyplot as plt 
image_path = 'Image Path' 
img = cv2.imread(image_path) 
if img is None: 
print("Error: Image not found!") 
else: 
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
laplacian_kernel = np.array([ 
[0,  1,  0], 
[1, -4,  1], 
[0,  1,  0] 
]) 
def manual_convolution(image, kernel): 
k = kernel.shape[0] 
pad = k // 2 
padded = np.pad(image, ((pad, pad), (pad, pad)), mode='constant') 
output = np.zeros_like(image, dtype=np.float64) 
for i in range(image.shape[0]): 
for j in range(image.shape[1]): 
region = padded[i:i+k, j:j+k] 
output[i, j] = np.sum(region * kernel) 
return output 
laplacian = manual_convolution(gray, laplacian_kernel) 
laplacian_abs = np.clip(np.abs(laplacian), 0, 255).astype(np.uint8) 
laplacian_color = np.stack((laplacian_abs,)*3, axis=-1) 
alpha = 0.7   
sharpened = img_rgb.astype(np.float64) - alpha * laplacian_color.astype(np.float64) 
sharpened = np.clip(sharpened, 0, 255).astype(np.uint8) 
plt.figure(figsize=(14,6)) 
plt.subplot(1,2,1) 
plt.imshow(img_rgb) 
plt.title("Original Image") 
plt.axis("off") 
plt.subplot(1,2,2) 
plt.imshow(sharpened) 
plt.title("Sharpened Image (Manual Laplacian)") 
plt.axis("off") 
plt.show() 
