# ============================================================
# PRODIGY INFOTECH - Machine Learning Internship
# Task 03: SVM - Image Classification (Dogs vs Cats)
# Dataset: Microsoft Cats and Dogs (PetImages)
# Platform: Google Colab
# ============================================================

# ─────────────────────────────────────────
# 1. IMPORT LIBRARIES
# ─────────────────────────────────────────
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from google.colab import files
import zipfile
import cv2
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("  PRODIGY INFOTECH - ML Task 03")
print("  Image Classification - Dogs vs Cats (SVM)")
print("=" * 55)
print("\n✅ All libraries imported successfully!")

# ─────────────────────────────────────────
# 2. UPLOAD DATASET
# ─────────────────────────────────────────
print("\n📂 Please upload your PetImages zip file...")
uploaded = files.upload()

# Get the uploaded filename
zip_filename = list(uploaded.keys())[0]
print(f"\n📦 Extracting {zip_filename}...")

with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
    zip_ref.extractall('PetImages_data')
print("✅ Extraction complete!")

# ─────────────────────────────────────────
# 3. FIND CORRECT FOLDER PATH
# ─────────────────────────────────────────
# Auto-detect Cat and Dog folders
base_path = 'PetImages_data'
for root, dirs, files_list in os.walk(base_path):
    if 'Cat' in dirs and 'Dog' in dirs:
        base_path = root
        break

cat_dir = os.path.join(base_path, 'Cat')
dog_dir = os.path.join(base_path, 'Dog')

print(f"\n📁 Cat folder: {cat_dir}")
print(f"📁 Dog folder: {dog_dir}")

# ─────────────────────────────────────────
# 4. LOAD & PREPROCESS IMAGES
# ─────────────────────────────────────────
IMG_SIZE  = 64     # Resize all images to 64x64
MAX_EACH  = 1000   # 1000 cats + 1000 dogs = 2000 total

print(f"\n🖼️ Loading images...")
print(f"   Image size    : {IMG_SIZE}x{IMG_SIZE}")
print(f"   Total images  : {MAX_EACH * 2} ({MAX_EACH} cats + {MAX_EACH} dogs)")

X = []
y = []

def load_images(folder, label, max_count):
    count = 0
    for filename in os.listdir(folder):
        if count >= max_count:
            break
        if filename.endswith('.jpg') or filename.endswith('.jpeg'):
            img_path = os.path.join(folder, filename)
            try:
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    X.append(img.flatten())
                    y.append(label)
                    count += 1
            except:
                continue
    print(f"   ✅ Loaded {count} {'Cat' if label==0 else 'Dog'} images")

load_images(cat_dir, 0, MAX_EACH)  # 0 = Cat
load_images(dog_dir, 1, MAX_EACH)  # 1 = Dog

X = np.array(X)
y = np.array(y)

print(f"\n✅ Dataset ready!")
print(f"   Total samples : {len(X)}")
print(f"   Cats (0)      : {np.sum(y == 0)}")
print(f"   Dogs (1)      : {np.sum(y == 1)}")

# ─────────────────────────────────────────
# 5. EDA — SAMPLE IMAGES
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
fig.suptitle('Prodigy InfoTech — Task 03: Sample Images (Dogs vs Cats)',
             fontsize=14, fontweight='bold', color='#3a0ca3')

cat_indices = np.where(y == 0)[0][:5]
for i, idx in enumerate(cat_indices):
    axes[0, i].imshow(X[idx].reshape(IMG_SIZE, IMG_SIZE, 3))
    axes[0, i].set_title('Cat 🐱', fontsize=11)
    axes[0, i].axis('off')

dog_indices = np.where(y == 1)[0][:5]
for i, idx in enumerate(dog_indices):
    axes[1, i].imshow(X[idx].reshape(IMG_SIZE, IMG_SIZE, 3))
    axes[1, i].set_title('Dog 🐶', fontsize=11)
    axes[1, i].axis('off')

plt.tight_layout()
plt.savefig('sample_images.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Sample images plot saved!")

# Class Distribution
fig2, ax = plt.subplots(figsize=(6, 5))
ax.bar(['Cats 🐱', 'Dogs 🐶'], [np.sum(y == 0), np.sum(y == 1)],
       color=['#f72585', '#4361ee'], edgecolor='white', linewidth=1.5)
ax.set_title('Prodigy InfoTech — Task 03: Class Distribution',
             fontweight='bold', color='#3a0ca3')
ax.set_ylabel('Number of Images')
for i, v in enumerate([np.sum(y == 0), np.sum(y == 1)]):
    ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Class distribution plot saved!")

# ─────────────────────────────────────────
# 6. NORMALIZE & SPLIT DATA
# ─────────────────────────────────────────
X_normalized = X / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X_normalized, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n📂 Data Split:")
print(f"   Training set : {X_train.shape[0]} images (80%)")
print(f"   Testing set  : {X_test.shape[0]} images (20%)")

# ─────────────────────────────────────────
# 7. PCA — DIMENSIONALITY REDUCTION
# ─────────────────────────────────────────
print(f"\n🔧 Applying PCA...")
n_components = 100
pca = PCA(n_components=n_components, random_state=42)
X_train_pca = pca.fit_transform(X_train)
X_test_pca  = pca.transform(X_test)
explained   = np.sum(pca.explained_variance_ratio_) * 100
print(f"   Components        : {n_components}")
print(f"   Variance explained: {explained:.2f}%")

# ─────────────────────────────────────────
# 8. FEATURE SCALING
# ─────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_pca)
X_test_scaled  = scaler.transform(X_test_pca)
print(f"\n✅ Feature scaling done!")

# ─────────────────────────────────────────
# 9. TRAIN SVM MODEL
# ─────────────────────────────────────────
print(f"\n🤖 Training SVM model (2-3 minutes)...")
svm_model = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
svm_model.fit(X_train_scaled, y_train)
print(f"\n✅ SVM model trained successfully!")

# ─────────────────────────────────────────
# 10. PREDICTIONS & EVALUATION
# ─────────────────────────────────────────
y_pred   = svm_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 45)
print("  📊 MODEL PERFORMANCE")
print("=" * 45)
print(f"  Accuracy : {accuracy*100:.2f}%")
print("=" * 45)
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Cat 🐱', 'Dog 🐶']))

# ─────────────────────────────────────────
# 11. RESULT VISUALIZATIONS
# ─────────────────────────────────────────
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6))
fig3.suptitle('Prodigy InfoTech — Task 03: Model Results',
              fontsize=14, fontweight='bold', color='#3a0ca3')

# Confusion Matrix
cm   = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['Cat 🐱', 'Dog 🐶'])
disp.plot(ax=axes3[0], cmap='Blues', colorbar=False)
axes3[0].set_title(f'Confusion Matrix\nAccuracy: {accuracy*100:.2f}%')

# PCA Visualization
axes3[1].scatter(X_train_pca[y_train==0, 0], X_train_pca[y_train==0, 1],
                 alpha=0.4, color='#f72585', s=15, label='Cat 🐱')
axes3[1].scatter(X_train_pca[y_train==1, 0], X_train_pca[y_train==1, 1],
                 alpha=0.4, color='#4361ee', s=15, label='Dog 🐶')
axes3[1].set_title('PCA Feature Space')
axes3[1].set_xlabel('Principal Component 1')
axes3[1].set_ylabel('Principal Component 2')
axes3[1].legend()
axes3[1].grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig('model_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Model results plot saved!")

# ─────────────────────────────────────────
# 12. SAMPLE PREDICTIONS
# ─────────────────────────────────────────
fig4, axes4 = plt.subplots(2, 5, figsize=(18, 8))
fig4.suptitle('Prodigy InfoTech — Task 03: Sample Predictions',
              fontsize=14, fontweight='bold', color='#3a0ca3')

label_names   = {0: 'Cat 🐱', 1: 'Dog 🐶'}
sample_indices = np.random.choice(len(X_test), 10, replace=False)

for i, idx in enumerate(sample_indices):
    row = i // 5
    col = i % 5
    axes4[row, col].imshow(X_test[idx].reshape(IMG_SIZE, IMG_SIZE, 3))
    actual    = label_names[y_test[idx]]
    predicted = label_names[y_pred[idx]]
    correct   = y_test[idx] == y_pred[idx]
    color     = 'green' if correct else 'red'
    axes4[row, col].set_title(f'A: {actual}\nP: {predicted}',
                               color=color, fontsize=9)
    axes4[row, col].axis('off')

plt.tight_layout()
plt.savefig('predictions.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Sample predictions plot saved!")

# ─────────────────────────────────────────
# 13. DOWNLOAD OUTPUT FILES
# ─────────────────────────────────────────
print("\n📥 Downloading output files...")
files.download('sample_images.png')
files.download('class_distribution.png')
files.download('model_results.png')
files.download('predictions.png')

# ─────────────────────────────────────────
# 14. FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 55)
print("  📊 FINAL SUMMARY")
print("=" * 55)
print(f"  Model         : Support Vector Machine (SVM)")
print(f"  Kernel        : RBF")
print(f"  Total Images  : {len(X)}")
print(f"  Training Set  : {X_train.shape[0]} images")
print(f"  Testing Set   : {X_test.shape[0]} images")
print(f"  PCA Components: {n_components}")
print(f"  Accuracy      : {accuracy*100:.2f}%")
print("=" * 55)
print("\n✅ Task 03 Complete!")
print("   → sample_images.png")
print("   → class_distribution.png")
print("   → model_results.png")
print("   → predictions.png")
