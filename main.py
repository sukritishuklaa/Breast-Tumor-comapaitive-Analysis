import os
import gc
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import DenseNet121, MobileNetV2, EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Concatenate, Input
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from skimage.feature import graycomatrix, graycoprops
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. MACBOOK M4 GPU (METAL) SETUP
# ==========================================
gpu_devices = tf.config.list_physical_devices('GPU')
if gpu_devices:
    try:
        for gpu in gpu_devices:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ MacBook M4 GPU (Metal) active: {gpu_devices}")
    except RuntimeError as e:
        print(f"❌ GPU Error: {e}")

# ==========================================
# 2. CONFIGURATION & DATA LOADING
# ==========================================
data_dir = "dataset" 
categories = ["benign", "malignant", "normal"]
results_dir = "comparative_research_results"
os.makedirs(results_dir, exist_ok=True)

def load_data_and_extract_features(data_dir, categories):
    print("🔄 Loading BUSI images and extracting GLCM features...")
    images, labels, glcm_features = [], [], []
    
    for label, category in enumerate(categories):
        category_path = os.path.join(data_dir, category)
        if not os.path.exists(category_path): continue
        
        for file in os.listdir(category_path):
            if file.endswith(".png") and "mask" not in file:
                img_path = os.path.join(category_path, file)
                
                # Preprocessing
                img = tf.keras.preprocessing.image.load_img(img_path, target_size=(299, 299))
                img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0

                # ROI Masking
                mask_path = img_path.replace(".png", "_mask.png")
                if os.path.exists(mask_path):
                    mask = tf.keras.preprocessing.image.load_img(mask_path, target_size=(299, 299), color_mode="grayscale")
                    img_array *= (tf.keras.preprocessing.image.img_to_array(mask) / 255.0)

                # GLCM Extraction
                gray_img = (img_array[..., 0] * 255).astype(np.uint8)
                glcm = graycomatrix(gray_img, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
                glcm_features.append([
                    graycoprops(glcm, 'contrast')[0, 0],
                    graycoprops(glcm, 'energy')[0, 0],
                    graycoprops(glcm, 'homogeneity')[0, 0],
                    graycoprops(glcm, 'correlation')[0, 0]
                ])
                images.append(img_array)
                labels.append(label)

    return np.array(images), np.array(labels), np.array(glcm_features)

# Load data once for all models
images, labels, glcm_feats = load_data_and_extract_features(data_dir, categories)
X_train_img, X_test_img, X_train_glcm, X_test_glcm, y_train, y_test = train_test_split(
    images, glcm_feats, labels, test_size=0.2, random_state=42, stratify=labels
)
y_train_cat = tf.keras.utils.to_categorical(y_train, 3)
y_test_cat = tf.keras.utils.to_categorical(y_test, 3)

# ==========================================
# 3. HYBRID MODEL FACTORY
# ==========================================
def build_hybrid_model(model_name):
    input_shape = (299, 299, 3)
    if model_name == "DenseNet121":
        base = DenseNet121(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == "MobileNetV2":
        base = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    elif model_name == "EfficientNetB0":
        base = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    
    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)

    glcm_input = Input(shape=(4,), name="glcm_input")
    glcm_branch = Dense(128, activation='relu')(glcm_input)

    combined = Concatenate()([x, glcm_branch])
    combined = Dense(256, activation='relu')(combined)
    combined = Dropout(0.5)(combined)
    output = Dense(3, activation='softmax')(combined)

    return Model(inputs=[base.input, glcm_input], outputs=output)

# ==========================================
# 4. AUTOMATED TRAINING LOOP
# ==========================================
model_list = ["DenseNet121", "MobileNetV2", "EfficientNetB0"]
comparison_table = []

for name in model_list:
    print(f"\n🚀 STARTING: {name}")
    tf.keras.backend.clear_session() # Clear memory to prevent M4 GPU OOM
    
    model = build_hybrid_model(name)
    model.compile(optimizer=Adam(0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(
        [X_train_img, X_train_glcm], y_train_cat,
        validation_data=([X_test_img, X_test_glcm], y_test_cat),
        epochs=30, batch_size=16, verbose=1
    )

    # Evaluation & Metrics
    y_pred = np.argmax(model.predict([X_test_img, X_test_glcm]), axis=1)
    y_true = np.argmax(y_test_cat, axis=1)
    cm = confusion_matrix(y_true, y_pred)
    
    # Specificity Calculation
    specs = []
    for i in range(3):
        tn = np.sum(cm) - (np.sum(cm[i, :]) + np.sum(cm[:, i]) - cm[i, i])
        fp = np.sum(cm[:, i]) - cm[i, i]
        specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0)

    report = classification_report(y_true, y_pred, target_names=categories, output_dict=True)
    comparison_table.append({
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Recall (Sens)": report['macro avg']['recall'],
        "F1-Score": report['macro avg']['f1-score'],
        "Specificity": np.mean(specs)
    })

    # Save Plots
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1); plt.plot(history.history['accuracy'], label='T'); plt.plot(history.history['val_accuracy'], label='V'); plt.title(f'{name} Acc')
    plt.subplot(1, 2, 2); plt.plot(history.history['loss'], label='T'); plt.plot(history.history['val_loss'], label='V'); plt.title(f'{name} Loss')
    plt.savefig(f"{results_dir}/{name}_learning.png"); plt.close()

    # Model Cleanup
    del model
    gc.collect()

# ==========================================
# 5. FINAL REPORT
# ==========================================
df = pd.DataFrame(comparison_table)
df.to_csv(f"{results_dir}/final_comparison.csv", index=False)
print("\n✨ ALL MODELS PROCESSED ✨")
print(df)
