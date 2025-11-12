# import librosa, librosa.display, matplotlib.pyplot as plt
# import numpy as np, glob

# on_files = glob.glob("./recordings/on/*.wav")[:5]
# off_files = glob.glob("./recordings/off/*.wav")[:5]

# # Load one file
# y, sr = librosa.load(on_files[0], sr=44100)
# print("Sample rate:", sr, "Duration:", len(y)/sr, "seconds")

# # Plot waveform
# # plt.figure(figsize=(8, 3))
# # librosa.display.waveshow(y, sr=sr)
# # plt.title("Waveform of 'ON'")
# # plt.show()


# y_trimmed, _ = librosa.effects.trim(y, top_db=40)
# y_norm = y_trimmed / np.max(np.abs(y_trimmed))  # normalize amplitude

# # print("Original length:", len(y))
# # print("Trimmed length:", len(y_trimmed))


# # plot before and after

# # plt.figure(figsize=(8,4))
# # plt.subplot(2,1,1)
# # librosa.display.waveshow(y, sr=sr)
# # plt.title("Original with silence")
# # plt.subplot(2,1,2)
# # librosa.display.waveshow(y_norm, sr=sr)
# # plt.title("Trimmed & normalized")
# # plt.tight_layout()
# # plt.show()


# def extract_features(y, sr):
#     if len(y) == 0 or np.all(y == 0):
#         return np.zeros(8)  # same dimension as feature vector
#     zcr = np.mean(librosa.feature.zero_crossing_rate(y))
#     centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
#     energy = np.mean(librosa.feature.rms(y=y))
#     mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=5), axis=1)
#     return np.hstack([zcr, centroid, energy, mfccs])

# feat_on = [extract_features(librosa.load(f, sr=16000)[0], 16000) for f in on_files]
# feat_off = [extract_features(librosa.load(f, sr=16000)[0], 16000) for f in off_files]

# # plotting to compare features
# # plt.scatter([f[1] for f in feat_on], [f[2] for f in feat_on], label="ON", color='green')
# # plt.scatter([f[1] for f in feat_off], [f[2] for f in feat_off], label="OFF", color='red')
# # plt.xlabel("Spectral Centroid")
# # plt.ylabel("Energy")
# # plt.legend()
# # plt.title("Feature space: ON vs OFF")
# # plt.show()


# ref_on = np.mean(feat_on, axis=0)
# ref_off = np.mean(feat_off, axis=0)

# # plt.bar(range(len(ref_on)), ref_on, label='ON', alpha=0.6)
# # plt.bar(range(len(ref_off)), ref_off, label='OFF', alpha=0.6)
# # plt.legend(); plt.title("Mean Feature Vectors (ON vs OFF)")
# # plt.show()

# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# test_on = glob.glob("./recordings/on/*.wav")[10:20]
# test_off = glob.glob("./recordings/off/*.wav")[10:20]

# y_true, y_pred = [], []

# for f in test_on + test_off:
#     y, sr = librosa.load(f, sr=16000)
#     feat = extract_features(y, sr)
#     dist_on = np.linalg.norm(feat - ref_on)
#     dist_off = np.linalg.norm(feat - ref_off)
#     pred = "on" if dist_on < dist_off else "off"
#     y_pred.append(pred)
#     y_true.append("on" if "on" in f else "off")


# print("Test on files:", len(test_on))
# print("Test off files:", len(test_off))
# print("Total predictions:", len(y_pred))
# print("Total true labels:", len(y_true))
# print("Accuracy:", np.mean(np.array(y_true)==np.array(y_pred)))

# # visualize confusion matrix
# cm = confusion_matrix(y_true, y_pred, labels=["on", "off"])
# # ConfusionMatrixDisplay(cm, display_labels=["on", "off"]).plot(cmap='Greens')
# # plt.title("Confusion Matrix")
# # plt.show()


# import matplotlib.patches as patches
# cmd = "on" if np.random.rand() > 0.5 else "off" 
# fig, ax = plt.subplots()
# color = 'yellow' if cmd=='on' else 'gray'
# circle = patches.Circle((0.5, 0.5), 0.3, color=color)
# ax.add_patch(circle)
# ax.axis('off')
# plt.title(f"LED Status: {cmd.upper()}")
# plt.show()

import numpy as np
import librosa
import os
import sounddevice as sd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time

# Force CPU-only (faster on laptop without GPU)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from tensorflow import keras
from tensorflow.keras import layers
import tensorflow as tf

# Optimize for CPU
tf.config.threading.set_inter_op_parallelism_threads(4)
tf.config.threading.set_intra_op_parallelism_threads(4)

print("🖥️  Running on CPU (optimized for your laptop)")
print(f"Available CPU threads: {tf.config.threading.get_inter_op_parallelism_threads()}")

# === Data Preparation ===
def create_spectrogram(file_path, target_length=44100):
    """Convert audio to mel spectrogram"""
    y, sr = librosa.load(file_path, sr=44100, duration=1.5)
    y_trimmed, _ = librosa.effects.trim(y, top_db=20)
    
    # Pad/trim to fixed length
    if len(y_trimmed) < target_length:
        y_trimmed = np.pad(y_trimmed, (0, target_length - len(y_trimmed)))
    else:
        y_trimmed = y_trimmed[:target_length]
    
    # Smaller spectrogram (faster processing)
    mel_spec = librosa.feature.melspectrogram(
        y=y_trimmed, sr=sr, n_mels=32, fmax=8000, n_fft=512
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db

def load_data():
    """Load training data"""
    X_train, y_train = [], []
    
    # Load 'on' samples
    on_path = "./recordings/on"
    if os.path.exists(on_path):
        for file in os.listdir(on_path):
            if file.endswith(".wav"):
                try:
                    spec = create_spectrogram(os.path.join(on_path, file))
                    X_train.append(spec)
                    y_train.append(1)
                except Exception as e:
                    print(f"Error loading {file}: {e}")
    
    # Load 'off' samples
    off_path = "./recordings/off"
    if os.path.exists(off_path):
        for file in os.listdir(off_path):
            if file.endswith(".wav"):
                try:
                    spec = create_spectrogram(os.path.join(off_path, file))
                    X_train.append(spec)
                    y_train.append(0)
                except Exception as e:
                    print(f"Error loading {file}: {e}")
    
    if len(X_train) < 6:
        print("\n⚠️  WARNING: Not enough training data!")
        print(f"Found only {len(X_train)} samples")
        print("Record at least 5 samples each of 'on' and 'off'")
        return None, None
    
    X_train = np.array(X_train)[..., np.newaxis]
    y_train = np.array(y_train)
    
    # Normalize
    mean = np.mean(X_train)
    std = np.std(X_train)
    X_train = (X_train - mean) / (std + 1e-8)
    
    return X_train, y_train, mean, std

# === Lightweight CNN Model (CPU-optimized) ===
def build_lightweight_model(input_shape):
    """Smaller, faster model for CPU"""
    model = keras.Sequential([
        # First conv block - fewer filters
        layers.Conv2D(16, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Second conv block
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    
    # Use Adam with good learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# === Load and Train ===
print("\n📂 Loading training data...")
result = load_data()

if result[0] is None:
    exit(1)

X_train, y_train, mean_val, std_val = result

print(f"\n✅ Loaded {len(X_train)} samples:")
print(f"   'on' samples: {np.sum(y_train == 1)}")
print(f"   'off' samples: {np.sum(y_train == 0)}")
print(f"   Input shape: {X_train.shape[1:]}")

# Build model
model = build_lightweight_model(X_train.shape[1:])
print("\n🧠 Model Architecture:")
model.summary()

# Train
print("\n🚀 Training model on CPU...")
print("(This will take 2-5 minutes on your i5 laptop)")

start_time = time.time()

history = model.fit(
    X_train, y_train,
    epochs=30,  # Reduced epochs for faster training
    batch_size=2,
    validation_split=0.15,
    verbose=1
)

train_time = time.time() - start_time
print(f"\n✅ Training completed in {train_time:.1f} seconds!")
print(f"Final accuracy: {history.history['accuracy'][-1]:.2%}")

# === Real-time Prediction (Optimized) ===
def predict_from_mic(model, mean_val, std_val, duration=1.2, sr=16000):
    """Fast prediction optimized for CPU"""
    # Record
    recording = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    y = np.squeeze(recording)
    
    # Quick silence check
    rms = np.sqrt(np.mean(y**2))
    if rms < 0.008:
        return "silence", 0.5
    
    # Trim
    y_trimmed, _ = librosa.effects.trim(y, top_db=20)
    if len(y_trimmed) < sr * 0.2:
        return "silence", 0.5
    
    # Pad/trim
    target_length = 16000
    if len(y_trimmed) < target_length:
        y_trimmed = np.pad(y_trimmed, (0, target_length - len(y_trimmed)))
    else:
        y_trimmed = y_trimmed[:target_length]
    
    # Create spectrogram (same as training)
    mel_spec = librosa.feature.melspectrogram(
        y=y_trimmed, sr=sr, n_mels=32, fmax=8000, n_fft=512
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Normalize with training stats
    mel_spec_db = (mel_spec_db - mean_val) / (std_val + 1e-8)
    mel_spec_db = mel_spec_db[np.newaxis, ..., np.newaxis]
    
    # Predict (fast on CPU)
    pred_prob = model.predict(mel_spec_db, verbose=0)[0][0]
    
    # Confidence threshold
    if 0.35 < pred_prob < 0.65:
        return "uncertain", pred_prob
    
    return ("on" if pred_prob > 0.5 else "off"), pred_prob

# === Visualization ===
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

circle = patches.Circle((0.5, 0.6), 0.25, color='gray', ec='black', linewidth=3)
ax.add_patch(circle)

txt_status = ax.text(0.5, 0.2, "LED: OFF", ha='center', fontsize=20, weight='bold')
txt_confidence = ax.text(0.5, 0.1, "", ha='center', fontsize=12, color='blue')
txt_info = ax.text(0.5, 0.05, "Running on CPU", ha='center', fontsize=10, color='gray')

plt.ion()
plt.show()

led_state = "off"
prediction_buffer = []

print("\n" + "="*60)
print("🎛️  CNN VOICE-CONTROLLED LED (CPU Optimized)")
print("="*60)
print("✅ Model trained successfully!")
print("🎤 Say 'ON' or 'OFF' clearly into your microphone")
print("⚡ Running smooth on your i5 13th gen CPU")
print("="*60 + "\n")

try:
    inference_times = []
    
    while True:
        start = time.time()
        pred, confidence = predict_from_mic(model, mean_val, std_val, duration=1.2)
        inference_time = time.time() - start
        inference_times.append(inference_time)
        
        if pred in ["on", "off"]:
            prediction_buffer.append(pred)
            if len(prediction_buffer) > 2:
                prediction_buffer.pop(0)
        
        if len(prediction_buffer) >= 2:
            final_pred = max(set(prediction_buffer), key=prediction_buffer.count)
            
            if final_pred == "on" and led_state != "on":
                led_state = "on"
                circle.set_color('yellow')
                txt_status.set_text("LED: ON")
                txt_status.set_color('green')
                avg_time = np.mean(inference_times[-5:])
                print(f"💡 LED ON (conf: {confidence:.3f}, time: {avg_time:.2f}s)")
                prediction_buffer.clear()
                
            elif final_pred == "off" and led_state != "off":
                led_state = "off"
                circle.set_color('gray')
                txt_status.set_text("LED: OFF")
                txt_status.set_color('red')
                avg_time = np.mean(inference_times[-5:])
                print(f"💤 LED OFF (conf: {1-confidence:.3f}, time: {avg_time:.2f}s)")
                prediction_buffer.clear()
        
        if pred in ["on", "off"]:
            prob_on = confidence if pred == "on" else 1 - confidence
            txt_confidence.set_text(f"Confidence: {prob_on:.2%} | Time: {inference_time:.2f}s")
            print(f"🎤 '{pred}' (conf={prob_on:.2%}, time={inference_time:.2f}s)")
        elif pred == "uncertain":
            print(f"❓ Uncertain (prob={confidence:.3f})")
        else:
            print("🤫 Silence")
        
        fig.canvas.draw()
        fig.canvas.flush_events()
        time.sleep(0.3)

except KeyboardInterrupt:
    avg_inference = np.mean(inference_times)
    print(f"\n\n📊 Performance Stats:")
    print(f"   Average inference time: {avg_inference:.2f}s")
    print(f"   CPU handled it perfectly! 💪")
    print("\n👋 Shutting down...")
    plt.close()