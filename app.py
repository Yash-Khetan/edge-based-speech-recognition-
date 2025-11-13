import numpy as np
import librosa
import os
import sounddevice as sd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import joblib

print("🚀 SVM Voice-Controlled LED with Numbers!")
print("="*60)

# === Configuration ===
SR = 22050
DURATION = 1.5
N_MFCC = 13

# === Feature Extraction ===
def extract_features(file_path):
    """Extract MFCC features from audio file"""
    try:
        y, sr = librosa.load(file_path, sr=SR, duration=DURATION)
        y_trimmed, _ = librosa.effects.trim(y, top_db=20)
        
        if len(y_trimmed) < sr * 0.2:
            return None
        
        mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=N_MFCC)
        
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        mfcc_min = np.min(mfcc, axis=1)
        mfcc_max = np.max(mfcc, axis=1)
        
        features = np.concatenate([mfcc_mean, mfcc_std, mfcc_min, mfcc_max])
        return features
        
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

def extract_features_from_audio(audio_data, sr):
    """Extract features from live audio"""
    try:
        y_trimmed, _ = librosa.effects.trim(audio_data, top_db=20)
        
        if len(y_trimmed) < sr * 0.2:
            return None
        
        mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=N_MFCC)
        
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        mfcc_min = np.min(mfcc, axis=1)
        mfcc_max = np.max(mfcc, axis=1)
        
        features = np.concatenate([mfcc_mean, mfcc_std, mfcc_min, mfcc_max])
        return features
        
    except Exception as e:
        print(f"Error: {e}")
        return None

# === Load Training Data ===
def load_training_data():
    """Load and extract features from training files"""
    X_train = []
    y_train = []
    
    # Map: folder name -> class label
    commands = {
        'on': 0,
        'off': 1,
        'one': 2,
        'two': 3,
        'three': 4
    }
    
    print("\n📂 Loading training data...")
    
    for command, label in commands.items():
        folder_path = f"./recordings/{command}"
        count = 0
        
        if os.path.exists(folder_path):
            for file in os.listdir(folder_path):
                if file.endswith(".wav"):
                    features = extract_features(os.path.join(folder_path, file))
                    if features is not None:
                        X_train.append(features)
                        y_train.append(label)
                        count += 1
            print(f"✅ Loaded {count} '{command}' samples")
        else:
            print(f"⚠️ Folder './recordings/{command}' not found - skipping")
    
    print(f"📊 Total: {len(X_train)} samples")
    
    if len(X_train) < 4:
        print("\n⚠️ ERROR: Need at least 4 total samples")
        return None, None
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    return X_train, y_train

# === Train SVM Model ===
def train_svm(X_train, y_train):
    """Train SVM classifier"""
    print("\n🧠 Training SVM model...")
    start_time = time.time()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    model = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        probability=True,
        decision_function_shape='ovr'  # One-vs-rest for multi-class
    )
    model.fit(X_scaled, y_train)
    
    train_time = time.time() - start_time
    
    if len(X_train) >= 5:
        cv_scores = cross_val_score(model, X_scaled, y_train, cv=min(3, len(X_train)//2))
        print(f"✅ Training completed in {train_time:.2f} seconds")
        print(f"📊 Cross-validation accuracy: {np.mean(cv_scores):.1%} (+/- {np.std(cv_scores):.1%})")
    else:
        print(f"✅ Training completed in {train_time:.2f} seconds")
    
    train_accuracy = model.score(X_scaled, y_train)
    print(f"📈 Training accuracy: {train_accuracy:.1%}")
    
    return model, scaler

# === Voice Activity Detection ===
def has_speech(audio, sr):
    """Simple speech detection"""
    rms = np.sqrt(np.mean(audio**2))
    if rms < 0.005:
        return False
    
    energy = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    high_energy_ratio = np.sum(energy > np.mean(energy) * 0.2) / len(energy)
    
    return high_energy_ratio > 0.1

# === Real-time Prediction ===
def predict_from_mic(model, scaler):
    """Record audio and predict"""
    recording = sd.rec(int(DURATION * SR), samplerate=SR, channels=1, dtype='float32')
    sd.wait()
    audio = np.squeeze(recording)
    
    if not has_speech(audio, SR):
        return "silence", 0.5
    
    features = extract_features_from_audio(audio, SR)
    
    if features is None:
        return "silence", 0.5
    
    features_scaled = scaler.transform([features])
    
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    confidence = np.max(probabilities)
    
    if confidence < 0.5:
        return "uncertain", confidence
    
    # Map prediction to command
    commands = {0: 'on', 1: 'off', 2: 'one', 3: 'two', 4: 'three'}
    return commands.get(prediction, "unknown"), confidence

# === Main Program ===

# Load data
X_train, y_train = load_training_data()

if X_train is None:
    print("\n❌ Cannot proceed without training data!")
    print("\n📝 Expected folder structure:")
    print("   ./recordings/on/")
    print("   ./recordings/off/")
    print("   ./recordings/one/")
    print("   ./recordings/two/")
    print("   ./recordings/three/")
    exit(1)

print(f"\n📊 Feature vector size: {X_train.shape[1]} dimensions")

# Train model
model, scaler = train_svm(X_train, y_train)

# === Visualization Setup ===
fig, ax = plt.subplots(figsize=(11, 8))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

circle = patches.Circle((0.5, 0.65), 0.28, color='gray', ec='black', linewidth=4)
ax.add_patch(circle)

txt_status = ax.text(0.5, 0.25, "LED: OFF", ha='center', fontsize=28, weight='bold', color='red')
txt_confidence = ax.text(0.5, 0.15, "", ha='center', fontsize=14, color='blue')
txt_command = ax.text(0.5, 0.08, "", ha='center', fontsize=12, color='green')
txt_info = ax.text(0.5, 0.02, f"SVM Model | 5 Commands: ON/OFF/1/2/3", 
                   ha='center', fontsize=10, color='gray')

plt.ion()
plt.show()

led_state = "off"

# LED color mapping
LED_COLORS = {
    'on': 'yellow',
    'off': 'darkgray',
    'one': 'red',
    'two': 'blue',
    'three': 'lime'
}

LED_LABELS = {
    'on': 'LED: ON 💡',
    'off': 'LED: OFF',
    'one': 'LED: ONE (Red) 🔴',
    'two': 'LED: TWO (Blue) 🔵',
    'three': 'LED: THREE (Green) 🟢'
}

print("\n" + "="*70)
print("🎙️  MULTI-COMMAND VOICE-CONTROLLED LED!")
print("="*70)
print("✅ Model trained with 5 commands")
print("🎤 Available commands:")
print("   'ON'    → Yellow LED 💛")
print("   'OFF'   → Gray LED ⚫")
print("   'ONE'   → Red LED 🔴")
print("   'TWO'   → Blue LED 🔵")
print("   'THREE' → Green LED 🟢")
print("⚡ INSTANT response - No buffering!")
print("="*70 + "\n")

try:
    inference_times = []
    
    while True:
        print("🎤 Listening...", end=" ", flush=True)
        start = time.time()
        
        pred, confidence = predict_from_mic(model, scaler)
        inference_time = time.time() - start
        inference_times.append(inference_time)
        
        # Handle prediction
        if pred in LED_COLORS.keys():
            print(f"[{pred.upper()}] conf={confidence:.0%} time={inference_time:.2f}s")
            
            # Update display
            txt_confidence.set_text(f"Heard: '{pred.upper()}' (confidence: {confidence:.0%})")
            txt_command.set_text(f"Last command: {pred.upper()}")
            
            # INSTANT LED CHANGE
            if led_state != pred:
                led_state = pred
                circle.set_color(LED_COLORS[pred])
                txt_status.set_text(LED_LABELS[pred])
                
                # Color-coded status text
                if pred == 'on':
                    txt_status.set_color('gold')
                elif pred == 'off':
                    txt_status.set_color('gray')
                elif pred == 'one':
                    txt_status.set_color('red')
                elif pred == 'two':
                    txt_status.set_color('blue')
                elif pred == 'three':
                    txt_status.set_color('lime')
                
                print(f"\n{'='*70}")
                print(f"✨ LED CHANGED TO: {pred.upper()} ✨")
                print(f"{'='*70}\n")
        
        elif pred == "uncertain":
            print(f"[UNCERTAIN] conf={confidence:.0%}")
            txt_confidence.set_text(f"Uncertain (confidence: {confidence:.0%})")
            txt_command.set_text("")
        
        else:  # silence
            txt_confidence.set_text("🎤 Ready for command...")
            txt_command.set_text("")
        
        fig.canvas.draw()
        fig.canvas.flush_events()
        
        time.sleep(0.3)

except KeyboardInterrupt:
    avg_inference = np.mean(inference_times)
    print(f"\n\n📊 Performance Stats:")
    print(f"   Average inference time: {avg_inference:.2f}s")
    print(f"   Model: SVM with MFCC features")
    print(f"   Commands recognized: 5 (ON, OFF, ONE, TWO, THREE)")
    print(f"   Feature dimensions: {X_train.shape[1]}")
    print("\n👋 Shutting down...")
    plt.close()