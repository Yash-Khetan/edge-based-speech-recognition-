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

print("🚀 SVM Voice-Controlled LED (Simple & Fast)")
print("="*60)

# === Configuration ===
SR = 22050  # Lower sample rate = faster processing
DURATION = 1.5
N_MFCC = 13  # Standard for speech recognition

# === Feature Extraction ===
def extract_features(file_path):
    """Extract MFCC features from audio file"""
    try:
        # Load audio
        y, sr = librosa.load(file_path, sr=SR, duration=DURATION)
        
        # Remove silence
        y_trimmed, _ = librosa.effects.trim(y, top_db=20)
        
        if len(y_trimmed) < sr * 0.2:  # Too short
            return None
        
        # Extract MFCCs (Mel-frequency cepstral coefficients)
        mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=N_MFCC)
        
        # Statistical features: mean, std, min, max
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        mfcc_min = np.min(mfcc, axis=1)
        mfcc_max = np.max(mfcc, axis=1)
        
        # Combine into feature vector
        features = np.concatenate([mfcc_mean, mfcc_std, mfcc_min, mfcc_max])
        
        return features
        
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

def extract_features_from_audio(audio_data, sr):
    """Extract features from live audio (numpy array)"""
    try:
        # Remove silence
        y_trimmed, _ = librosa.effects.trim(audio_data, top_db=20)
        
        if len(y_trimmed) < sr * 0.2:
            return None
        
        # Extract MFCCs
        mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=N_MFCC)
        
        # Statistical features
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
    
    print("\n📂 Loading training data...")
    
    # Load 'on' samples
    on_path = "./recordings/on"
    on_count = 0
    if os.path.exists(on_path):
        for file in os.listdir(on_path):
            if file.endswith(".wav"):
                features = extract_features(os.path.join(on_path, file))
                if features is not None:
                    X_train.append(features)
                    y_train.append(1)
                    on_count += 1
    
    # Load 'off' samples
    off_path = "./recordings/off"
    off_count = 0
    if os.path.exists(off_path):
        for file in os.listdir(off_path):
            if file.endswith(".wav"):
                features = extract_features(os.path.join(off_path, file))
                if features is not None:
                    X_train.append(features)
                    y_train.append(0)
                    off_count += 1
    
    print(f"✅ Loaded {on_count} 'on' samples")
    print(f"✅ Loaded {off_count} 'off' samples")
    print(f"📊 Total: {len(X_train)} samples")
    
    if len(X_train) < 4:
        print("\n⚠️ ERROR: Need at least 4 total samples (2 per word minimum)")
        return None, None
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    return X_train, y_train

# === Train SVM Model ===
def train_svm(X_train, y_train):
    """Train SVM classifier"""
    print("\n🧠 Training SVM model...")
    start_time = time.time()
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    # Train SVM with RBF kernel
    model = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        probability=True  # Enable probability estimates
    )
    model.fit(X_scaled, y_train)
    
    train_time = time.time() - start_time
    
    # Cross-validation score
    if len(X_train) >= 5:
        cv_scores = cross_val_score(model, X_scaled, y_train, cv=min(3, len(X_train)//2))
        print(f"✅ Training completed in {train_time:.2f} seconds")
        print(f"📊 Cross-validation accuracy: {np.mean(cv_scores):.1%} (+/- {np.std(cv_scores):.1%})")
    else:
        print(f"✅ Training completed in {train_time:.2f} seconds")
        print(f"⚠️ Too few samples for cross-validation")
    
    # Training accuracy
    train_accuracy = model.score(X_scaled, y_train)
    print(f"📈 Training accuracy: {train_accuracy:.1%}")
    
    return model, scaler

# === Voice Activity Detection ===
def has_speech(audio, sr):
    """Simple speech detection - LESS STRICT"""
    rms = np.sqrt(np.mean(audio**2))
    if rms < 0.005:  # LOWERED threshold
        return False
    
    # Check for sustained energy - LESS STRICT
    energy = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    high_energy_ratio = np.sum(energy > np.mean(energy) * 0.2) / len(energy)
    
    return high_energy_ratio > 0.1  # LOWERED threshold

# === Real-time Prediction ===
def predict_from_mic(model, scaler):
    """Record audio and predict"""
    # Record
    recording = sd.rec(int(DURATION * SR), samplerate=SR, channels=1, dtype='float32')
    sd.wait()
    audio = np.squeeze(recording)
    
    # Check for speech
    if not has_speech(audio, SR):
        return "silence", 0.5
    
    # Extract features
    features = extract_features_from_audio(audio, SR)
    
    if features is None:
        return "silence", 0.5
    
    # Normalize and predict
    features_scaled = scaler.transform([features])
    
    # Get prediction and confidence
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    confidence = np.max(probabilities)
    
    # Uncertainty threshold - MORE LENIENT
    if confidence < 0.5:  # LOWERED from 0.6
        return "uncertain", confidence
    
    return ("on" if prediction == 1 else "off"), confidence

# === Main Program ===

# Load data
X_train, y_train = load_training_data()

if X_train is None:
    print("\n❌ Cannot proceed without training data!")
    exit(1)

print(f"\n📊 Feature vector size: {X_train.shape[1]} dimensions")

# Train model
model, scaler = train_svm(X_train, y_train)

# === Visualization Setup ===
fig, ax = plt.subplots(figsize=(10, 7))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

circle = patches.Circle((0.5, 0.65), 0.28, color='gray', ec='black', linewidth=4)
ax.add_patch(circle)

txt_status = ax.text(0.5, 0.25, "LED: OFF", ha='center', fontsize=28, weight='bold', color='red')
txt_confidence = ax.text(0.5, 0.15, "", ha='center', fontsize=14, color='blue')
txt_buffer = ax.text(0.5, 0.08, "", ha='center', fontsize=12, color='green')
txt_info = ax.text(0.5, 0.02, f"SVM Model | SR: {SR}Hz", 
                   ha='center', fontsize=10, color='gray')

plt.ion()
plt.show()

led_state = "off"
# NO BUFFER - INSTANT RESPONSE

print("\n" + "="*70)
print("🎙️  SVM VOICE-CONTROLLED LED - READY!")
print("="*70)
print("✅ Model trained with SVM (super fast!)")
print("🎤 Speak clearly: 'ON' or 'OFF'")
print("⚡ INSTANT MODE - No buffering!")
print("🔊 Make sure your microphone is working!")
print("="*70 + "\n")

try:
    inference_times = []
    
    while True:
        print("🎤 Listening...", end=" ", flush=True)
        start = time.time()
        
        pred, confidence = predict_from_mic(model, scaler)
        inference_time = time.time() - start
        inference_times.append(inference_time)
        
        # Handle prediction - INSTANT, NO BUFFER
        if pred in ["on", "off"]:
            print(f"[{pred.upper()}] conf={confidence:.0%} time={inference_time:.2f}s")
            
            # Update display
            txt_confidence.set_text(f"Heard: '{pred.upper()}' (confidence: {confidence:.0%})")
            txt_buffer.set_text("")
            
            # INSTANT LED SWITCH
            if pred == "on" and led_state != "on":
                led_state = "on"
                circle.set_color('yellow')
                txt_status.set_text("LED: ON 💡")
                txt_status.set_color('lime')
                print(f"\n{'='*70}")
                print(f"💡💡💡 LED TURNED ON! 💡💡💡")
                print(f"{'='*70}\n")
                
            elif pred == "off" and led_state != "off":
                led_state = "off"
                circle.set_color('darkgray')
                txt_status.set_text("LED: OFF")
                txt_status.set_color('red')
                print(f"\n{'='*70}")
                print(f"⚫ LED TURNED OFF")
                print(f"{'='*70}\n")
        
        elif pred == "uncertain":
            print(f"[UNCERTAIN] conf={confidence:.0%}")
            txt_confidence.set_text(f"Uncertain (confidence: {confidence:.0%})")
            txt_buffer.set_text("")
        
        else:  # silence - LESS CHATTY
            # Don't print every silence, just update display
            txt_confidence.set_text("🎤 Ready...")
            txt_buffer.set_text("")
        
        fig.canvas.draw()
        fig.canvas.flush_events()
        
        # Shorter wait for faster response
        time.sleep(0.3)

except KeyboardInterrupt:
    avg_inference = np.mean(inference_times)
    print(f"\n\n📊 Performance Stats:")
    print(f"   Average inference time: {avg_inference:.2f}s")
    print(f"   Model type: SVM with MFCC features")
    print(f"   Feature dimensions: {X_train.shape[1]}")
    print("\n👋 Shutting down...")
    plt.close()