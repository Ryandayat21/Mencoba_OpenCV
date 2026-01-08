"""Gesture Recognition System dengan Audio Feedback"""
import cv2
import numpy as np
from keras.models import load_model
from pygame import mixer

# ==================== CONFIG ====================
SOUND_FILES = {0: "Selamat.wav", 1: "Berjuang.wav", 2: "sukses.wav", 3: "Hidup jokowi sound meme.wav"}
CONFIDENCE_THRESHOLD = 0.8
IMG_SIZE = 224
# ================================================

def play_sound(class_index):
    """Putar suara berdasarkan kelas"""
    if file := SOUND_FILES.get(class_index):
        try:
            mixer.music.load(file)
            mixer.music.play()
        except Exception as e:
            print(f"✗ Error: {e}")

def main():
    # Setup
    mixer.init()
    np.set_printoptions(suppress=True)
    model = load_model("keras_model.h5", compile=False)
    class_names = open("labels.txt").readlines()
    camera = cv2.VideoCapture(0)
    
    print("✓ Ready! Tekan 'q' untuk keluar\n")
    
    last_class = -1
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret: break
            
            # Preprocessing & Prediksi
            img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            img_array = np.asarray(img, dtype=np.float32).reshape(1, IMG_SIZE, IMG_SIZE, 3)
            normalized = (img_array / 127.5) - 1
            prediction = model.predict(normalized, verbose=0)
            
            idx = np.argmax(prediction)
            confidence = prediction[0][idx]
            label = class_names[idx].strip()
            
            # Deteksi & Suara
            if confidence > CONFIDENCE_THRESHOLD:
                print(f"Terdeteksi: {label} ({confidence*100:.1f}%)")
                if idx != last_class:
                    play_sound(idx)
                    last_class = idx
            else:
                last_class = -1
            
            # Display
            cv2.putText(frame, f"{label} ({confidence*100:.1f}%)", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Gesture Recognition", frame)
            
            if cv2.waitKey(1) & 0xFF in [ord('q'), 27]: break
    
    except KeyboardInterrupt:
        print("\n✗ Dihentikan")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("✓ Selesai")

if __name__ == "__main__":
    print("="*40 + "\nGesture Recognition\n" + "="*40 + "\n")
    main()