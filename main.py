import os
import glob
import time
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from huggingface_hub import snapshot_download
import string

class HandSignRecognition:
    """
    A class to recognize hand gestures using a pre-trained model and manage word building.
    """
    def __init__(self, language="english"):
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.language = language.lower()
        self.spelled_word = []
        self.last_detected_letter = None
        self.last_detection_time = time.time()
        self.word_completion_threshold = 2.0

        # Labels for the model output
        self.asl_labels = list(string.ascii_uppercase) + ['space', 'del', 'nothing']
        self.model = None
        self.model_ready = False
        self.load_model()

    def _build_model(self, model_path):
        """Builds and loads weights into the TensorFlow model from a specified path."""
        inputs = tf.keras.layers.Input(shape=(63, 1), name="input")
        x = tf.keras.layers.Conv1D(64, 3, activation='relu')(inputs)
        x = tf.keras.layers.MaxPooling1D(2)(x)
        x = tf.keras.layers.Conv1D(128, 3, activation='relu')(x)
        x = tf.keras.layers.MaxPooling1D(2)(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.4)(x)
        outputs = tf.keras.layers.Dense(29, activation='softmax')(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        model.load_weights(model_path, by_name=True)
        return model

    def load_model(self):
        if self.model_ready:
            return

        try:
            print(" Downloading ASL model...")
            local_repo_path = snapshot_download(repo_id="ademaulana/CNN-ASL-Alphabet-Sign-Recognition")
            h5_files = glob.glob(os.path.join(local_repo_path, '**', '*.h5'), recursive=True)
            if not h5_files:
                raise FileNotFoundError("No .h5 weights file found after download.")
            weights_file_path = h5_files[0]
            print(f" Found weights file: {os.path.basename(weights_file_path)}")

            self.model = self._build_model(weights_file_path)
            self.model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            self.model_ready = True
            print("🎉 Model loaded successfully!")
        except Exception as e:
            print(f" Error loading model: {e}")
            self.model_ready = False

    def recognize_gesture(self, hand_landmarks):
        try:
            if not self.model_ready: 
                return None
            
            raw_landmarks = []
            for landmark in hand_landmarks.landmark:
                raw_landmarks.extend([landmark.x, landmark.y, landmark.z])
            
            relative_landmarks = [val - raw_landmarks[i % 3] for i, val in enumerate(raw_landmarks)]
            max_abs_val = max(map(abs, relative_landmarks))
            if max_abs_val == 0: 
                return None
            
            normalized_landmarks = [val / max_abs_val for val in relative_landmarks]
            input_data = np.array(normalized_landmarks).reshape(1, 63, 1)
            
            predictions = self.model.predict(input_data, verbose=0)
            predicted_index = np.argmax(predictions)
            confidence = predictions[0][predicted_index]
            predicted_letter = self.asl_labels[predicted_index]
            
            if confidence > 0.70:
                return predicted_letter
            return None
        except Exception as e:
            print(f" Error in recognize_gesture: {e}")
            return None

if __name__ == "__main__":
    recognizer = HandSignRecognition()
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = recognizer.hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            letter = recognizer.recognize_gesture(results.multi_hand_landmarks[0])
            if letter:
                cv2.putText(frame, f"Prediction: {letter}", (10, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Hand Sign Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): 
            break

    cap.release()
    cv2.destroyAllWindows()
