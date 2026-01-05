import cv2
import numpy as np
import pyaudio
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os

# --- Configuration: Music Scale (C Major) ---
NOTES_CONFIG = [
    {"name": "DO", "freq": 261.63}, # C4
    {"name": "RE", "freq": 293.66}, # D4
    {"name": "MI", "freq": 329.63}, # E4
    {"name": "FA", "freq": 349.23}, # F4
    {"name": "SO", "freq": 392.00}, # G4
    {"name": "LA", "freq": 440.00}, # A4
    {"name": "TI", "freq": 493.88}, # B4
    {"name": "DO", "freq": 523.25}  # C5
]

class PianoTheremin:
    def __init__(self):
        self.SAMPLE_RATE = 44100
        self.CHUNK_SIZE = 2048 
        self.p = pyaudio.PyAudio()
        self.current_freq = 0.0
        self.volume = 0.0
        self.phase = 0.0
        
        self.stream = self.p.open(format=pyaudio.paFloat32,
                                  channels=1,
                                  rate=self.SAMPLE_RATE,
                                  output=True,
                                  frames_per_buffer=self.CHUNK_SIZE,
                                  stream_callback=self._audio_callback)
        self.stream.start_stream()

    def _audio_callback(self, in_data, frame_count, time_info, status):
        if self.volume < 0.01:
            data = np.zeros(frame_count, dtype=np.float32)
        else:
            t = (np.arange(frame_count) + self.phase) / self.SAMPLE_RATE
            
            # Piano-like timbre
            wave = np.sin(2 * np.pi * self.current_freq * t)
            wave += 0.5 * np.sin(2 * np.pi * (self.current_freq * 2.0) * t) 
            wave += 0.25 * np.sin(2 * np.pi * (self.current_freq * 3.0) * t) 
            wave += 0.1 * np.sin(2 * np.pi * (self.current_freq * 4.0) * t) 
            
            tremolo = 1.0 + 0.05 * np.sin(2 * np.pi * 6.0 * t) 
            final_signal = (wave / 1.85) * self.volume * tremolo
            
            self.phase += frame_count
            data = final_signal.astype(np.float32)

        return (data.tobytes(), pyaudio.paContinue)

    def update_synth(self, freq, vol):
        self.current_freq = freq
        self.volume = max(0.0, min(1.0, vol))

    def close(self):
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)
]

def draw_hand_skeleton(frame, hand_landmarks, width, height):
    # Draw Lines
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        start = hand_landmarks[start_idx]
        end = hand_landmarks[end_idx]
        start_point = (int(start.x * width), int(start.y * height))
        end_point = (int(end.x * width), int(end.y * height))
        cv2.line(frame, start_point, end_point, (255, 255, 0), 2)
    
    # Draw Joints
    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        cv2.circle(frame, (x, y), 5, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)

def get_index_finger_tip(hand_landmarks):
    """
    Returns (x, y) of the INDEX FINGER TIP (Landmark #8).
    This allows the user to 'point' at notes.
    """
    index_tip = hand_landmarks[8]
    return index_tip.x, index_tip.y

def draw_music_grid(frame, width, height, active_note_idx=None, volume_level=0.0):
    num_notes = len(NOTES_CONFIG)
    zone_width = width / num_notes
    overlay = frame.copy()
    
    for i, note in enumerate(NOTES_CONFIG):
        x_start = int(i * zone_width)
        x_end = int((i + 1) * zone_width)
        is_active = (active_note_idx == i)
        
        cv2.line(frame, (x_end, 0), (x_end, height), (80, 80, 80), 1)
        
        if is_active:
            cv2.rectangle(overlay, (x_start, 0), (x_end, height), (100, 200, 255), -1)
            bar_height_px = int(height * volume_level)
            bar_top_y = height - bar_height_px
            cv2.rectangle(frame, (x_start, bar_top_y), (x_end, height), (0, 150, 255), -1)
        
        text_x = int(x_start + (zone_width / 2) - 15)
        text_y = height - 30
        cv2.putText(frame, note["name"], (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    model_path = 'hand_landmarker.task'
    if not os.path.exists(model_path):
        url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
        urllib.request.urlretrieve(url, model_path)
    
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    piano = PianoTheremin()
    
    print("VISION PIANO - FINGER TRACKING MODE")
    print("POINT with your INDEX FINGER to play!")
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)
        
        target_freq = piano.current_freq
        target_vol = 0.0
        active_note_index = -1
        
        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]
            
            draw_hand_skeleton(frame, hand_landmarks, width, height)
            
            # --- GET INDEX FINGER TIP ---
            tip_x, tip_y = get_index_finger_tip(hand_landmarks)
            
            # Draw a Target on the finger tip
            cx, cy = int(tip_x * width), int(tip_y * height)
            cv2.circle(frame, (cx, cy), 15, (0, 0, 255), 2) # Red ring
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1) # Red dot
            
            # Pitch
            safe_x = max(0.0, min(1.0, tip_x))
            note_index = int(safe_x * len(NOTES_CONFIG))
            note_index = min(note_index, len(NOTES_CONFIG) - 1)
            active_note_index = note_index
            target_freq = NOTES_CONFIG[note_index]["freq"]
            
            # Volume
            safe_y = max(0.0, min(1.0, tip_y))
            if safe_y > 0.9:
                target_vol = 0.0
            else:
                target_vol = np.interp(safe_y, [0.0, 0.9], [1.0, 0.0])

        draw_music_grid(frame, width, height, active_note_index, target_vol)
        piano.update_synth(target_freq, target_vol)

        cv2.imshow("Vision Piano - Finger Focus", frame)
        if (cv2.waitKey(1) & 0xFF) == ord('q'): break

    piano.close()
    detector.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()