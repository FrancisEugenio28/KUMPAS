import cv2
import numpy as np
import pyaudio
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class VisionTheremin:
    def __init__(self):
        # --- Audio Configuration ---
        self.SAMPLE_RATE = 44100
        self.CHUNK_SIZE = 1024
        self.p = pyaudio.PyAudio()
        
        # Synthesizer State
        self.frequency = 440.0  # Start at A4
        self.volume = 0.0       # 0.0 to 1.0
        self.phase = 0.0        # Keep track of phase to prevent clicking
        
        # Smooth transition parameters (prevents audio cutting)
        self.target_frequency = 440.0
        self.target_volume = 0.0
        self.smoothing_factor = 0.15  # Lower = smoother, higher = more responsive
        
        # Start Audio Stream
        self.stream = self.p.open(format=pyaudio.paFloat32,
                                  channels=1,
                                  rate=self.SAMPLE_RATE,
                                  output=True,
                                  stream_callback=self._audio_callback)
        self.stream.start_stream()

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """
        Generates sound waves in real-time with smooth transitions.
        This runs in a separate thread to prevent audio lag during image processing.
        """
        # Exponential smoothing for smooth transitions (prevents cutting)
        self.frequency += (self.target_frequency - self.frequency) * self.smoothing_factor
        self.volume += (self.target_volume - self.volume) * self.smoothing_factor
        
        if self.volume < 0.01:
            # Output silence if volume is very low
            data = np.zeros(frame_count, dtype=np.float32)
        else:
            # Generate time array
            t = (np.arange(frame_count) + self.phase) / self.SAMPLE_RATE
            
            # Generate Sine Wave: A = Volume, f = Frequency
            samples = self.volume * np.sin(2 * np.pi * self.frequency * t)
            
            # Update phase for next chunk
            self.phase += frame_count
            data = samples.astype(np.float32)

        return (data.tobytes(), pyaudio.paContinue)

    def update_synth(self, freq, vol):
        """Update target frequency and volume (smoothing happens in audio callback)"""
        self.target_frequency = max(0, freq)  # Ensure non-negative
        self.target_volume = max(0.0, min(1.0, vol))  # Clamp between 0 and 1

    def close(self):
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()

# Hand landmark connections for drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Palm
]

def draw_hand_landmarks(frame, hand_landmarks, width, height, color):
    """Draw hand landmarks and connections on the frame"""
    # Draw connections
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        start = hand_landmarks[start_idx]
        end = hand_landmarks[end_idx]
        
        start_point = (int(start.x * width), int(start.y * height))
        end_point = (int(end.x * width), int(end.y * height))
        
        cv2.line(frame, start_point, end_point, color, 2)
    
    # Draw landmarks
    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        cv2.circle(frame, (x, y), 5, color, -1)
        cv2.circle(frame, (x, y), 7, (255, 255, 255), 1)

def get_hand_center_y(hand_landmarks):
    """Get the vertical center position of the hand (for pitch control)"""
    # Use wrist, index MCP, and pinky MCP for palm center
    wrist = hand_landmarks[0]
    index_mcp = hand_landmarks[5]
    pinky_mcp = hand_landmarks[17]
    
    palm_y = (wrist.y + index_mcp.y + pinky_mcp.y) / 3
    return palm_y

def get_hand_center_x(hand_landmarks):
    """Get the horizontal distance from left edge (for volume control)"""
    # Use wrist, index MCP, and pinky MCP for palm center
    wrist = hand_landmarks[0]
    index_mcp = hand_landmarks[5]
    pinky_mcp = hand_landmarks[17]
    
    palm_x = (wrist.x + index_mcp.x + pinky_mcp.x) / 3
    return palm_x

def is_left_hand(hand_landmarks, handedness):
    """Determine if hand is left or right based on handedness label"""
    # MediaPipe returns 'Left' or 'Right' from the camera's perspective
    # We need to flip it since the image is mirrored
    return handedness == 'Right'  # Flipped because of mirror

def main():
    # --- 1. Initialize Camera ---
    cap = cv2.VideoCapture(0)
    
    # --- 2. Download and initialize MediaPipe Hand Landmarker ---
    import urllib.request
    import os
    
    model_path = 'hand_landmarker.task'
    if not os.path.exists(model_path):
        print("Downloading hand landmarker model...")
        url = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded!")
    
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,  # Track TWO hands
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    detector = vision.HandLandmarker.create_from_options(options)
    
    # --- 3. Initialize Synthesizer ---
    theremin = VisionTheremin()
    
    print("--------------------------------------------------")
    print("VISION THEREMIN - TWO HAND MODE")
    print("Control the theremin like a real theremin:")
    print("  LEFT HAND (Blue): Volume Control")
    print("    - Higher = Louder, Lower = Quieter")
    print("  RIGHT HAND (Green): Pitch Control")
    print("    - Higher = Higher Pitch, Lower = Lower Pitch")
    print("Press 'q' to quit.")
    print("--------------------------------------------------")

    # Default values
    default_freq = 440.0
    default_vol = 0.5
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip for mirror effect (more intuitive for user)
        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process the frame with MediaPipe
        detection_result = detector.detect(mp_image)
        
        # Initialize with defaults
        target_freq = default_freq
        target_vol = default_vol
        
        left_hand_detected = False
        right_hand_detected = False
        
        # If hands are detected
        if detection_result.hand_landmarks and detection_result.handedness:
            for idx, (hand_landmarks, handedness_list) in enumerate(
                zip(detection_result.hand_landmarks, detection_result.handedness)
            ):
                # Get handedness label
                handedness_label = handedness_list[0].category_name
                
                # Determine if this is left or right hand (accounting for mirror flip)
                if handedness_label == 'Right':  # Right in camera = Left hand in reality
                    # LEFT HAND - Controls VOLUME
                    left_hand_detected = True
                    
                    # Draw in BLUE
                    draw_hand_landmarks(frame, hand_landmarks, width, height, (255, 0, 0))
                    
                    # Get vertical position (Y)
                    palm_y = get_hand_center_y(hand_landmarks)
                    palm_x = get_hand_center_x(hand_landmarks)
                    
                    # Map Height to Volume: Higher = Louder (inverted Y)
                    # Top (y=0) = Loud (1.0), Bottom (y=1) = Quiet (0.0)
                    target_vol = np.interp(palm_y, [0, 1], [1.0, 0.0])
                    
                    # Draw palm center
                    palm_x_px = int(palm_x * width)
                    palm_y_px = int(palm_y * height)
                    cv2.circle(frame, (palm_x_px, palm_y_px), 15, (255, 0, 0), -1)
                    cv2.circle(frame, (palm_x_px, palm_y_px), 18, (255, 255, 255), 2)
                    
                    # Label
                    cv2.putText(frame, "LEFT (Volume)", (palm_x_px - 60, palm_y_px - 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    
                elif handedness_label == 'Left':  # Left in camera = Right hand in reality
                    # RIGHT HAND - Controls PITCH
                    right_hand_detected = True
                    
                    # Draw in GREEN
                    draw_hand_landmarks(frame, hand_landmarks, width, height, (0, 255, 0))
                    
                    # Get vertical position (Y)
                    palm_y = get_hand_center_y(hand_landmarks)
                    palm_x = get_hand_center_x(hand_landmarks)
                    
                    # Map Height to Pitch: Higher = Higher Pitch (inverted Y)
                    # Top (y=0) = High (1000Hz), Bottom (y=1) = Low (200Hz)
                    target_freq = np.interp(palm_y, [0, 1], [1000.0, 200.0])
                    
                    # Draw palm center
                    palm_x_px = int(palm_x * width)
                    palm_y_px = int(palm_y * height)
                    cv2.circle(frame, (palm_x_px, palm_y_px), 15, (0, 255, 0), -1)
                    cv2.circle(frame, (palm_x_px, palm_y_px), 18, (255, 255, 255), 2)
                    
                    # Label
                    cv2.putText(frame, "RIGHT (Pitch)", (palm_x_px - 60, palm_y_px - 25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Display status
        status_y = 30
        if not left_hand_detected and not right_hand_detected:
            cv2.putText(frame, "Show both hands to play", (10, status_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            if left_hand_detected:
                cv2.putText(frame, f"Volume: {int(target_vol*100)}%", (10, status_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                status_y += 35
            else:
                cv2.putText(frame, "Left hand: Not detected", (10, status_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
                status_y += 35
                
            if right_hand_detected:
                cv2.putText(frame, f"Pitch: {int(target_freq)}Hz", (10, status_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Right hand: Not detected", (10, status_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        
        # Update Audio
        theremin.update_synth(target_freq, target_vol)

        # Show feed
        cv2.imshow("Vision Theremin - Two Hand Mode", frame)

        # Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    # Cleanup
    theremin.close()
    detector.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()