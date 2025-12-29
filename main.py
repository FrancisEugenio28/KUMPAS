import cv2
import numpy as np
import pyaudio
import math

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
        
        # Start Audio Stream
        self.stream = self.p.open(format=pyaudio.paFloat32,
                                  channels=1,
                                  rate=self.SAMPLE_RATE,
                                  output=True,
                                  stream_callback=self._audio_callback)
        self.stream.start_stream()

    def _audio_callback(self, in_data, frame_count, time_info, status):
        """
        Generates sound waves in real-time. 
        This runs in a separate thread to prevent audio lag during image processing.
        """
        if self.volume < 0.05:
            # Output silence if volume is too low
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
        self.frequency = freq
        self.volume = vol

    def close(self):
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()

def main():
    # --- 1. Initialize Camera ---
    # Index 0 is the default Webcam.
    cap = cv2.VideoCapture(0)
    
    # --- 2. Initialize Synthesizer ---
    theremin = VisionTheremin()
    
    # --- 3. Background Subtraction Setup ---
    # We use an accumulating weighted average for a stable background
    background = None
    accumulated_weight = 0.5
    
    print("--------------------------------------------------")
    print("VISION THEREMIN STARTED")
    print("IMPORTANT: Step out of the frame for 2 seconds to set background.")
    print("Press 'r' to recalibrate background.")
    print("Press 'q' to quit.")
    print("--------------------------------------------------")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # Flip for mirror effect (more intuitive for user)
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        # Pre-processing: Grayscale & Blur (reduces noise for cleaner edges)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # Initialize background if first run
        if background is None:
            background = gray.copy().astype("float")
            print("Background Model Initialized.")
            continue

        # Update background model (slowly adapt to lighting changes)
        cv2.accumulateWeighted(gray, background, accumulated_weight)

        # --- CORE ALGORITHM ---
        
        # 1. Background Subtraction
        # Calculate difference between current frame and reference background
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(background))
        
        # 2. Thresholding (Create Binary Mask)
        # Pixel diff > 25 becomes White (Motion), others Black
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2) # Fill small holes

        # 3. Contour Analysis (Edge Detection)
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 4. Data Extraction & Mapping
        target_freq = 0
        target_vol = 0
        
        if len(contours) > 0:
            # Find the largest moving object (assumed to be the hand)
            hand_contour = max(contours, key=cv2.contourArea)
            
            # Filter out small noise
            if cv2.contourArea(hand_contour) > 1000:
                # Get Bounding Box
                (x, y, w, h) = cv2.boundingRect(hand_contour)
                
                # VISUALIZATION: Draw box and centroid
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # --- MAPPING LOGIC ---
                
                # DISTANCE CALCULATION (via Apparent Size)
                # 
                # Closer object = Larger Area = Higher Pitch
                area = w * h
                
                # Map Area (approx 2000px to 60000px) to Frequency (200Hz to 1000Hz)
                target_freq = np.interp(area, [2000, 60000], [200.0, 800.0])
                
                # Map Horizontal Position (X) to Volume
                # Left (0) = Quiet, Right (Width) = Loud
                center_x = x + (w//2)
                target_vol = np.interp(center_x, [0, width], [0.0, 1.0])

                # Overlay Data
                cv2.putText(frame, f"Pitch: {int(target_freq)}Hz", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Vol: {int(target_vol*100)}%", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Update Audio
        theremin.update_synth(target_freq, target_vol)

        # Show feeds
        cv2.imshow("Vision Theremin", frame)
        cv2.imshow("Mask (Debug)", thresh)

        # Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            background = gray.copy().astype("float")
            print("Background Reset!")

    theremin.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()