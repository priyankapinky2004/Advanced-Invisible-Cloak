import cv2
import numpy as np
import time
from typing import Tuple, Optional
import argparse


class InvisibleCloak:
    """
    A class to implement the invisible cloak effect using HSV color masking.
    
    The algorithm works by:
    1. Capturing a clean background frame
    2. Detecting cloak color in real-time using HSV color space
    3. Creating a mask for the cloak area
    4. Replacing masked areas with background pixels
    """
    
    def __init__(self, camera_index: int = 0):
        """
        Initialize the invisible cloak system.
        
        Args:
            camera_index (int): Camera device index (usually 0 for default camera)
        """
        self.cap = cv2.VideoCapture(camera_index)
        self.background = None
        self.kernel = np.ones((3, 3), np.uint8)  # Morphological operations kernel
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Default HSV range for red color (you can adjust these)
        self.lower_red1 = np.array([0, 120, 70])
        self.upper_red1 = np.array([10, 255, 255])
        self.lower_red2 = np.array([170, 120, 70])
        self.upper_red2 = np.array([180, 255, 255])
        
        print("Invisible Cloak initialized successfully!")
        print("Camera resolution:", int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 
              "x", int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    
    def capture_background(self, duration: int = 3) -> bool:
        """
        Capture the static background for the invisibility effect.
        
        Args:
            duration (int): Duration in seconds to capture background
            
        Returns:
            bool: True if background captured successfully, False otherwise
        """
        print(f"\nPreparing to capture background in {duration} seconds...")
        print("Please move out of the camera view!")
        
        for i in range(duration, 0, -1):
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Could not read from camera")
                return False
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Add countdown text
            cv2.putText(frame, f"Background capture in: {i}", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, "Please move out of frame!", (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Invisible Cloak Setup', frame)
            
            if cv2.waitKey(1000) & 0xFF == ord('q'):
                return False
        
        # Capture multiple frames and average them for better background
        print("Capturing background...")
        background_frames = []
        
        for i in range(10):
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                background_frames.append(frame.astype(np.float32))
        
        if background_frames:
            # Average multiple frames to reduce noise
            self.background = np.mean(background_frames, axis=0).astype(np.uint8)
            print("Background captured successfully!")
            return True
        else:
            print("Error: Could not capture background")
            return False
    
    def create_color_mask(self, frame: np.ndarray) -> np.ndarray:
        """
        Create a mask for the cloak color using HSV color space.
        
        Args:
            frame (np.ndarray): Input frame in BGR format
            
        Returns:
            np.ndarray: Binary mask where cloak pixels are white (255)
        """
        # Convert BGR to HSV for better color detection
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask for red color (handles red hue wrap-around)
        mask1 = cv2.inRange(hsv, self.lower_red1, self.upper_red1)
        mask2 = cv2.inRange(hsv, self.lower_red2, self.upper_red2)
        mask = mask1 + mask2
        
        # Apply morphological operations to clean up the mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, self.kernel)
        
        # Apply Gaussian blur to smooth edges
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        
        return mask
    
    def apply_invisibility_effect(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply the invisibility effect to the frame.
        
        Args:
            frame (np.ndarray): Current frame from camera
            
        Returns:
            np.ndarray: Frame with invisibility effect applied
        """
        if self.background is None:
            return frame
        
        # Create mask for cloak color
        mask = self.create_color_mask(frame)
        
        # Convert mask to 3-channel for easier manipulation
        mask_3channel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        
        # Normalize mask to [0, 1] range for blending
        mask_normalized = mask_3channel.astype(float) / 255
        
        # Apply the invisibility effect
        # Where mask is 1 (white), show background
        # Where mask is 0 (black), show original frame
        result = frame * (1 - mask_normalized) + self.background * mask_normalized
        
        return result.astype(np.uint8)
    
    def run_real_time(self):
        """
        Run the invisible cloak effect in real-time.
        """
        if self.background is None:
            print("Error: Background not captured. Call capture_background() first.")
            return
        
        print("\nStarting invisible cloak effect!")
        print("Controls:")
        print("  'q' - Quit")
        print("  'r' - Recapture background")
        print("  's' - Save current frame")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: Could not read from camera")
                break
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Apply invisibility effect
            result = self.apply_invisibility_effect(frame)
            
            # Calculate and display FPS
            frame_count += 1
            if frame_count % 30 == 0:
                end_time = time.time()
                fps = 30 / (end_time - start_time)
                start_time = end_time
                print(f"FPS: {fps:.1f}")
            
            # Add status text
            cv2.putText(result, "Invisible Cloak Active", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(result, f"Frame: {frame_count}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Invisible Cloak', result)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                print("Recapturing background...")
                if self.capture_background():
                    print("Background recaptured successfully!")
            elif key == ord('s'):
                filename = f"invisible_cloak_{int(time.time())}.jpg"
                cv2.imwrite(filename, result)
                print(f"Frame saved as {filename}")
    
    def set_color_range(self, lower_hsv1: Tuple[int, int, int], upper_hsv1: Tuple[int, int, int],
                       lower_hsv2: Optional[Tuple[int, int, int]] = None, 
                       upper_hsv2: Optional[Tuple[int, int, int]] = None):
        """
        Set custom HSV color range for cloak detection.
        
        Args:
            lower_hsv1: Lower bound for first HSV range
            upper_hsv1: Upper bound for first HSV range  
            lower_hsv2: Lower bound for second HSV range (optional)
            upper_hsv2: Upper bound for second HSV range (optional)
        """
        self.lower_red1 = np.array(lower_hsv1)
        self.upper_red1 = np.array(upper_hsv1)
        
        if lower_hsv2 and upper_hsv2:
            self.lower_red2 = np.array(lower_hsv2)
            self.upper_red2 = np.array(upper_hsv2)
        
        print(f"Color range updated: {lower_hsv1} - {upper_hsv1}")
        if lower_hsv2 and upper_hsv2:
            print(f"Second range: {lower_hsv2} - {upper_hsv2}")
    
    def release(self):
        """Clean up camera and close windows."""
        self.cap.release()
        cv2.destroyAllWindows()
        print("Camera released and windows closed.")


def color_calibration_tool():
    """
    Interactive tool to help users find the right HSV color range for their cloak.
    """
    print("Starting color calibration tool...")
    print("Use trackbars to adjust HSV ranges for your cloak color.")
    
    cap = cv2.VideoCapture(0)
    
    # Create trackbars for HSV range adjustment
    cv2.namedWindow('Color Calibration')
    cv2.createTrackbar('Lower H', 'Color Calibration', 0, 179, lambda x: None)
    cv2.createTrackbar('Lower S', 'Color Calibration', 120, 255, lambda x: None)
    cv2.createTrackbar('Lower V', 'Color Calibration', 70, 255, lambda x: None)
    cv2.createTrackbar('Upper H', 'Color Calibration', 10, 179, lambda x: None)
    cv2.createTrackbar('Upper S', 'Color Calibration', 255, 255, lambda x: None)
    cv2.createTrackbar('Upper V', 'Color Calibration', 255, 255, lambda x: None)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Get trackbar values
        lower_h = cv2.getTrackbarPos('Lower H', 'Color Calibration')
        lower_s = cv2.getTrackbarPos('Lower S', 'Color Calibration')
        lower_v = cv2.getTrackbarPos('Lower V', 'Color Calibration')
        upper_h = cv2.getTrackbarPos('Upper H', 'Color Calibration')
        upper_s = cv2.getTrackbarPos('Upper S', 'Color Calibration')
        upper_v = cv2.getTrackbarPos('Upper V', 'Color Calibration')
        
        # Create mask with current values
        lower_bound = np.array([lower_h, lower_s, lower_v])
        upper_bound = np.array([upper_h, upper_s, upper_v])
        mask = cv2.inRange(hsv, lower_bound, upper_bound)
        
        # Show original frame and mask
        result = cv2.bitwise_and(frame, frame, mask=mask)
        combined = np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), result])
        combined = cv2.resize(combined, (1200, 400))
        
        cv2.putText(combined, 'Original | Mask | Result', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(combined, f'HSV: [{lower_h},{lower_s},{lower_v}] - [{upper_h},{upper_s},{upper_v}]', 
                   (10, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.imshow('Color Calibration', combined)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"Final HSV range: [{lower_h},{lower_s},{lower_v}] - [{upper_h},{upper_s},{upper_v}]")
    return (lower_h, lower_s, lower_v), (upper_h, upper_s, upper_v)


def main():
    """Main function to run the invisible cloak application."""
    parser = argparse.ArgumentParser(description='Invisible Cloak using Computer Vision')
    parser.add_argument('--calibrate', action='store_true', 
                       help='Run color calibration tool first')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index (default: 0)')
    args = parser.parse_args()
    
    try:
        # Run color calibration if requested
        if args.calibrate:
            lower_hsv, upper_hsv = color_calibration_tool()
            print(f"Use these values in set_color_range(): {lower_hsv}, {upper_hsv}")
            return
        
        # Initialize the invisible cloak system
        cloak = InvisibleCloak(camera_index=args.camera)
        
        # Capture background
        if not cloak.capture_background():
            print("Failed to capture background. Exiting...")
            return
        
        # Optional: Set custom color range (uncomment and adjust as needed)
        # cloak.set_color_range((0, 120, 70), (10, 255, 255), (170, 120, 70), (180, 255, 255))
        
        # Run real-time invisible cloak
        cloak.run_real_time()
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if 'cloak' in locals():
            cloak.release()


if __name__ == "__main__":
    main()