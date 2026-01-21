import cv2
import sys
from detector import BottleDetector
from utils import draw_detections, show_instructions
from config import CAMERA_INDEX


def main():
    show_instructions()
    
    try:
        detector = BottleDetector()
    except Exception as e:
        print(f"Failed to initialize detector: {e}")
        sys.exit(1)
    
    print("Opening camera...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        sys.exit(1)
    
    print("Camera opened successfully!")
    print("Starting detection... (Press 'q' or 'ESC' to quit)\n")
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Could not read frame")
                break
            
            frame_count += 1
            
            bottle_count, boxes, total_count = detector.detect_with_smoothing(frame)
            
            frame = draw_detections(frame, boxes, bottle_count, total_count)
            
            if frame_count % 30 == 0:
                print(f"Frames processed: {frame_count} | Current: {bottle_count} | Total Count: {total_count}")
            
            cv2.imshow('Bottle Detection System', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                print("\nExiting...")
                break
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera released and windows closed")
        print(f"Total frames processed: {frame_count}")
        print(f"TOTAL BOTTLES COUNTED: {detector.total_count}")


if __name__ == "__main__":
    main()
