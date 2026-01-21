import cv2
import numpy as np
from config import *


class BottleDetector:
    def __init__(self):
        """Initialize YOLO model and load class names"""
        print("Loading YOLO model...")
        try:
            self.net = cv2.dnn.readNet(YOLO_WEIGHTS, YOLO_CONFIG)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            
            # Get output layer names
            layer_names = self.net.getLayerNames()
            self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
            
            # Load class names
            with open(COCO_NAMES, 'r') as f:
                self.classes = [line.strip() for line in f.readlines()]
            
            print("YOLO model loaded successfully!")
            
            # For temporal smoothing
            self.detection_history = []
            
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            print("\nMake sure you have downloaded:")
            print("1. yolov4-tiny.weights")
            print("2. yolov4-tiny.cfg")
            print("3. coco.names")
            raise
    
    def is_valid_bottle(self, box, frame_height, frame_width):
        """
        Validate if detection is actually a bottle based on size and aspect ratio
        
        Args:
            box: [x, y, w, h] bounding box
            frame_height: height of the frame
            frame_width: width of the frame
            
        Returns:
            bool: True if valid bottle, False otherwise
        """
        x, y, w, h = box
        
        # Check aspect ratio (bottles are tall)
        if w == 0:
            return False
        aspect_ratio = h / w
        if aspect_ratio < MIN_ASPECT_RATIO or aspect_ratio > MAX_ASPECT_RATIO:
            return False
        
        # Check size relative to frame (filter out too small/large detections)
        height_ratio = h / frame_height
        width_ratio = w / frame_width
        
        if height_ratio < MIN_BOTTLE_HEIGHT_RATIO or height_ratio > MAX_BOTTLE_HEIGHT_RATIO:
            return False
        if width_ratio < MIN_BOTTLE_WIDTH_RATIO or width_ratio > MAX_BOTTLE_WIDTH_RATIO:
            return False
        
        return True
    
    def detect_bottles(self, frame):
        """
        Detect bottles in frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            tuple: (bottle_count, boxes) where boxes is list of [x, y, w, h]
        """
        height, width = frame.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            frame, 
            1/255.0, 
            (416, 416), 
            swapRB=True, 
            crop=False
        )
        
        # Set input and run forward pass
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        
        # Process detections
        boxes = []
        confidences = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                # Only process bottle detections with sufficient confidence
                if class_id == BOTTLE_CLASS_ID and confidence > CONFIDENCE_THRESHOLD:
                    # Get bounding box coordinates
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    # Calculate top-left corner
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    box = [x, y, w, h]
                    
                    # Validate if this is actually a bottle
                    if self.is_valid_bottle(box, height, width):
                        boxes.append(box)
                        confidences.append(float(confidence))
        
        # Apply Non-Maximum Suppression to remove overlapping boxes
        valid_boxes = []
        if len(boxes) > 0:
            indices = cv2.dnn.NMSBoxes(
                boxes, 
                confidences, 
                CONFIDENCE_THRESHOLD, 
                NMS_THRESHOLD
            )
            
            if len(indices) > 0:
                for i in indices.flatten():
                    valid_boxes.append(boxes[i])
        
        return len(valid_boxes), valid_boxes
    
    def detect_with_smoothing(self, frame):
        """
        Detect bottles with temporal smoothing for stable counting
        
        Args:
            frame: Input frame
            
        Returns:
            tuple: (bottle_count, boxes)
        """
        count, boxes = self.detect_bottles(frame)
        
        # Add to history
        self.detection_history.append(count)
        
        # Keep only recent history
        if len(self.detection_history) > DETECTION_STABILITY_FRAMES:
            self.detection_history.pop(0)
        
        # Use most common count from recent frames for stability
        if len(self.detection_history) >= DETECTION_STABILITY_FRAMES:
            stable_count = max(set(self.detection_history), key=self.detection_history.count)
        else:
            stable_count = count
        
        return stable_count, boxes