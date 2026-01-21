import cv2
import numpy as np
from config import *


class BottleDetector:
    def __init__(self):
        print("Loading YOLO model...")
        try:
            self.net = cv2.dnn.readNet(YOLO_WEIGHTS, YOLO_CONFIG)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            
            layer_names = self.net.getLayerNames()
            self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
            
            with open(COCO_NAMES, 'r') as f:
                self.classes = [line.strip() for line in f.readlines()]
            
            print("YOLO model loaded successfully!")
            
            self.detection_history = []
            self.total_count = 0
            
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            print("\nMake sure you have downloaded:")
            print("1. yolov4-tiny.weights")
            print("2. yolov4-tiny.cfg")
            print("3. coco.names")
            raise
    
    def is_valid_bottle(self, box, frame_height, frame_width):
        x, y, w, h = box
        
        if w == 0:
            return False
        aspect_ratio = h / w
        if aspect_ratio < MIN_ASPECT_RATIO or aspect_ratio > MAX_ASPECT_RATIO:
            return False
        
        height_ratio = h / frame_height
        width_ratio = w / frame_width
        
        if height_ratio < MIN_BOTTLE_HEIGHT_RATIO or height_ratio > MAX_BOTTLE_HEIGHT_RATIO:
            return False
        if width_ratio < MIN_BOTTLE_WIDTH_RATIO or width_ratio > MAX_BOTTLE_WIDTH_RATIO:
            return False
        
        return True
    
    def detect_bottles(self, frame):
        height, width = frame.shape[:2]
        
        blob = cv2.dnn.blobFromImage(
            frame, 
            1/255.0, 
            (416, 416), 
            swapRB=True, 
            crop=False
        )
        
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        
        boxes = []
        confidences = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if class_id == BOTTLE_CLASS_ID and confidence > CONFIDENCE_THRESHOLD:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    box = [x, y, w, h]
                    
                    if self.is_valid_bottle(box, height, width):
                        boxes.append(box)
                        confidences.append(float(confidence))
        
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
        count, boxes = self.detect_bottles(frame)
        
        self.detection_history.append(count)
        
        if len(self.detection_history) > DETECTION_STABILITY_FRAMES:
            self.detection_history.pop(0)
        
        if len(self.detection_history) >= DETECTION_STABILITY_FRAMES:
            stable_count = max(set(self.detection_history), key=self.detection_history.count)
        else:
            stable_count = count
        
        if stable_count > self.total_count:
            self.total_count = stable_count
        
        return stable_count, boxes, self.total_count
