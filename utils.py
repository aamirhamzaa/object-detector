import cv2
from config import *


def draw_detections(frame, boxes, count, total_count):
    for box in boxes:
        x, y, w, h = box
        cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR, BOX_THICKNESS)
        
        label = "Bottle"
        label_size, _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
        label_y = max(y, label_size[1] + 10)
        
        cv2.rectangle(
            frame, 
            (x, label_y - label_size[1] - 10),
            (x + label_size[0], label_y),
            BOX_COLOR,
            -1
        )
        
        cv2.putText(
            frame,
            label,
            (x, label_y - 5),
            FONT,
            FONT_SCALE,
            (0, 0, 0),
            FONT_THICKNESS
        )
    
    counter_text = f"Current: {count} | Total: {total_count}"
    
    text_size, _ = cv2.getTextSize(counter_text, FONT, 1.0, 3)
    
    cv2.rectangle(
        frame,
        (10, 10),
        (text_size[0] + 20, text_size[1] + 30),
        (0, 0, 0),
        -1
    )
    
    cv2.rectangle(
        frame,
        (10, 10),
        (text_size[0] + 20, text_size[1] + 30),
        BOX_COLOR,
        2
    )
    
    cv2.putText(
        frame,
        counter_text,
        (20, text_size[1] + 20),
        FONT,
        1.0,
        (255, 255, 255),
        3
    )
    
    return frame


def resize_frame(frame, width=None, height=None):
    if width is None and height is None:
        return frame
    
    h, w = frame.shape[:2]
    
    if width is not None:
        ratio = width / w
        new_dimensions = (width, int(h * ratio))
    else:
        ratio = height / h
        new_dimensions = (int(w * ratio), height)
    
    return cv2.resize(frame, new_dimensions, interpolation=cv2.INTER_AREA)


def show_instructions():
    print("\n" + "="*60)
    print("BOTTLE DETECTION AND COUNTER")
    print("="*60)
    print("\nInstructions:")
    print("  - Point your webcam at bottles")
    print("  - The system will detect and count bottles in real-time")
    print("  - Green boxes indicate detected bottles")
    print("  - Press 'q' or 'ESC' to quit")
    print("\nOptimization Tips:")
    print("  - Ensure good lighting")
    print("  - Keep bottles clearly visible")
    print("  - Avoid cluttered backgrounds for best results")
    print("\n" + "="*60 + "\n")
