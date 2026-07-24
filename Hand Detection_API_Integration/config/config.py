CONFIG = {
    # Camera Index to select camera (usually 0-2)
    "CAMERA_INDEX": 0,
    
    # Set the ROI (start_x, start_y, end_x, end_y pixels)
    "ROI": (175, 70, 510, 400),
    
    # Model Confidance Threshhold
    "CONFIDENCE_THRESHOLD": 0.05,
    "NMS_THRESHOLD": 0.05,
    
    # To enable disable detection dispaly window
    "ENABLE_DISPLAY": True,
    
    # hand to no hand detection switching delay time
    "HOLD_TIME_SECONDS": 0.3,
    
    # Model config and traied weight path
    "YOLO_CONFIG": "yolo/Hand_Final/yolov4-tiny-custom-Hand_Final.cfg",
    "YOLO_WEIGHTS": "yolo/Hand_Final/yolov4-tiny-custom-Hand_Final_best.weights",
    "YOLO_NAMES": "yolo/Hand_Final/obj_Hand_Final.names"
}
