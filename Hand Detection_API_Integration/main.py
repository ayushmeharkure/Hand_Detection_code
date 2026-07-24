import cv2
import os
import time
import threading
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn
from config.config import CONFIG


# =========================================================
# FAST API
# =========================================================

app = FastAPI()


# =========================================================
# API PAYLOAD MODEL
# =========================================================

class HandCheckRequest(BaseModel):

    save_image_path: str = None
    image_name: str = None
    image_extension: str = None


# =========================================================
# GLOBAL VARIABLES
# =========================================================

net = None
output_layers = None
cap = None

service_initialized = False
service_error_reason = None

stable_hand_detected = False

last_hand_detected_time = 0

latest_frame = None

frame_lock = threading.Lock()


# =========================================================
# LOAD YOLO MODEL
# =========================================================

def load_yolo():

    net = cv2.dnn.readNetFromDarknet(
        CONFIG["YOLO_CONFIG"],
        CONFIG["YOLO_WEIGHTS"]
    )

    # Uncomment for CUDA
    # net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
    # net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

    with open(CONFIG["YOLO_NAMES"], "r") as f:

        classes = [line.strip() for line in f.readlines()]

    layer_names = net.getLayerNames()

    output_layers = [
        layer_names[i - 1]
        for i in net.getUnconnectedOutLayers()
    ]

    return net, output_layers


# =========================================================
# DETECT HAND
# =========================================================

def detect_hand(frame):

    global net
    global output_layers

    x1, y1, x2, y2 = CONFIG["ROI"]

    roi_frame = frame[y1:y2, x1:x2]

    height, width = roi_frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        roi_frame,
        1 / 255.0,
        (416, 416),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)

    outputs = net.forward(output_layers)

    boxes = []
    confidences = []

    for output in outputs:

        for detection in output:

            scores = detection[5:]

            confidence = np.max(scores)

            if confidence > CONFIG["CONFIDENCE_THRESHOLD"]:

                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)

                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])

                confidences.append(float(confidence))

    indices = cv2.dnn.NMSBoxes(
        boxes,
        confidences,
        CONFIG["CONFIDENCE_THRESHOLD"],
        CONFIG["NMS_THRESHOLD"]
    )

    if len(indices) > 0:
        return True

    return False


# =========================================================
# SAVE IMAGE
# =========================================================

def save_image(
    frame,
    save_dir,
    image_name=None,
    image_extension=None
):

    os.makedirs(save_dir, exist_ok=True)

    # =====================================================
    # DEFAULT IMAGE NAME
    # =====================================================

    if (
        image_name is None
        or
        image_name.strip() == ""
    ):

        image_name = (
            f"no_hand_{time.strftime('%Y%m%d_%H%M%S')}"
        )

    # =====================================================
    # DEFAULT EXTENSION
    # =====================================================

    if (
        image_extension is None
        or
        image_extension.strip() == ""
    ):

        image_extension = "jpg"

    # Remove "." if user sends ".jpg"
    image_extension = image_extension.replace(".", "")

    # =====================================================
    # FINAL FILE PATH
    # =====================================================

    filename = os.path.join(
        save_dir,
        f"{image_name}.{image_extension}"
    )

    cv2.imwrite(filename, frame)

    print(f"Image Saved : {filename}")

    return filename


# =========================================================
# DETECTION LOOP
# =========================================================

def detection_loop():

    global cap
    global latest_frame
    global stable_hand_detected
    global last_hand_detected_time

    print("Detection Thread Started")

    while True:

        ret, frame = cap.read()

        if not ret:
            continue

        with frame_lock:

            latest_frame = frame.copy()

        hand_detected = detect_hand(frame)

        current_time = time.time()

        # =================================================
        # HOLD LOGIC
        # =================================================

        if hand_detected:

            last_hand_detected_time = current_time

        if (
            current_time - last_hand_detected_time
        ) < CONFIG["HOLD_TIME_SECONDS"]:

            stable_hand_detected = True

        else:

            stable_hand_detected = False

        # =================================================
        # DISPLAY
        # =================================================

        if CONFIG["ENABLE_DISPLAY"]:

            x1, y1, x2, y2 = CONFIG["ROI"]

            display_frame = frame.copy()

            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            status_text = (
                "HAND DETECTED"
                if stable_hand_detected
                else "NO HAND"
            )

            status_color = (
                (0, 0, 255)
                if stable_hand_detected
                else (0, 255, 0)
            )

            cv2.putText(
                display_frame,
                status_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                status_color,
                2
            )

            cv2.imshow(
                "YOLO Hand Detection",
                display_frame
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()

    if CONFIG["ENABLE_DISPLAY"]:
        cv2.destroyAllWindows()


# =========================================================
# HEALTH CHECK API
# =========================================================

@app.get("/hand-detection/health-check")
def health_check():

    global service_initialized
    global service_error_reason

    if service_initialized:

        return JSONResponse(
            status_code=200,
            content={
                "success": True
            }
        )

    else:

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "reason": service_error_reason
            }
        )


# =========================================================
# HAND CHECK API
# =========================================================

@app.post("/hand-detection/hand-check")
def hand_check():

    global service_initialized
    global service_error_reason
    global stable_hand_detected

    try:

        # =================================================
        # SERVICE CHECK
        # =================================================

        if not service_initialized:

            return JSONResponse(
                status_code=500,
                content={
                    "success": False,
                    "reason": service_error_reason
                }
            )

        # =================================================
        # RESPONSE
        # =================================================

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "hand_detected": stable_hand_detected
            }
        )

    except Exception as e:

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "reason": str(e)
            }
        )

# =========================================================
# HAND IMAGE API
# =========================================================

@app.post("/hand-detection/hand-image")
def hand_image(payload: HandCheckRequest):

    global service_initialized
    global service_error_reason
    global latest_frame
    global stable_hand_detected

    try:

        # =================================================
        # SERVICE CHECK
        # =================================================

        if not service_initialized:

            return JSONResponse(
                status_code=500,
                content={
                    "success": False,
                    "reason": service_error_reason
                }
            )

        # =================================================
        # HAND DETECTED
        # =================================================

        if stable_hand_detected:

            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "reason": "hand detected"
                }
            )

        # =================================================
        # VALIDATE SAVE PATH
        # =================================================

        if not payload.save_image_path:

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "reason": "save_image_path not provided"
                }
            )

        # =================================================
        # SAVE IMAGE
        # =================================================

        with frame_lock:

            if latest_frame is None:

                return JSONResponse(
                    status_code=500,
                    content={
                        "success": False,
                        "reason": "frame not available"
                    }
                )

            image_path = save_image(
                    latest_frame,
                    payload.save_image_path,
                    payload.image_name,
                    payload.image_extension
                    )

        # =================================================
        # RESPONSE
        # =================================================

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "saved_image_path": image_path
            }
        )

    except Exception as e:

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "reason": str(e)
            }
        )

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":


    try:

        # =================================================
        # ROI VALIDATION
        # =================================================

        if "ROI" not in CONFIG:

            raise Exception(
                "region of interest not defined"
            )

        # =================================================
        # LOAD YOLO
        # =================================================

        print("\nLoading YOLO Model...")

        net, output_layers = load_yolo()

        print("YOLO Model Loaded Successfully")

        # =================================================
        # OPEN CAMERA
        # =================================================

        print("\nOpening Camera...")

        cap = cv2.VideoCapture(
            CONFIG["CAMERA_INDEX"]
        )

        if not cap.isOpened():

            raise Exception(
                "camera not accessible"
            )

        print("Camera Opened Successfully")

        # =================================================
        # START DETECTION THREAD
        # =================================================

        detection_thread = threading.Thread(
            target=detection_loop,
            daemon=True
        )

        detection_thread.start()

        service_initialized = True

        print("\nService Started Successfully")

    except Exception as e:

        service_initialized = False

        error_text = str(e)

        if (
            "cfg" in error_text.lower()
            or
            "weight" in error_text.lower()
        ):

            service_error_reason = "model not found"

        else:

            service_error_reason = error_text

        print("\nService Failed")
        print(service_error_reason)

    # =====================================================
    # START FASTAPI
    # =====================================================

    print("\nStarting FastAPI Server...")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )

