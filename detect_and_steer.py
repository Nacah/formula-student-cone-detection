from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

model = YOLO(str(BASE_DIR / "weights" / "best.pt"))
SOURCE_PATH = str(BASE_DIR / "Formula Student Cones.v4i.yolov8" / "test" / "images")

def calculate_steering(frame, results):
    h, w, _ = frame.shape
    frame_center_x = w // 2

    blue_cones = []
    yellow_cones = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf = float(box.conf[0])

            if conf < 0.45:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Ignoring cones that are too far away (the top 35% of the frame is considered horizon/background) 
            if cy < int(h * 0.35):
                continue

            if "blue" in cls_name:
                blue_cones.append((cx, cy))
                cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)
            elif "yellow" in cls_name:
                yellow_cones.append((cx, cy))
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

    target_x = None
    target_y = None

    # Sorting by Y in descending order: the closest cones to the car come first
    blue_cones.sort(key=lambda c: c[1], reverse=True)
    yellow_cones.sort(key=lambda c: c[1], reverse=True)

    # Taking the two nearest cones from each color for stability
    near_blue = blue_cones[:2]
    near_yellow = yellow_cones[:2]

    if near_blue and near_yellow:
        b_x = np.mean([c[0] for c in near_blue])
        b_y = np.mean([c[1] for c in near_blue])
        y_x = np.mean([c[0] for c in near_yellow])
        y_y = np.mean([c[1] for c in near_yellow])

        # If the blue cones are suddenly to the right of the yellow ones, this is not a frontal view or a detection error
        if b_x >= y_x:
            cv2.putText(frame, "Side view / Inverted cones - Skip steering",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return frame

        target_x = int((b_x + y_x) / 2)
        target_y = int((b_y + y_y) / 2)
        # Highlight the selected nearest cones with a white circl
        for cx, cy in near_blue + near_yellow:
            cv2.circle(frame, (cx, cy), 9, (255, 255, 255), 2)

    elif near_blue:
        # If just blue cones are detected (i mean visible), steer to the right of the nearest blue cone
        b_x, b_y = near_blue[0]
        target_x = int(b_x + w * 0.20)
        target_y = b_y
        cv2.circle(frame, (b_x, b_y), 9, (255, 255, 255), 2)

    elif near_yellow:
        # If just yellow cones are detected, steer to the left of the nearest yellow cone
        y_x, y_y = near_yellow[0]
        target_x = int(y_x - w * 0.20)
        target_y = y_y
        cv2.circle(frame, (y_x, y_y), 9, (255, 255, 255), 2)

    if target_x is not None:
        target_x = max(0, min(w - 1, target_x))
        target_y = max(0, min(h - 1, target_y))

        dx = target_x - frame_center_x
        dy = max(1, h - target_y)  # protect against division by zero
        angle_rad = np.arctan2(dx, dy)
        angle_deg = np.degrees(angle_rad)

        # Drawing the steering line and target point
        cv2.line(frame, (frame_center_x, h), (target_x, target_y), (0, 255, 0), 3)
        cv2.circle(frame, (target_x, target_y), 8, (0, 255, 0), -1)

        direction = "STRAIGHT"
        if angle_deg > 4:
            direction = "RIGHT"
        elif angle_deg < -4:
            direction = "LEFT"

        text = f"Steering: {angle_deg:+.1f} deg ({direction})"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    return frame

if __name__ == "__main__":
    results = model.predict(source=SOURCE_PATH, stream=True, conf=0.45)

    for r in results:
        frame = r.orig_img.copy()
        output_frame = calculate_steering(frame, [r])

        cv2.imshow("Formula Student - Detection & Steering", output_frame)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()