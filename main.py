import cv2
import numpy as np
from ultralytics import YOLO

# ==========================================
# 1. Slanted Polygon Mapping
# ==========================================
PARKING_SLOTS = {
    "1": [(949, 717), (1097, 714), (1102, 456), (970, 456)],
"2": [(1092, 711), (1233, 706), (1238, 461), (1106, 453)],
"3": [(1238, 444), (1369, 458), (1366, 703), (1230, 711)],
"4": [(1748, 1047), (1748, 1328), (1908, 1328), (1889, 1036)],
"5": [(1181, 1044), (1305, 1042), (1310, 1333), (1167, 1336)],
"6": [(2789, 1342), (2824, 1647), (2684, 1642), (2646, 1336)],
"7": [(2489, 1333), (2522, 1647), (2679, 1639), (2644, 1331)],
"8": [(2644, 1331), (2613, 1042), (2459, 1044), (2489, 1336)],
"9": [(2789, 1325), (2944, 1344), (2892, 1042), (2749, 1047)],
"10": [(2749, 1047), (2620, 1042), (2651, 1339), (2789, 1336)]
}

# ==========================================
# 2. Core AI Execution
# ==========================================
def main():
    print("Loading YOLOv8 Medium Model...")
    model = YOLO('yolov8m.pt') 

    image_path = r"C:\Users\Harshdeep Singh\Desktop\smart parking system\parking_smart.jpg"
    img = cv2.imread(image_path)

    if img is None:
        print("❌ Error: Could not load image. Check the file path.")
        return

    print("Running Unrestricted Object Detection (Debug Mode)...")

    # THE HACK: Removed 'classes=[2, 5, 7]'
    # It will now detect ANY object, forcing high-res scanning with imgsz=1280
    results = model(image_path, conf=0.1, imgsz=1280)

    vehicle_centers = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].numpy()
            
            # Extract what the AI actually thinks this shape is
            class_id = int(box.cls[0].numpy())
            class_name = model.names[class_id]

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            vehicle_centers.append((center_x, center_y))

            # --- DEBUG VISION ---
            # Draw a blue box around the detected object
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            # Draw a red dot exactly in the center
            cv2.circle(img, (center_x, center_y), 5, (0, 0, 255), -1)
            # Print the AI's guess above the box
            cv2.putText(img, class_name, (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Initialize slots as empty
    slot_status = {slot_id: False for slot_id in PARKING_SLOTS}

    # Check if object center lies inside our mapped polygons
    for center_point in vehicle_centers:
        for slot_id, points in PARKING_SLOTS.items():
            polygon = np.array(points, np.int32)
            is_inside = cv2.pointPolygonTest(polygon, center_point, False)
            if is_inside >= 0:
                slot_status[slot_id] = True

    # ==========================================
    # 3. Clean UI (GREEN / RED OUTLINES)
    # ==========================================
    for slot_id, points in PARKING_SLOTS.items():
        polygon = np.array(points, np.int32).reshape((-1, 1, 2))

        if slot_status[slot_id]:
            color = (0, 255, 0)  # GREEN = occupied
        else:
            color = (0, 0, 255)  # RED = empty

        cv2.polylines(img, [polygon], isClosed=True, color=color, thickness=3)

    # Save output image
    cv2.imwrite("final_smart_parking.jpg", img)
    print("✅ Done! Check: final_smart_parking.jpg")

if __name__ == "__main__":
    main()