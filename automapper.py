import cv2
import numpy as np

def auto_detect_slots():
    print("Scanning parking.jpg...")

    # ✅ directly use file in same folder
    img = cv2.imread("parking.jpg")

    if img is None:
        print("❌ Error: parking.jpg not found in this folder")
        return

    # Resize for consistency
    img = cv2.resize(img, (900, 600))

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21, 5
    )

    # Morphological closing (connect lines)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # 🔍 Show processed image (important for debugging)
    cv2.imshow("Processed Image", closed)
    cv2.waitKey(0)

    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    print("Total contours found:", len(contours))

    slot_count = 1
    output_img = img.copy()

    print("\n--- AUTO-DETECTED COORDINATES ---")
    print("PARKING_SLOTS = {")

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Improved area filter
        if 2000 < area < 150000:
            epsilon = 0.03 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)

            if len(approx) >= 4:
                pts = [(pt[0][0], pt[0][1]) for pt in approx]

                print(f'    "Auto_Slot_{slot_count}": {pts},')

                # Draw detected slot
                cv2.polylines(output_img, [np.array(pts)], True, (255, 0, 0), 2)
                cv2.putText(output_img, str(slot_count),
                            pts[0],
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 0, 0),
                            2)

                slot_count += 1

    print("}")

    # Save output image
    cv2.imwrite("auto_mapped_grid.jpg", output_img)

    print("\n✅ Done!")
    print("📁 Check: auto_mapped_grid.jpg")

    # Show result
    cv2.imshow("Detected Parking Slots", output_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    auto_detect_slots()