import cv2
import numpy as np
import sys
import os

# Using the absolute path from your terminal screenshot
image_path = r"C:\Users\Harshdeep Singh\Desktop\smart parking system\parking_smart.jpg"

# ==========================================
# DIAGNOSTIC ENGINE
# ==========================================

# 1. Check if Windows can even see the file
if not os.path.exists(image_path):
    print("\n❌ OS ERROR: Windows cannot find this file.")
    print("FIX: Right-click 'parking1.jpg' in your VS Code sidebar, select 'Rename', and change it to just 'parking1' (remove the .jpg).")
    sys.exit()

# 2. Check if OpenCV can actually read the image data
img = cv2.imread(image_path)
if img is None:
    print("\n❌ OPENCV ERROR: The file is there, but OpenCV can't read the pixels.")
    print("FIX: This is a fake JPG. Open the image in Microsoft Paint, click 'File > Save As > JPEG Picture', and save a fresh copy into your folder.")
    sys.exit()

print("\n✅ Image loaded successfully! Opening mapping window...")

# ==========================================
# POLYGON MAPPING LOGIC
# ==========================================

clone = img.copy()
current_polygon = []
slot_count = 1

def map_polygon(event, x, y, flags, param):
    global current_polygon, clone, slot_count
    
    if event == cv2.EVENT_LBUTTONDOWN:
        current_polygon.append((x, y))
        # Draw a tiny red dot where you clicked
        cv2.circle(clone, (x, y), 3, (0, 0, 255), -1) 
        cv2.imshow("Map Slanted Slots", clone)
        
        # When 4 points are clicked, draw the shape and print
        if len(current_polygon) == 4:
            pts = np.array(current_polygon, np.int32).reshape((-1, 1, 2))
            cv2.polylines(clone, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.imshow("Map Slanted Slots", clone)
            
            print(f'"{slot_count}": {current_polygon},')
            
            current_polygon = [] 
            slot_count += 1

# Force window size and scaling so the image fits on your screen
cv2.namedWindow("Map Slanted Slots", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Map Slanted Slots", 1280, 720) 
cv2.setMouseCallback("Map Slanted Slots", map_polygon)

print("\nINSTRUCTIONS:")
print("- Click the 4 corners of a parking slot to trace it exactly.")
print("- Go in a circle (e.g., Top-Left, Top-Right, Bottom-Right, Bottom-Left).")
print("- Press 'q' to quit when finished.")

while True:
    cv2.imshow("Map Slanted Slots", clone)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cv2.destroyAllWindows()