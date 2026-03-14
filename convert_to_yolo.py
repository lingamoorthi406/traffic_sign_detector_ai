import os
import pandas as pd

# CSV file
csv_file = r"D:\traffic_detector_ai\GTSRB\Train.csv"

# image folder
image_folder = r"D:\traffic_detector_ai\GTSRB\Train"

# output folders
image_out = r"D:\final_ai\dataset\images\train"
label_out = r"D:\final_ai\dataset\labels\train"

os.makedirs(image_out, exist_ok=True)

os.makedirs(label_out, exist_ok=True)

data = pd.read_csv(csv_file)

for i, row in data.iterrows():

    img_path = row["Path"]
    filename = os.path.basename(img_path)

    class_id = int(row["ClassId"])

    x1 = row["Roi.X1"]
    y1 = row["Roi.Y1"]
    x2 = row["Roi.X2"]
    y2 = row["Roi.Y2"]

    width = row["Width"]
    height = row["Height"]

    # YOLO conversion
    x_center = ((x1 + x2) / 2) / width
    y_center = ((y1 + y2) / 2) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height

    label_file = filename.replace(".png", ".txt")

    with open(os.path.join(label_out, label_file), "w") as f:
        f.write(f"{class_id} {x_center} {y_center} {w} {h}")

    # copy image
    src = os.path.join(image_folder, img_path)
    dst = os.path.join(image_out, filename)

    if os.path.exists(src):
        import shutil
        shutil.copy(src, dst)

print("Dataset conversion complete!")