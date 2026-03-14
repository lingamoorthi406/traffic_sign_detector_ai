from ultralytics import YOLO

def main():

    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=416,     # smaller image size
        batch=8,       # smaller batch
        device=0
    )

if __name__ == "__main__":
    main()