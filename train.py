from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.pt")

    results = model.train(
        data="Formula Student Cones.v4i.yolov8/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=4  
    )