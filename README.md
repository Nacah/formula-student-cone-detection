# Formula Student Cone Detection & Steering Control (YOLO11n)

Detection of road cones (blue, yellow and orange ones) in real time by using YOLO11n model and basic algorithm of post-processing to find the center of the track and calculate the steering angle.

## Training Results (50 Epochs)
The model was trained on an RTX 3050 Laptop GPU (6 GB) with `imgsz=640` and `batch=16`.

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **All** | **0.912** | **0.649** | **0.700** | **0.455** |
| big orange | 0.891 | 0.686 | 0.781 | 0.467 |
| blue cone | 0.912 | 0.590 | 0.619 | 0.414 |
| yellow cone | 0.934 | 0.671 | 0.700 | 0.483 |

- **Inference speed:** ~1.5 ms (preprocess 0.1 ms, postprocess 0.7 ms) on RTX 3050.

![Training Results](assets/results.svg)

## Steering Logic (`detect_and_steer.py`)
1. Far cones are filtered out (top 35% of the frame).
2. The 2 closest cones on each side are selected (using the maximum `Y` coordinate).
3. A camera view check is added: if blue cones appear to the right of yellow cones (side view or detection error), steering calculation is skipped.
4. The midpoint between the left and right borders is calculated, along with the steering angle from the center of the frame (`arctan2`).

![Demo](assets/example_photo_1.png)

## Dataset
The model was trained on the **Formula Student Cones** dataset from Roboflow. Since the dataset is too large for GitHub, it is not included in this repository.

- **Download link:** [Formula Student Cones Dataset (Roboflow)](https://universe.roboflow.com/ksae/formula-student-cones-xtl4j)
- **Classes:** `blue cone`, `yellow cone`, `big orange`

## How to Run

1. Clone the repository and install the required packages:
   ```bash
   git clone [https://github.com/](https://github.com/)<your_username>/formula-student-cone-detection.git
   cd formula-student-cone-detection
   pip install -r requirements.txt