# YOLO-Based Industrial Steel Defect Detection

A computer vision project that detects and localizes six types of steel surface defects using YOLO and PyTorch, with a Streamlit interface for image-based predictions.

## Results

Recorded test evaluation:

| Metric | Score |
| --- | --- |
| mAP@50 | 77.0% |
| mAP@50–95 | 44.9% |
| Precision | 75.8% |
| Recall | 69.3% |

These metrics describe the recorded evaluation run and do not guarantee performance on new images.

## Defect classes

- Crazing
- Inclusion
- Patches
- Pitted surface
- Rolled-in scale
- Scratches

## Features

- YOLO-based object detection
- Bounding-box localization of detected defects
- Confidence scores for predictions
- Model evaluation using precision, recall, and mAP
- Streamlit interface for uploading and analyzing images

## Technologies

- Python
- PyTorch
- Ultralytics YOLO
- OpenCV
- Streamlit
- Pillow

## Dataset

The project uses the [NEU-DET steel surface defect dataset](http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm). The dataset and trained weights are not included in this repository.

## Installation

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Obtain the dataset and place it in the expected directory structure.
5. Update the dataset paths in `configs/data.yaml`.
6. Place your trained `best.pt` checkpoint in the expected model directory.

## Run the web app

```bash
python -m streamlit run app/app.py
```

## Limitations

Predictions may be incorrect, especially for visually similar or subtle defects. This project is intended for learning and portfolio demonstration, not as a replacement for professional industrial quality-control systems.
