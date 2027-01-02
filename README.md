# Amharic Sign Language Recognition

An academic Machine Learning project using computer vision and YOLO object detection to recognize Amharic sign-language hand characters.

## Project Overview

This project develops a computer vision model that detects and classifies Amharic sign-language hand characters.

The project includes dataset preparation, YOLO model training, independent test evaluation, and real-time webcam detection.

## Technologies

- Python
- PyTorch
- Ultralytics YOLO11n
- OpenCV
- XML annotations
- Pascal VOC and YOLO dataset formats

## Dataset

The project uses the **Amharic Sign Language Data Sets** dataset.

Dataset preparation includes:

- XML annotation inspection and validation.
- Pascal VOC to YOLO format conversion.
- Training, validation, and test organization.
- Perceptual-hash similarity analysis.
- Group-aware dataset splitting to reduce exact-similarity leakage.

The prepared dataset preserves 11 original annotation classes, including `CHE` and `che`.

Dataset images and generated training artifacts are not included in this repository.

## Project Structure

```text
Amharic_Sign_Language/
├── scripts/
│   ├── analyze_similarity_clusters.py
│   ├── build_grouped_dataset.py
│   ├── check_near_duplicates.py
│   ├── inspect_annotations.py
│   ├── inspect_cluster_metadata.py
│   ├── inspect_cross_split_clusters.py
│   ├── inspect_duplicate_pairs.py
│   ├── live_detection.py
│   ├── prepare_yolo_dataset.py
│   └── train_baseline.py
├── results/
├── runs/
├── yolo_dataset/
├── yolo_dataset_grouped/
├── webcam_demo.png
├── .gitignore
└── README.md
```

## Model Evaluation

The YOLO11n baseline model was evaluated on the independent test split of the grouped dataset.

| Metric | Result |
|---|---:|
| Test images | 268 |
| Classes | 11 |
| Precision | 99.4% |
| Recall | 100% |
| mAP@50 | 100% |
| mAP@50-95 | 85.5% |
| Image size | 320 |
| Average inference time | 13.7 ms/image |

### Per-class mAP@50-95

| Class | mAP@50-95 |
|---|---:|
| CHE | 80.5% |
| che | 85.3% |
| gne | 83.2% |
| ha | 90.6% |
| he | 89.4% |
| hhe | 83.5% |
| ke | 77.9% |
| le | 84.8% |
| me | 90.3% |
| ne | 85.7% |
| qe | 89.2% |

### Evaluation Artifacts

Evaluation generated precision, recall, F1 and PR curves, confusion matrices, and prediction comparisons.

Results directory: `runs/detect/results/final_test_evaluation`

## Live Webcam Demonstration

The trained YOLO11n model supports real-time sign detection through a webcam.

![Live webcam sign detection](webcam_demo.png)

The application displays:

- Predicted sign class.
- Confidence score.
- Detection bounding box.
- A message when no sign is detected.

### Run the Application

Install the required packages:

```bash
pip install ultralytics opencv-python
```

Ensure the trained model is available at:

`results/baseline_yolo11n/weights/best.pt`

Run:

```bash
python scripts/live_detection.py
```

Press `Q` to exit the webcam window.

## Current Progress

- [x] Dataset structure inspection
- [x] XML annotation validation
- [x] YOLO dataset preparation
- [x] Similarity and duplicate analysis
- [x] Group-aware dataset splitting
- [x] Grouped dataset validation
- [x] YOLO11n baseline model training
- [x] Independent model evaluation
- [x] Real-time webcam detection
- [x] Project documentation

## Important Limitations

This project currently focuses on image-based hand-character detection. It is not yet a continuous sign-language translation system.

The evaluation metrics describe performance on the prepared test dataset and do not guarantee equivalent accuracy in all real-world webcam conditions.

The exact-similarity grouping helps reduce one form of data leakage but does not guarantee independence across signers or recording sessions.

## Future Work

- Improve recognition accuracy.
- Expand the dataset and class coverage.
- Explore continuous sign-language recognition.
- Develop a communication interface for Deaf and hearing users.

## Academic Purpose

Developed as a Machine Learning course project to explore computer vision and Amharic sign-language recognition.