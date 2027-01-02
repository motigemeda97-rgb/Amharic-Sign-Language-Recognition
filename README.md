# AI-Powered Real-Time Communication Platform Between Deaf and Hearing People

## 1. Project Overview

This project aims to develop an AI-powered real-time communication platform that connects deaf individuals who communicate using Amharic Sign Language with hearing individuals who do not understand sign language.

The platform aims to make two-way communication possible through real-time video communication and artificial intelligence.

The system is designed around two communication directions:

**Deaf to Hearing:**
- A deaf person communicates using Amharic Sign Language through their camera.
- Computer vision and deep learning recognize the performed signs.
- The recognized signs are converted into readable text for the hearing person.

**Hearing to Deaf:**
- A hearing person responds using text or voice.
- Voice responses can be converted into text.
- The platform aims to provide visual sign-language representations of messages for deaf users.

The ultimate goal is to reduce communication barriers and make communication more accessible.

## 2. General Objective

To design and develop an AI-powered real-time communication platform that enables deaf and hearing individuals to communicate through Amharic Sign Language recognition, text conversion, and accessible communication technologies.

## 3. Specific Objectives

- Prepare and validate an Amharic Sign Language dataset.
- Develop a deep-learning model to recognize selected sign-language gestures.
- Implement real-time sign detection using a webcam.
- Explore continuous sign recognition and sign-to-text conversion.
- Develop a two-person real-time video communication interface.
- Support communication through text and voice.
- Explore converting text messages into visual sign-language representations.

## 4. Technologies

- Python
- PyTorch
- Ultralytics YOLO11n
- OpenCV
- XML annotations
- Pascal VOC and YOLO dataset formats

## 5. Dataset Preparation

The project uses the Amharic Sign Language Data Sets dataset.

Dataset preparation includes:

- XML annotation inspection and validation.
- Pascal VOC to YOLO format conversion.
- Training, validation, and test organization.
- Perceptual-hash similarity analysis.
- Group-aware dataset splitting to reduce exact-similarity leakage.

The prepared dataset preserves 11 original annotation classes, including `CHE` and `che`.

Dataset images and generated training artifacts are not included in this repository.

## 6. Project Structure

```text
Amharic_Sign_Language/
|
|-- scripts/
|   |-- analyze_similarity_clusters.py
|   |-- build_grouped_dataset.py
|   |-- check_near_duplicates.py
|   |-- inspect_annotations.py
|   |-- inspect_cluster_metadata.py
|   |-- inspect_cross_split_clusters.py
|   |-- inspect_duplicate_pairs.py
|   |-- live_detection.py
|   |-- prepare_yolo_dataset.py
|   |-- train_baseline.py
|
|-- results/
|-- runs/
|-- yolo_dataset/
|-- yolo_dataset_grouped/
|-- webcam_demo.png
|-- .gitignore
|-- README.md
```

## 7. Model Development and Evaluation

The project currently uses the YOLO11n object detection model to recognize 11 labeled sign classes.

The baseline model was evaluated on the independent test split of the grouped dataset.

### Test Evaluation Results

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

### Per-Class mAP@50-95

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

Evaluation generated:

- Precision and recall curves.
- F1 and PR curves.
- Confusion matrices.
- Prediction and ground-truth comparisons.

Results directory:

`runs/detect/results/final_test_evaluation`

## 8. Live Webcam Demonstration

The trained YOLO11n model supports live sign detection through a webcam.

![Live webcam sign detection](webcam_demo.png)

The application displays:

- Predicted sign class.
- Confidence score.
- Detection bounding box.
- A message when no sign is detected.

### Running the Application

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

## 9. Current Development Progress

- [x] Dataset structure inspection.
- [x] XML annotation validation.
- [x] YOLO dataset preparation.
- [x] Similarity and duplicate analysis.
- [x] Group-aware dataset splitting.
- [x] Grouped dataset validation.
- [x] YOLO11n baseline model training.
- [x] Independent model evaluation.
- [x] Real-time webcam sign detection.
- [x] Project documentation.

## 10. Planned System Development

### 10.1 Continuous Sign Language Recognition

Extend individual gesture detection toward recognizing sequences of signs and constructing meaningful messages.

### 10.2 Sign-to-Text Conversion

Convert recognized Amharic Sign Language gestures into readable text for hearing users.

### 10.3 Real-Time Video Communication

Develop a platform that allows deaf and hearing users to connect remotely through video calls.

### 10.4 Two-Way Communication

Enable hearing users to respond through text or voice and provide accessible responses for deaf users.

### 10.5 Text-to-Sign Representation

Explore using recorded sign-language videos or animations to represent messages visually.

## 11. Important Limitations

The current implementation focuses on detecting individual hand-character classes from webcam frames.

It does not yet perform continuous sign-language sentence recognition, complete sign-language translation, or two-person video communication.

The evaluation metrics describe performance on the prepared test dataset and do not guarantee equivalent accuracy in all real-world webcam conditions.

The exact-similarity grouping helps reduce one form of data leakage but does not guarantee independence across signers or recording sessions.

## 12. Academic Purpose

This project explores how computer vision, deep learning, and real-time communication technologies can contribute to accessible communication in the Ethiopian context.

Its long-term objective is to bridge communication between deaf and hearing people through an AI-powered real-time communication platform using Amharic Sign Language.

