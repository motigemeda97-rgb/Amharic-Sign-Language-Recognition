\# Amharic Sign Language Recognition



An academic Machine Learning project exploring computer vision for recognizing Amharic sign-language hand characters using YOLO object detection.



\## Project Overview



The goal of this project is to develop a computer vision model that detects and classifies hand-sign images.



The current milestone focuses on image-based recognition using a labeled dataset. Future development may explore real-time webcam recognition and broader sign-language communication.



\## Technologies



\- Python

\- PyTorch

\- Ultralytics YOLO

\- OpenCV

\- XML annotations

\- Pascal VOC and YOLO dataset formats



\## Dataset



The project uses the \*\*Amharic Sign Language Data Sets\*\* dataset.



Dataset preparation includes:



\- XML annotation inspection and validation.

\- Pascal VOC to YOLO format conversion.

\- Training, validation, and test organization.

\- Perceptual-hash similarity analysis.

\- Group-aware dataset splitting to reduce exact-similarity leakage.



The current prepared dataset contains 11 distinct annotation labels. The 11 original annotation labels are preserved, including CHE and che, which have distinct original labels and visually different hand configurations.



Dataset images and generated training artifacts are not included in this repository.



\## Project Structure



```text

Amharic\_Sign\_Language/

â”œâ”€â”€ scripts/

â”‚   â”œâ”€â”€ analyze\_similarity\_clusters.py

â”‚   â”œâ”€â”€ build\_grouped\_dataset.py

â”‚   â”œâ”€â”€ check\_near\_duplicates.py

â”‚   â”œâ”€â”€ inspect\_annotations.py

â”‚   â”œâ”€â”€ inspect\_cluster\_metadata.py

â”‚   â”œâ”€â”€ inspect\_cross\_split\_clusters.py

â”‚   â”œâ”€â”€ inspect\_duplicate\_pairs.py

â”‚   â”œâ”€â”€ prepare\_yolo\_dataset.py

â”‚   â””â”€â”€ train\_baseline.py

â”œâ”€â”€ .gitignore

â””â”€â”€ README.md

```



\## Current Progress



\- \[x] Dataset structure inspection

\- \[x] XML annotation validation

\- \[x] YOLO dataset preparation

\- \[x] Similarity and duplicate analysis

\- \[x] Group-aware dataset splitting

\- \[x] Grouped dataset validation

\- \[ ] Baseline model training

\- \[ ] Model evaluation

\- \[ ] Webcam-based recognition



\## Important Limitations



This project currently focuses on still-image hand-character detection. It is not yet a continuous sign-language translation system.



The exact-similarity grouping helps reduce one form of data leakage but does not guarantee independence across signers or recording sessions.



\## Future Work



\- Train and evaluate a YOLO model.

\- Improve recognition accuracy.

\- Explore real-time webcam recognition.

\- Investigate continuous sign-language recognition.

\- Develop a communication interface for Deaf and hearing users.



\## Academic Purpose



Developed as a Machine Learning course project to explore computer vision and sign-language recognition.


## Model Evaluation

The YOLO11n baseline model was evaluated on the independent test split
of the grouped dataset.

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

The evaluation generated precision, recall, F1 and PR curves,
confusion matrices, and validation prediction comparisons.

Results directory: `runs/detect/results/final_test_evaluation`

### Limitations

These metrics describe performance on the prepared test dataset.
They do not guarantee equivalent accuracy in real-world webcam
conditions or on unseen signing environments.
