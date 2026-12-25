# RoadSign — Traffic-Sign Detection and Recognition for ADAS

**Mohamed Taha El Qassid · Manal Houmaidy** — Data Engineering, 5th year, UIR
Advanced Computer Vision with Deep Neural Networks — supervised by **Pr. Najlae Boulajoul** — Topic C, 2026–2027

A two-stage system: **YOLOv8n** finds the signs (one class, trained on GTSDB), then **our CNN** names each one
(43 classes, trained on GTSRB). Output: one JSON record per image.

## Key results (official test sets)

| Measure | Result | Target |
|---|---|---|
| Signs found and correctly named | 96.4% | ≥ 80% |
| Detector AP50 (YOLOv8n) | 0.991 | ≥ 0.85 |
| Speed, full system (GPU T4) | 14.3 ms / image | ≤ 50 ms |
| Size, detector + classifier | 9.1 MB | ≤ 20 MB |
| Recall on small signs (< 32 px) | 0.938 | ≥ 0.70 |
| Classifier macro-F1 (GTSRB) | 0.869 (partial) | ≥ 0.95 |

## Contents

| Folder | Files |
|---|---|
| `report/` | `RoadSign_Report.pdf`: final technical report |
| `presentation/` | `RoadSign_ADAS_Acceptance_Review.pptx`: client acceptance review slides |
| `code/` | `RoadSign_notebook.ipynb`: full pipeline (data, baseline, CNN, ResNet18, YOLOv8n, Faster R-CNN, final evaluation)<br>`roadsign_demo.py`: demo on any photo<br>`RoadSign_models_and_limitations.html` / `.ipynb`: trained models, results and limitations, with outputs |
| `models/` | `yolo_best.pt` (detector, 6.5 MB), `sign_cnn.pt` (classifier, 2.5 MB) |
| `results/` | compliance table, experiments, errors, JSON example, split, figures, YOLO training curves |

## How to run

**Full pipeline:** import `code/RoadSign_notebook.ipynb` on Kaggle, set *GPU T4* and *Internet ON*, then *Run All* (about 1 hour).
The datasets are downloaded automatically from the official archive.

**Demo on a photo:** put `roadsign_demo.py`, `yolo_best.pt` and `sign_cnn.pt` in the same folder, then:

```bash
pip install ultralytics gradio
python roadsign_demo.py photo.jpg     # saves photo_result.jpg + photo_result.json
python roadsign_demo.py               # opens the web app
```

## Data

- GTSDB — Houben et al., *Detection of traffic signs in real-world images*, IJCNN 2013.
- GTSRB — Stallkamp et al., *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition*, Neural Networks 2012.
