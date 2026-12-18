# Lip Product Object Detection

CSCI1409 Final Project · Option B · Aizat Kenges

This project fine-tunes YOLOv8n to locate lipsticks and lip glosses in phone photos. It tests whether stronger scale augmentation improves detection on personal photos and separately checks whether stronger non-maximum suppression (NMS) reduces extra boxes.

## Dataset

| Split | Own photos | ElmoData photos | Total |
|---|---:|---:|---:|
| Train | 19 | 143 | 162 |
| Validation | 22 | 41 | 63 |
| Test | 80 | 0 | 80 |

The test set contains 94 annotated objects and five background photos. It includes scenes with one product, several products, and no target product. The external source is [ElmoData’s Lipstick Dataset v1](https://universe.roboflow.com/elmodata/lipstick-dataset/dataset/1), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its annotations were mapped to the project’s single class, `0: lip_product`.

### Label format and rules

YOLO labels store `class_id x_center y_center width height` with normalized coordinates. Use one tight box for each identifiable physical lip product and separate boxes for products that touch. Ignore unrelated objects such as cups, bottles, and laptops. A background image has an empty label file. During review, check close or partially visible objects against the original photo before treating them as separate instances.

| Example | Expected labels |
|---|---|
| One identifiable lip gloss | One `lip_product` box |
| Two adjacent lip products | Two separate boxes |
| A scene with unrelated objects only | Empty label file |

The [Test dataset commit](https://github.com/aizatkenges/Lip-product-Object-Detection/commit/8eabee5a75dadfde91d27ae181dd2cbd7726248b) records the test-set upload.

## Experiments

- **Baseline** — fine-tune pretrained `yolov8n.pt` with the default `scale=0.50`.
- **Stronger augmentation** — fine-tune the same pretrained detector with `scale=0.75`.
- **NMS threshold** — compare `iou=0.70` and `iou=0.55` on the same seed-42 baseline checkpoint and Validation split.

Both training configurations use 100 epochs, batch size 16, image size 640, and seeds 42, 43, and 44. Every Test run uses the same confidence cutoff (`conf=0.25`) and NMS threshold (`iou=0.55`). AP@0.50 matches predictions to ground truth at IoU 0.50.

### Test results

Precision and recall are calculated from the saved operating-point counts at `conf=0.25`.

| Model | Seed | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---|---:|---:|---:|---:|---:|
| Baseline | 42 | 0.675 | 0.883 | 0.795 | 0.699 |
| Baseline | 43 | 0.530 | 0.936 | 0.850 | 0.746 |
| Baseline | 44 | 0.559 | 0.904 | 0.812 | 0.710 |
| Scale 0.75 | 42 | 0.607 | 0.904 | 0.865 | 0.764 |
| Scale 0.75 | 43 | 0.604 | 0.926 | 0.776 | 0.703 |
| Scale 0.75 | 44 | 0.592 | 0.957 | 0.865 | 0.764 |

**Test mAP@0.50, mean ± sample SD:** baseline **0.819 ± 0.028** and scale 0.75 **0.835 ± 0.051**. Stronger scale increased the mean by 0.016 and produced more variation across seeds. At seed 43, it reduced mAP@0.50 by 0.074. The three-run comparison shows a modest average gain with an inconsistent effect.

### NMS and error analysis

| Seed-42 baseline on Validation | Images with errors | Extra boxes | Missing boxes |
|---|---:|---:|---:|
| NMS IoU 0.70 | 13 | 11 | 7 |
| NMS IoU 0.55 | 8 | 5 | 7 |

Both NMS runs used the same seed-42 baseline checkpoint, the same 63 Validation images, and a fixed confidence cutoff of 0.25. Lowering NMS IoU to 0.55 reduced extra boxes from 11 to 5 while the total number of misses stayed at 7. This Validation comparison determined the NMS setting used for all six Test runs. The notebook illustrates 10 baseline Validation errors, including duplicate detections, misses against patterned fabric, crowded products, and false detections on background objects. One frame containing two touching products received one combined box.

## Reproduce the results

Use Python 3.13 and install the pinned dependencies from the repository root. The [experiment log](results/experiment_log.csv) records the training and evaluation runs, including an incomplete run.

```bash
python -m pip install -r requirements.txt
```

Seed 42 was trained in Colab on a Tesla T4. Seeds 43 and 44 were trained in Kaggle on GPU. The final Test evaluation used Colab on CPU with Ultralytics 8.4.246 and PyTorch 2.14.1+cpu.

The training commands below expect the original merged dataset at `lip_product_dataset/`, with `data.yaml` and paired `images/` and `labels/` folders under `train/`, `valid/`, and `test/`. The published Test split is available in [test/](test/). Use your saved copy of the original merged dataset for training. Repeat the paired commands with seeds 43 and 44.

```bash
yolo detect train model=yolov8n.pt data=lip_product_dataset/data.yaml epochs=100 batch=16 imgsz=640 seed=42 scale=0.50 project=runs name=baseline_seed42
yolo detect train model=yolov8n.pt data=lip_product_dataset/data.yaml epochs=100 batch=16 imgsz=640 seed=42 scale=0.75 project=runs name=scale075_seed42
```

### Recompute mAP without inference

From the repository root, run **Recompute mAP@0.50 from Saved Boxes** in `Lip_Product_Detection.ipynb`. In a fresh Colab session, run the pinned Ultralytics install cell and use the following setup in a separate cell. Then run the recomputation cell directly.

```python
!git clone https://github.com/aizatkenges/Lip-product-Object-Detection.git /content/Lip-product-Object-Detection
%cd /content/Lip-product-Object-Detection
```

The recomputation reads the saved boxes from this layout.

```text
results/
  ground_truth/
  baseline_seed42/labels/
  baseline_seed43/labels/
  baseline_seed44/labels/
  scale075_seed42/labels/
  scale075_seed43/labels/
  scale075_seed44/labels/
  test_results_by_seed.csv
  test_summary.csv
  map50_recomputed.csv
  training_validation_loss.png
```

The recomputation matched all six original mAP@0.50 values. The CSV records a zero difference for each run.

### Inference demo

In Colab, run the pinned Ultralytics install cell, then run **Inference Demo** with a new photo outside the three dataset splits. The cell downloads the seed-42 baseline checkpoint on its first run. It uses `conf=0.25` and NMS `iou=0.55` and displays the image with predicted boxes and confidence scores.

[baseline_seed42.pt](https://github.com/aizatkenges/Lip-product-Object-Detection/releases/download/v1.0/baseline_seed42.pt)
