# Facial Expression Recognition Using Classical Computer Vision

Computer Vision course project · MATLAB
**Team:** Lamar Abdulhamid · Razan Almansouri · Fatimah Eid
**Instructor:** Dr. Hana Ali

A system that detects faces in an image or live video and classifies each face into one of seven emotions: angry, disgust, fear, happy, neutral, sad and surprise. It uses only classical computer vision methods, and compares three feature-and-classifier pipelines on the FER-2013 dataset.

![Live demo](figures/09_demo.jpg)

## Results

Tested on the official FER-2013 test set (7,178 images):

| Method | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| 1 · Gray-level histogram + nearest neighbor (baseline) | 35.12% | 0.374 | 0.393 | **0.382** |
| 2 · Bag-of-Features (SURF) + SVM | 27.25% | 0.251 | 0.303 | 0.234 |
| 3 · HOG + linear SVM (proposed) | **35.76%** | 0.346 | 0.325 | 0.333 |

For reference, human accuracy on FER-2013 is about 65%, and the best deep networks reach about 73%.

**Key findings**
- HOG + SVM gave the highest accuracy and the best scores on happy (F1 0.55) and neutral, but only slightly above the baseline.
- Bag-of-Features scored below the baseline: it was trained on a balanced subset of 3,052 images (one ninth of the data), and the forced balance made it predict *disgust* far too often (precision 0.05).
- The baseline scored unusually well on disgust (59.5% recall), likely because FER-2013 contains near-duplicate images shared between the training and test sets.
- The amount of data and the class balance mattered as much as the choice of features.

| HOG + SVM confusion matrix | What HOG sees |
|---|---|
| ![HOG confusion matrix](figures/07_cm_hog.jpg) | ![HOG visualization](figures/08_hog_visualization.png) |

## Pipeline

1. **Dataset:** [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013), 48 × 48 grayscale faces, 28,709 training and 7,178 test images.
2. **Preprocessing:** resizing (`imresize`), noise reduction with a 3 × 3 median filter (`medfilt2`), histogram equalization (`histeq`), normalization, and data augmentation (random horizontal flip + rotation up to ±10°), which doubles the training set to 57,418 images.
3. **Methods:**
   - Gray-level histogram (256 bins) + 1-nearest-neighbor (`knnsearch`)
   - Dense SURF + Bag-of-Features with 500 visual words + SVM (`bagOfFeatures`, `trainImageCategoryClassifier`)
   - HOG with 6 × 6 cells (`extractHOGFeatures`) + 21 one-vs-one linear SVMs (`fitcecoc`)
4. **Evaluation:** accuracy, precision, recall, F1-score (per class and macro-averaged), confusion matrices.
5. **Demo:** Viola-Jones face detection (`vision.CascadeObjectDetector`) + the HOG classifier, on photos and a live webcam feed.

![Preprocessing steps](figures/02_preprocessing.jpg)

## Repository structure

```
code/
  FER_Project.m        full pipeline: data, preprocessing, 3 methods, evaluation, photo demo
  live_demo.m          real-time webcam demo (needs fer_model.mat from FER_Project.m)
figures/               all result figures
results/
  results_summary.csv  comparison of the three methods
docs/
  FER_Final_Report.docx
  FER_Presentation.pptx
demo/
  live_demo.mp4        recording of the live webcam demo
```

## How to run

**Requirements:** MATLAB (tested on R2026b, MATLAB Online) with the Image Processing, Computer Vision, and Statistics and Machine Learning Toolboxes.

1. Download FER-2013 from Kaggle and unzip it so that the folders are `fer2013/train/<emotion>` and `fer2013/test/<emotion>`, next to `FER_Project.m`.
   In MATLAB: `unzip('archive.zip','fer2013')`
2. Open `code/FER_Project.m` and run it section by section with **Run and Advance**, or all at once with **Run**.
   - Preprocessing takes about 90 s; Bag-of-Features is the slowest step (15–30 min).
   - Results are reproducible (`rng(42)`).
3. For the photo demo, put an image named `myPhoto.jpg` in the folder and run section 7.
4. For the live demo, run `code/live_demo.m` (needs the MATLAB Support Package for USB Webcams; works in MATLAB Online).

The dataset itself is not included in this repository because of its size; download it from the Kaggle link above.

## References

1. I. J. Goodfellow et al., "Challenges in representation learning: A report on three machine learning contests," ICONIP, 2013.
2. N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," CVPR, 2005.
3. H. Bay et al., "Speeded-up robust features (SURF)," Computer Vision and Image Understanding, 2008.
4. G. Csurka et al., "Visual categorization with bags of keypoints," ECCV Workshop, 2004.
5. P. Viola and M. Jones, "Rapid object detection using a boosted cascade of simple features," CVPR, 2001.

Full reference list in the [report](docs/FER_Final_Report.docx).
