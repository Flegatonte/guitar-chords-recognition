**Guitar Chord Recognition**

*Geometry-driven computer vision and machine learning for guitar chord classification from video.*

A collaborative university project that recognizes guitar chords from fixed-camera footage of the fretboard. Instead of learning visual representations end to end, the system reconstructs the fretboard geometry, extracts a compact hand-position descriptor and uses a Random Forest classifier to identify the chord.

**Documentation**

- [Project presentation](docs/presentation.pdf)

**Co-authors:** [Gloria Fiammengo (@Flegatonte)](https://github.com/Flegatonte) and [@xrushofblood](https://github.com/xrushofblood). The project was developed jointly on a shared workstation; the [original collaborative repository](https://github.com/xrushofblood/Guitar-Chords-Recognition) contains the original development history.

**Technical overview**

| Component | Implementation |
| :--- | :--- |
| Input | Pre-recorded video, fixed camera focused on the fretboard |
| Chord vocabulary | A, Am, C, D, Dm, E, Em, G, N (null / transition) |
| Geometry | CLAHE, Sobel gradients, Hough transform, morphology and line reconstruction |
| Hand representation | Fretboard-constrained skin and edge masks |
| Feature vector | 18 skin densities + 18 edge indicators + 2 hand-position coordinates |
| Classifier | Random Forest (1,000 trees, maximum depth 20) |
| Evaluation | Source-video-disjoint holdout and stratified grouped cross-validation |
| Video inference | Grid caching, EMA smoothing, jump rejection, frame skipping and confidence-based state transitions |

**Pipeline**

```text
Annotated videos
      │
      ▼
Frame extraction from labeled segments
      │
      ▼
String detection (Sobel Y + Hough)
      │
      ▼
Fret detection (Sobel X + geometric projection)
      │
      ▼
18-cell fretboard grid + hand mask
      │
      ▼
38-dimensional geometric descriptor
      │
      ▼
Random Forest classification
      │
      ▼
Temporal smoothing + annotated video
```

The feature extractor reconstructs six strings and four fret boundaries (nut and first three frets), yielding 18 string–fret cells. CLAHE and morphological filtering improve geometric detection; skin and edge density within each cell encode local hand position. A global hand-position proxy complements the spatial descriptor.

Training uses strict geometry extraction. During inference, an EMA-smoothed cache and jump veto preserve the most recent reliable grid when the hand occludes the fretboard.

**Dataset and experimental design**

The dataset was collected and annotated specifically for the project, using two guitars and varying backgrounds and lighting. JSON timestamps identify active chords and null/transition states. Active segments are sampled at 25%, 50% and 75% of their duration; null segments at their midpoint.

The archive contains 129 annotation files, 1,291 raw feature vectors and 1,088 cleaned vectors across 128 source videos. Cleaning retains all active-chord samples and empty-fretboard examples while limiting transition samples. Raw videos and extracted frames are not included; the feature CSVs are sufficient to train the classifier.

**Results**

The revised evaluation groups all frames by their originating video, regardless of whether a frame is labeled as an active chord or a null transition.

| Metric | Revised evaluation |
| :--- | ---: |
| Training partition | 862 frames / 102 videos |
| Test partition | 226 frames / 26 videos |
| Shared source videos | 0 |
| Internal cross-validation accuracy | 80.16% |
| Test accuracy | **79.65%** |
| Macro F1 (test) | 0.79 |
| Weighted F1 (test) | 0.77 |

![Confusion matrix — source-video-disjoint evaluation](data/visualizations/confusion_matrix.png)

The historical implementation grouped by the first three filename tokens, including the frame label. As a result, 19 source videos appeared in both train and test. The original 83.16% test accuracy is superseded by the corrected result above.

The model was retrained from the supplied feature table using the original selected hyperparameters and scikit-learn 1.8.0. Because those parameters had been explored on the original full table, this rerun is a corrected split evaluation, not an independent external validation. The revised grid-search script restricts future tuning to training videos.

The full classification report is available in [results/evaluation.txt](results/evaluation.txt).

**Feature analysis**

![Feature separation analysis](data/visualizations/feature_separation_plot.png)

The historical exploratory analysis compares feature-space distances between samples of the same and different chords. It motivates the geometric representation but is not a substitute for held-out classification metrics.

**Installation**

Python 3.11+ (validated for model training on Python 3.12). Install the declared dependencies in a dedicated environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the following commands from the repository root.

**Train and evaluate**

The cleaned feature table is included, so the model can be trained without the original video dataset.

```bash
python src/models/train_model.py
```

This command performs grouped cross-validation, evaluates the held-out source videos, saves a confusion matrix and refits the final deployment model on the available features. The generated model is written to `models/guitar_chord_rf_model.pkl` and excluded from version control.

Optional grouped hyperparameter search (computationally expensive):

```bash
python src/models/grid_search.py
```

The search reports candidates on the training partition only. To evaluate another configuration, update the fixed parameters in `train_model.py` deliberately and document the experimental change.

**Video inference**

After generating the model, launch JupyterLab from the repository root and open `predict_video.ipynb`:

```bash
jupyter lab
```

The notebook uses a desktop file picker (Tkinter) to select a local video. Run its cells to reconstruct the fretboard, classify sampled frames, stabilize predictions and export an annotated video under `data/processed_videos/`. A desktop environment with Tkinter available is needed for the picker.

Use only locally generated or trusted serialized models.

**Rebuild the feature dataset (optional)**

To reproduce preprocessing, supply the original video files under `data/raw_videos/`, matching the names in `data/annotations/`. Without those videos, use the included feature CSVs instead.

```bash
python src/data_preprocessing/data_ingestion.py
python src/features/feature_extraction.py
python src/features/data_cleaner.py
```

**Repository structure**

```text
data/
├── annotations/              JSON segment labels
├── extracted_features/       Raw and cleaned feature tables
└── visualizations/           Feature analysis and confusion matrix
notebooks/                    Exploratory computer vision experiments
src/
├── data_preprocessing/       Frame extraction
├── features/                 Geometry, descriptors and dataset cleaning
└── models/                   Grouped evaluation, training and tuning
models/                       Locally generated model
results/                      Revised evaluation report
tests/                        Data and split regression tests
predict_video.ipynb           Video inference and temporal filtering
requirements.txt
```

Run the data regression tests:

```bash
python -m unittest discover -s tests -v
```

**Limitations**

- Fixed camera and a limited vocabulary of eight chords plus null/transition.
- No evaluation on an external guitar dataset or unseen recording setup.
- Hard-coded skin thresholds can be sensitive to skin tone and lighting.
- Static null detection remains difficult: recall is 0.26 in the revised test.
- Confidence-based smoothing mitigates prediction flicker, but a separate quantitative video-level benchmark is not included.
- End-to-end video inference and frame extraction require OpenCV and appropriate input footage; they were not rerun in this revision.

The original project is collaborative academic work. No software license is declared in this copy.
