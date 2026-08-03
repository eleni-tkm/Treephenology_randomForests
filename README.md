# Treephenology_randomForests

# 1.1 Objective

This workflow derives two vegetation phenology indicators for each pilot area:

- **Start of Season (SOS)** — the month vegetation begins actively greening.
- **End of Season (EOS)** — the month vegetation begins senescing.

These indicators are widely used to characterize vegetation dynamics, monitor shifts in growing seasons between years, and detect anomalies associated with drought, disturbance, or land-cover change.

The workflow consists of two stages:

1. A cloud-based processing service generates a consistent monthly NDVI time series for each year.
2. A rule-based algorithm derives reference SOS/EOS labels for training years, which are then used to train a machine-learning model capable of predicting SOS and EOS directly from monthly NDVI observations for new years, including years with noisy or incomplete observations.

---

# 1.2 Methodology

## 1.2.1 Training Data

For each year, a cloud-based Earth observation processing service (**openEO**, connected to the **Copernicus Data Space Ecosystem**) generates a monthly **Normalized Difference Vegetation Index (NDVI)** composite over the area of interest without requiring local download and processing of the Sentinel-2 archive.

For every Sentinel-2 acquisition:

- Red and Near-Infrared bands are converted from raw digital numbers to surface reflectance.
- The Scene Classification Layer (SCL) is used to identify and remove:
  - Clouds
  - Cloud shadows
  - Cirrus

NDVI is then calculated from the cloud-masked reflectance.

Within each calendar month, all valid NDVI observations are combined by selecting the **maximum NDVI value**, favouring the clearest and most vegetated observation while minimizing residual cloud contamination.

The result is a **12-layer annual NDVI stack**, containing one representative NDVI value per month.

Each annual stack is processed as a cloud job and downloaded locally for subsequent analysis.

---

## 1.2.2 Model Architecture and Training

For a set of reference years containing reliable observations, SOS and EOS are first estimated using a rule-based phenology algorithm.

The same procedure is applied to both indicators, operating on opposite sides of the seasonal NDVI peak.

The algorithm proceeds as follows:

1. Smooth the 12-month NDVI time series using a **Savitzky–Golay filter**.
2. Calculate the seasonal amplitude:
   - Maximum NDVI − Minimum NDVI
3. Define a dynamic threshold:

   ```
   Threshold = Minimum NDVI + 20% × Seasonal Amplitude
   ```

### Start of Season (SOS)

The algorithm searches **before the seasonal peak** for the first month where:

- NDVI rises above the threshold.
- NDVI continues increasing relative to the previous month.

### End of Season (EOS)

The algorithm searches **after the seasonal peak** for the first month where:

- NDVI falls below the threshold.
- NDVI continues decreasing relative to the previous month.

Pixels that never satisfy the required conditions remain unlabeled and receive a value of **0**, distinct from the valid month labels (1–12).

### EOS Gap Filling

For EOS estimation, missing monthly NDVI observations are filled using **linear interpolation** along the temporal axis to preserve seasonal shape.

Pixels are discarded only when fewer than **8 of 12 months** contain valid observations.

---

## 1.2.3 Random Forest Classifier

The rule-based labels are reliable only for years with relatively complete and noise-free NDVI observations.

To generalize beyond these reference years, separate **Random Forest** classifiers are trained for:

- SOS prediction
- EOS prediction

The classifiers learn to predict the rule-derived month directly from the **raw (unsmoothed)** monthly NDVI values.

Using raw NDVI enables prediction for unseen years without rerunning smoothing or threshold calculations.

### Training Samples

For each retained pixel:

**Features**

- 12 monthly NDVI values

**Target**

- SOS or EOS month (1–12)

Pixels are excluded when:

- No valid SOS/EOS label exists.
- Missing NDVI values occur (SOS).
- Fewer than the minimum required valid months exist (EOS).

Training samples from all reference years are pooled into a single dataset.

Where datasets become very large, they are randomly subsampled to a configurable maximum (**500,000 pixels** in the current implementation).

### Model Parameters

| Parameter | Value |
|-----------|-------|
| Classifier | Random Forest |
| Number of trees | 200 |
| Minimum leaf samples | 5 |
| Train/Test split | 80% / 20% |
| Split strategy | Stratified by month |
| Class weights | Balanced |
| Random seed | Fixed |

Balancing class weights reduces systematic under-prediction of months represented by fewer training pixels.

---

## 1.2.4 Evaluation Metrics

The trained Random Forest model is evaluated using a held-out test dataset.

### Overall Accuracy

The proportion of test pixels for which the predicted month exactly matches the reference month.

Although informative, accuracy alone may overestimate performance when one month dominates the dataset.

### Balanced Accuracy

Balanced accuracy computes accuracy independently for each month before averaging across all months.

This gives equal importance to rare and common months.

### Precision, Recall and F1 Score

Reported individually for every month:

- Precision
- Recall
- F1-score

A complete per-class classification report is generated together with the number of reference pixels available for each month.

### Confusion Matrix

A month-by-month confusion matrix summarizes prediction performance.

Diagonal values represent correct predictions.

Off-diagonal values indicate which months are commonly confused.

### Feature Importance

Random Forest feature importance is computed for all 12 monthly NDVI variables.

Importances are normalized to sum to one, indicating which months contribute most strongly to the classification.

### Error Distance

Prediction error is also expressed as the absolute difference (in months) between predicted and reference values.

Reported statistics include:

- Mean absolute error
- Median absolute error
- Percentage of exact predictions
- Percentage within one month
- Percentage within two months

This provides a more meaningful measure of prediction quality than accuracy alone.

---

## 1.2.5 Inference on New Years

For years outside the training period, the same monthly NDVI compositing workflow is first applied to generate a 12-month NDVI stack.

Missing observations are filled using:

- **Linear interpolation** (EOS)
- **Per-pixel median filling** (SOS)

The trained Random Forest classifier is then applied directly to every valid pixel.

No smoothing or threshold calculations are required during inference because prediction operates directly on the raw monthly NDVI observations.

---

# 1.3 Outputs

For every processed year, the workflow produces a raster containing the predicted:

- **Start of Season (SOS)** month, or
- **End of Season (EOS)** month

Valid outputs range from **1–12**, with:

| Value | Meaning |
|------|---------|
| 0 | No valid phenology indicator could be determined |
| 1–12 | Predicted month |

For reference (training) years, both outputs are available:

- Rule-based phenology raster
- Random Forest prediction raster

This enables direct comparison between algorithmic labels and machine-learning predictions.

## Additional Outputs

The workflow also generates:

- Trained Random Forest model
- Confusion matrix
- Feature importance plots
- Error-distance diagnostics
- Side-by-side comparison maps of:
  - Rule-based predictions
  - Random Forest predictions

These products provide both the operational prediction outputs and quantitative diagnostics for model evaluation and quality control.
