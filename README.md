
# Resource-Aware Ensemble CNN-GRU for Reliable Fall Detection in Edge-Enabled IoT Environments

An ensemble CNN-GRU framework for accurate and computationally efficient fall detection in elderly people and individuals with disabilities, exploiting complementary spatial feature representations and temporal dependencies in wearable inertial sensor measurements.

# Overview

The proposed **Resource-Aware Ensemble CNN-GRU for Reliable Fall Detection in Edge-Enabled IoT Environments** framework integrates three architecturally diverse CNN-GRU models to distinguish fall-related movements from activities of daily living (ADLs).

The framework incorporates CNN-based hierarchical spatial feature extraction, GRU-based temporal dependency modelling, and probability-level ensemble fusion to improve fall detection performance and prediction reliability.

The study investigates:

- Wearable inertial sensor-based fall detection.
- Spatial feature extraction using convolutional neural networks.
- Temporal dependency modelling using gated recurrent units.
- Architectural diversity and ensemble probability fusion.
- Participant-independent training, validation, and testing.
- Comparative evaluation against CNN, GRU, and hybrid CNN-GRU baseline models.
- Ensemble-member ablation analysis.
- Probabilistic prediction reliability.
- Participant-level generalisation.
- Statistical performance validation.
- Computational complexity and inference efficiency.
- Comparative evaluation against state-of-the-art fall detection models.

The framework is evaluated using the publicly available **KFall dataset**.

# System Model
<p align="center">
<img src="https://github.com/shahid3167/E-CNN-GRU-Fall-Detection/blob/main/Figures/SystemModel.png" width="900" height="800">

<p align="left">
System model of the proposed E-CNN-GRU Framework for fall detection and activity monitoring.

# Wearable Sensor-Based Fall Detection Framework

The proposed framework processes multivariate inertial sensor measurements acquired from wearable sensing devices to identify fall-related movement patterns.

The CNN components extract hierarchical motion features from multichannel sensor sequences, while the GRU components capture temporal dependencies associated with changes in human movement dynamics.

Three independently trained CNN-GRU models generate individual fall probabilities, which are subsequently aggregated through probability-level ensemble fusion to produce the final fall detection decision.

The framework consists of:

- Wearable inertial sensing.
- Sensor data acquisition and preprocessing.
- Temporal observation window generation.
- CNN-based spatial feature extraction.
- GRU-based temporal dependency modelling.
- Ensemble probability fusion.
- Binary fall detection.
- Potential fall-alert generation.

<p align="center">
  <img src="Results/SystemModel.png" width="900">
</p>

<p align="center">
  System architecture of the proposed wearable sensor-based E-CNN-GRU framework for fall detection.
</p>

# Features

- **Multichannel inertial sensing:** Integrates accelerometer, gyroscope, and Euler-angle measurements to characterise human movement dynamics.
- **Hierarchical spatial feature extraction:** Employs convolutional layers with diverse filter configurations and kernel sizes to capture complementary motion patterns.
- **Temporal dependency modelling:** Utilises GRU layers to learn sequential relationships within extracted motion feature representations.
- **Architectural diversity:** Integrates three independently trained CNN-GRU models with different convolutional depths, recurrent units, and dropout configurations.
- **Ensemble probability fusion:** Aggregates individual model predictions to improve probabilistic prediction reliability.
- **Participant-independent evaluation:** Maintains mutually exclusive participant identities across training, validation, and testing partitions.
- **Class imbalance handling:** Incorporates balanced class weights during model training.
- **Baseline comparative analysis:** Evaluates the proposed framework against CNN, GRU, and hybrid CNN-GRU architectures.
- **Ablation analysis:** Investigates the individual contributions of ensemble members and their combined predictions.
- **Statistical validation:** Employs McNemar's test, Holm correction, and participant-clustered bootstrap confidence intervals.
- **Computational assessment:** Examines parameter count, model storage requirements, total inference time, and average inference latency.

# Dataset

The proposed E-CNN-GRU framework is evaluated using the **KFall dataset**, a publicly available wearable inertial sensor dataset containing recordings of simulated falls and activities of daily living.

Dataset source:

[KFall Dataset on Kaggle](https://www.kaggle.com/datasets/usmanabbasi2002/kfall-dataset/data)

## Dataset Characteristics

| Dataset Characteristic | Description |
|:-----------------------|:------------|
| Dataset | KFall |
| Participants | 32 |
| Total activity types | 36 |
| Fall activity types | 15 |
| Non-fall activity types | 21 |
| Total recordings | 5,075 |
| Fall recordings | 2,346 |
| Non-fall recordings | 2,729 |
| Total sensor observations | 3,995,100 |
| Sensor measurements | Acceleration, angular velocity, and Euler angles |
| Input channels | 9 |
| Sampling frequency | 100 Hz |
| Observation window | 2 seconds |
| Input dimensions | 200 × 9 |
| Evaluation strategy | Participant-independent |

## Sensor Measurements

Each input observation contains nine inertial sensor features.

| Sensor Measurement | Input Features |
|:-------------------|:---------------|
| Accelerometer | AccX, AccY, AccZ |
| Gyroscope | GyrX, GyrY, GyrZ |
| Euler angles | EulerX, EulerY, EulerZ |

## Participant-Independent Data Partitioning

The dataset is partitioned according to participant identities to minimise information leakage and evaluate generalisation to previously unseen individuals.

| Data Partition | Participants | Observation Windows |
|:---------------|-------------:|--------------------:|
| Training | 22 | 21,386 |
| Validation | 5 | 4,839 |
| Testing | 5 | 4,445 |
| **Total** | **32** | **30,670** |

Participants assigned to one partition are excluded from the remaining partitions.

## Test Dataset Distribution

| Activity Category | Test Windows |
|:------------------|-------------:|
| Non-fall | 3,744 |
| Fall | 701 |
| **Total** | **4,445** |

# Repository Structure

The following structure is recommended for organising the experimental implementation and research outputs.

```text
E-CNN-GRU-Fall-Detection/
│
├── notebooks/
│   ├── Data_Preprocessing.ipynb
│   ├── Exploratory_Data_Analysis.ipynb
│   ├── Baseline_Models.ipynb
│   ├── E_CNN_GRU.ipynb
│   └── Comparative_Analysis.ipynb
│
├── data/
│   └── README.md
│
├── models/
│   ├── ECNNGRU_Member_1_Final_Model.keras
│   ├── ECNNGRU_Member_2_Final_Model.keras
│   └── ECNNGRU_Member_3_Final_Model.keras
│
├── Results/
│   ├── figures/
│   ├── classification/
│   ├── ablation/
│   ├── statistical/
│   └── computational/
│
├── README.md
├── requirements.txt
└── LICENSE
```

# Methodology

The proposed E-CNN-GRU framework combines convolutional feature learning, recurrent temporal modelling, and ensemble probability fusion within a unified deep learning architecture for wearable sensor-based fall detection.

The experimental methodology consists of the following stages.

# Architecture of Ensemble CNN-GRU Framework
<p align="center">
<img src="https://github.com/shahid3167/E-CNN-GRU-Fall-Detection/blob/main/Figures/E%E2%80%91CNN%E2%80%91GRU%20Ensemble%20Fall%20Detection%20Flowchart.png" width="900" height="800">

<p align="left">
System model of the proposed E-CNN-GRU Framework for fall detection and activity monitoring.

## 1. Data Preprocessing

Multivariate inertial sensor recordings from the KFall dataset are processed to prepare input sequences for model development and evaluation.

The preprocessing procedure includes:

- Loading wearable inertial sensor recordings.
- Identifying fall and non-fall activity recordings.
- Extracting accelerometer, gyroscope, and Euler-angle measurements.
- Validating sensor observations and temporal information.
- Segmenting sensor recordings into observation windows.
- Assigning binary fall and non-fall labels.
- Normalising sensor features using training-derived parameters.
- Preparing input sequences for deep learning models.

Each observation window contains **200 temporal observations across nine sensor channels**, resulting in an input dimension of **200 × 9**.

## 2. Participant-Independent Data Partitioning

A participant-independent evaluation strategy is adopted to assess the generalisation capabilities of the proposed framework.

The dataset is divided into three mutually exclusive partitions:

- **Training:** 22 participants.
- **Validation:** 5 participants.
- **Testing:** 5 participants.

The training partition is used for model parameter learning, the validation partition supports model selection, and the independent test partition is reserved for final performance evaluation.

## 3. Baseline Model Development

Three baseline deep learning architectures are implemented to examine the individual and combined contributions of convolutional and recurrent learning.

| Baseline Model | Description |
|:---------------|:------------|
| BCNN | Baseline Convolutional Neural Network |
| BGRU | Baseline Gated Recurrent Unit |
| BHM | Baseline Hybrid CNN-GRU Model |

The BCNN model captures local motion features through convolutional operations, while the BGRU model learns temporal dependencies within sensor sequences.

The BHM architecture integrates convolutional feature extraction and GRU-based temporal modelling within a single hybrid network.

These baseline architectures provide reference models for evaluating the effectiveness of the proposed ensemble framework.

## 4. CNN-Based Spatial Feature Extraction

The CNN component extracts hierarchical feature representations from multivariate inertial sensor sequences.

The convolutional architecture incorporates:

- One-dimensional convolutional layers.
- Multiple convolutional filters.
- Diverse convolutional kernel sizes.
- Rectified Linear Unit (ReLU) activation.
- Batch normalisation.
- Max-pooling operations.

These operations transform the original sensor measurements into learned feature sequences while preserving their temporal organisation for subsequent recurrent processing.

## 5. GRU-Based Temporal Dependency Modelling

The GRU component processes the extracted convolutional feature sequences to capture temporal relationships associated with human movement dynamics.

The recurrent architecture incorporates:

- Update gates.
- Reset gates.
- Candidate hidden-state representations.
- Recurrent hidden-state transitions.

The GRU mechanism captures relevant temporal dependencies while regulating the retention and updating of sequential motion information.

## 6. E-CNN-GRU Ensemble Architecture

The proposed framework integrates three independently trained CNN-GRU models with diverse architectural configurations.

The architectural diversity enables individual ensemble members to learn complementary spatial feature representations and temporal dependencies.

### Ensemble Member Configurations

| Architectural Parameter | Member 1 | Member 2 | Member 3 |
|:------------------------|:---------|:---------|:---------|
| Input dimensions | 200 × 9 | 200 × 9 | 200 × 9 |
| Convolutional filters | 16, 32 | 32, 64 | 16, 32, 64 |
| Kernel sizes | 3, 3 | 5, 3 | 7, 5, 3 |
| GRU units | 32 | 48 | 64 |
| Batch normalisation | Yes | Yes | Yes |
| Max-pooling size | 2 | 2 | 2 |
| Dropout rate | 0.20 | 0.25 | 0.30 |
| Output activation | Sigmoid | Sigmoid | Sigmoid |

The complete ensemble architecture comprises **68,403 parameters**.

<p align="center">
  <img src="Results/ECNNGRU_Architecture.png" width="900">
</p>

<p align="center">
  Architectural representation of the proposed E-CNN-GRU ensemble framework integrating spatial feature extraction, temporal dependency modelling, and probability-level fusion.
</p>

## 7. Ensemble Probability Fusion

Each independently trained CNN-GRU model generates a posterior probability representing the likelihood of a fall event within an input observation window.

The individual model probabilities are aggregated through equal-weight soft voting.

The ensemble fall probability is expressed as:

$$
p_i^{ens} = \frac{1}{M}\sum_{m=1}^{M}p_i^{(m)}
$$

where:

- **M** represents the number of ensemble members.
- **pᵢ⁽ᵐ⁾** denotes the fall probability generated by the m-th CNN-GRU model.
- **pᵢᵉⁿˢ** represents the aggregated ensemble fall probability.

For the proposed framework, **M = 3**.

The aggregated probability is subsequently converted into a binary fall or non-fall decision using a predefined classification threshold.

## 8. Model Training Configuration

The baseline models and individual CNN-GRU ensemble members are implemented using TensorFlow and Keras.

| Training Parameter | Configuration |
|:-------------------|:--------------|
| Optimiser | Adam |
| Initial learning rate | 0.001 |
| Loss function | Binary cross-entropy |
| Batch size | 128 |
| Maximum epochs | 100 |
| Early stopping patience | 15 |
| CNN activation | ReLU |
| GRU activation | tanh |
| Output activation | Sigmoid |
| Class imbalance handling | Balanced class weights |

The ensemble members are trained independently, with model selection based on validation loss.

## 9. Fall Detection Performance Evaluation

The proposed E-CNN-GRU framework and baseline models are evaluated using the independent test partition.

The evaluation considers:

- Accuracy.
- Precision.
- Recall.
- Specificity.
- F1-score.
- Balanced accuracy.
- Matthews correlation coefficient (MCC).
- ROC-AUC.
- Average precision (AP).
- Confusion matrix.

## 10. Ablation Analysis

An ablation study is conducted to investigate the contributions of individual CNN-GRU members and ensemble probability fusion.

Each ensemble member is independently evaluated using the same participant-independent test dataset.

The analysis examines:

- Individual member detection performance.
- Ensemble detection performance.
- Misclassification rates.
- Log loss.
- Brier score.
- ROC-AUC and average precision.

The objective is to examine whether ensemble probability fusion improves prediction reliability beyond the performance of individual CNN-GRU architectures.

## 11. Participant-Level Generalisation

The proposed framework is evaluated independently across five unseen test participants.

The participant-level analysis investigates:

- Variability in detection performance across individuals.
- Generalisation to unseen movement characteristics.
- Individual ensemble-member performance.
- Consistency of ensemble-based predictions.

## 12. Statistical Performance Validation

Statistical analysis is conducted to examine the observed performance differences between the proposed E-CNN-GRU framework and the baseline models.

The statistical evaluation incorporates:

- Pairwise McNemar's tests.
- Holm correction for multiple comparisons.
- Paired participant-clustered bootstrap analysis.
- 5,000 bootstrap resampling iterations.
- 95% confidence intervals.

Participant-clustered bootstrap resampling accounts for dependencies associated with overlapping sensor windows and repeated observations from individual participants.

## 13. Computational Performance Evaluation

The computational analysis examines the trade-off between fall detection effectiveness and computational efficiency.

The evaluation considers:

- Total model parameters.
- Trainable model parameters.
- Estimated FP32 weight storage.
- Total inference time.
- Average inference latency.

The computational characteristics of the proposed framework are also compared with reported results from existing fall detection models.

---

# How to Run

## Requirements

The experimental framework is developed using Python and the following scientific computing and deep learning libraries:

- TensorFlow
- Keras
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook

Once the requirements file has been configured, install the dependencies using:

```bash
pip install -r requirements.txt
```

## Clone the Repository

```bash
git clone https://github.com/shahid3167/E-CNN-GRU-Fall-Detection.git
```

Navigate to the repository directory:

```bash
cd E-CNN-GRU-Fall-Detection
```

## Dataset Preparation

Download the KFall dataset from:

https://www.kaggle.com/datasets/usmanabbasi2002/kfall-dataset/data

Extract the dataset and organise the sensor recordings and annotation files according to the directory paths specified in the experimental notebooks.

The dataset is not redistributed through this repository.

## Run the Experimental Notebooks

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Execute the experimental notebooks sequentially to perform:

1. Dataset loading and preprocessing.
2. Exploratory data analysis.
3. Participant-independent data partitioning.
4. Baseline model development and evaluation.
5. Individual CNN-GRU member training.
6. Ensemble probability fusion.
7. Fall detection performance evaluation.
8. Ablation analysis.
9. Participant-level generalisation analysis.
10. Statistical performance validation.
11. Computational performance evaluation.
12. Comparative analysis.

Notebook names and directory paths should correspond to the final repository implementation.

---

# Results

The proposed E-CNN-GRU framework is evaluated in terms of fall detection performance, probabilistic prediction reliability, participant-level generalisation, statistical performance, and computational efficiency.

## Fall Detection Performance

| Evaluation Metric | E-CNN-GRU |
|:------------------|----------:|
| Accuracy | 99.80% |
| Precision | 99.01% |
| Recall | 99.71% |
| Specificity | 99.81% |
| F1-score | 99.36% |
| Balanced accuracy | 99.76% |
| Matthews correlation coefficient | 0.9924 |
| ROC-AUC | 0.999972 |
| Average precision | 0.999858 |

The proposed framework correctly classifies **4,436 out of 4,445 test windows**, producing only nine misclassified windows.

## Confusion Matrix

| Actual Class | Predicted Non-Fall | Predicted Fall |
|:-------------|-------------------:|---------------:|
| Non-fall | 3,737 | 7 |
| Fall | 2 | 699 |

The proposed framework produces:

- True negatives: 3,737.
- True positives: 699.
- False positives: 7.
- False negatives: 2.

<p align="center">
  <img src="Results/ConfusionMatrix.png" width="850">
</p>

<p align="center">
  Confusion matrices of the baseline models and the proposed E-CNN-GRU framework.
</p>

## Comparative Performance Against Baseline Models

| Model | Accuracy (%) | Precision (%) | Recall (%) | Specificity (%) | F1-score (%) |
|:------|-------------:|--------------:|-----------:|----------------:|-------------:|
| BCNN | 93.86 | 72.77 | 97.57 | 93.16 | 83.36 |
| BGRU | 93.21 | 70.80 | 96.86 | 92.52 | 81.81 |
| BHM | 98.34 | 91.41 | 98.72 | 98.26 | 94.92 |
| **E-CNN-GRU** | **99.80** | **99.01** | **99.71** | **99.81** | **99.36** |

The proposed E-CNN-GRU framework achieves higher detection performance than all three baseline models across the reported metrics.

<p align="center">
  <img src="Results/AveragePerformance.png" width="900">
</p>

<p align="center">
  Comparative fall detection performance of the proposed E-CNN-GRU framework and baseline models.
</p>

## ROC and Precision-Recall Analysis

| Model | ROC-AUC | Average Precision |
|:------|--------:|------------------:|
| BCNN | 0.988433 | 0.924950 |
| BGRU | 0.977302 | 0.880217 |
| BHM | 0.994342 | 0.964677 |
| **E-CNN-GRU** | **0.999972** | **0.999858** |

<p align="center">
  <img src="Results/ROCAUC-PR.png" width="900">
</p>

<p align="center">
  Receiver operating characteristic and precision-recall curves of the evaluated fall detection models.
</p>

## Ablation Study Results

| Model | Accuracy (%) | Precision (%) | Recall (%) | Specificity (%) | F1-score (%) |
|:------|-------------:|--------------:|-----------:|----------------:|-------------:|
| CNN-GRU Member 1 | 99.78 | 99.29 | 99.29 | 99.87 | 99.29 |
| CNN-GRU Member 2 | 99.75 | 98.59 | 99.86 | 99.73 | 99.22 |
| CNN-GRU Member 3 | 99.82 | 99.15 | 99.71 | 99.84 | 99.43 |
| E-CNN-GRU | 99.80 | 99.01 | 99.71 | 99.81 | 99.36 |

Although individual ensemble members achieve marginally higher values for certain detection metrics, the proposed ensemble framework achieves the highest ROC-AUC and average precision, together with the lowest log loss and Brier score.

### Probabilistic Prediction Reliability

| Comparison | Log Loss Reduction (%) | Brier Score Reduction (%) |
|:-----------|-----------------------:|--------------------------:|
| E-CNN-GRU vs Member 1 | 43.22 | 25.59 |
| E-CNN-GRU vs Member 2 | 47.65 | 37.76 |
| E-CNN-GRU vs Member 3 | 29.11 | 11.32 |

These findings demonstrate the contribution of ensemble probability fusion to probabilistic prediction reliability.

<p align="center">
  <img src="Results/AblationErrorAnalysis.png" width="900">
</p>

<p align="center">
  Comparative error and probabilistic prediction analysis of individual CNN-GRU members and their ensemble.
</p>

## Participant-Level Generalisation

The proposed E-CNN-GRU framework maintains high detection performance across five unseen test participants.

| Evaluation Metric | Performance Range |
|:------------------|:------------------|
| Accuracy | 99.69% to 100% |
| Precision | 98.47% to 100% |
| Recall | 99.23% to 100% |
| F1-score | 98.85% to 100% |

<p align="center">
  <img src="Results/ParticipantLevelHeatmap.png" width="900">
</p>

<p align="center">
  Participant-level detection performance of individual CNN-GRU members and the proposed ensemble framework.
</p>

## Statistical Analysis

### Holm-Adjusted McNemar's Test

| Model Comparison | Adjusted p-value |
|:-----------------|-----------------:|
| E-CNN-GRU vs BCNN | 1.19 × 10⁻⁷³ |
| E-CNN-GRU vs BGRU | 3.77 × 10⁻⁸⁸ |
| E-CNN-GRU vs BHM | 9.22 × 10⁻¹⁹ |

The reported adjusted p-values remain below the significance threshold of 0.05, subject to the independence assumption of McNemar's test.

### Participant-Clustered Bootstrap Analysis

| Model Comparison | Accuracy Improvement (Percentage Points) | 95% Confidence Interval |
|:-----------------|-----------------------------------------:|:-----------------------|
| E-CNN-GRU vs BCNN | 5.94 | [3.67, 8.29] |
| E-CNN-GRU vs BGRU | 6.59 | [5.52, 7.59] |
| E-CNN-GRU vs BHM | 1.46 | [0.80, 2.15] |

The positive confidence intervals support the observed performance improvements of the proposed framework over the baseline models while accounting for within-participant dependencies.

The limited number of independent test participants should be considered when interpreting population-level statistical generalisation.

<p align="center">
  <img src="Results/PairedBootstrap.png" width="900">
</p>

<p align="center">
  Participant-clustered bootstrap confidence intervals for comparative performance improvements.
</p>

## Computational Efficiency

| Computational Metric | E-CNN-GRU |
|:---------------------|----------:|
| Total parameters | 68,403 |
| Trainable parameters | 67,891 |
| Estimated FP32 weight size | 0.2736 MB |
| Total inference time | 2.2780 s |
| Average inference latency | 0.4509 ms/window |

The computational findings highlight a favourable trade-off between fall detection effectiveness, architectural complexity, model storage requirements, and inference efficiency.

The reported FP32 weight size represents estimated parameter storage rather than the complete serialised model file size.

Inference measurements correspond to the experimental computing environment and do not represent inference performance on a deployed wearable or embedded device.

## State-of-the-Art Comparative Analysis

The proposed E-CNN-GRU framework is compared with existing fall detection models in terms of:

- Accuracy.
- Precision.
- Recall.
- Specificity.
- F1-score.
- Model parameter count.
- Model storage requirements.
- Total inference time.
- Average inference latency.

The comparative findings demonstrate that the proposed framework maintains competitive computational requirements while achieving high reported fall detection performance.

Differences in datasets, evaluation protocols, input dimensions, model storage formats, and hardware configurations should be considered when interpreting cross-study comparisons.

Detailed comparative results are presented in the associated research manuscript.

---

# Example Output

An illustrative execution of the proposed framework produces the following sequence:

```text
E-CNN-GRU Fall Detection Framework Running...

Loading KFall dataset...
Validating inertial sensor recordings...
Extracting nine-channel sensor measurements...
Generating temporal observation windows...
Creating participant-independent data partitions...
Normalising sensor features...
Training BCNN baseline model...
Training BGRU baseline model...
Training BHM baseline model...
Training CNN-GRU Member 1...
Training CNN-GRU Member 2...
Training CNN-GRU Member 3...
Performing ensemble probability fusion...
Evaluating fall detection performance...
Conducting ensemble ablation analysis...
Evaluating participant-level generalisation...
Performing statistical validation...
Analysing computational performance...

Test windows: 4445
Correct predictions: 4436
Misclassified windows: 9

Accuracy: 99.80%
Precision: 99.01%
Recall: 99.71%
Specificity: 99.81%
F1-score: 99.36%

Total parameters: 68403
Estimated FP32 weight size: 0.2736 MB
Total inference time: 2.2780 s
Average inference latency: 0.4509 ms/window

Experiment completed.
```

*This output is illustrative and may differ from the actual notebook execution output.*

---

# Figures and Experimental Outputs

The `Results/` directory is intended to contain the figures and experimental outputs generated during the study.

## System Architecture

- Wearable sensor-based fall detection system architecture.
- CNN-based spatial feature extraction architecture.
- GRU-based temporal dependency modelling architecture.
- Proposed E-CNN-GRU ensemble architecture.
- Probability-level ensemble fusion mechanism.

## Exploratory Data Analysis

- Fall and non-fall activity distribution.
- Participant-level activity distribution.
- Accelerometer measurements.
- Gyroscope measurements.
- Euler-angle measurements.
- Sensor feature correlation matrix.
- Fall-related motion statistics.

## Fall Detection Results

- Baseline model performance comparison.
- Training and validation performance curves.
- Confusion matrices.
- ROC curves.
- Precision-recall curves.
- Detection error analysis.

## Ablation and Reliability Analysis

- Individual CNN-GRU member performance.
- Ensemble performance comparison.
- Misclassification rate analysis.
- Log loss analysis.
- Brier score analysis.

## Generalisation and Statistical Analysis

- Participant-level performance heatmaps.
- McNemar's test results.
- Holm-adjusted statistical comparisons.
- Participant-clustered bootstrap confidence intervals.

## Computational Analysis

- Model parameter analysis.
- Estimated FP32 weight storage.
- Total inference time.
- Average inference latency.
- State-of-the-art computational comparison.

---

# Data Availability

The experiments are conducted using the publicly available KFall dataset.

The dataset can be obtained from:

[KFall Dataset](https://www.kaggle.com/datasets/usmanabbasi2002/kfall-dataset/data)

The dataset is not redistributed through this repository. Users should obtain it directly from its authorised source and comply with the applicable access, citation, and redistribution conditions.

---

# Research Scope and Limitations

The proposed E-CNN-GRU framework is developed for research into wearable sensor-based fall detection.

The reported findings are based on the KFall dataset and participant-independent experimental evaluation.

Further research is required to investigate:

- Real-world fall events involving elderly people and individuals with disabilities.
- Generalisation across different wearable sensing devices.
- Cross-dataset validation.
- Embedded hardware implementation.
- On-device inference latency and energy consumption.
- Continuous real-world fall monitoring.

The framework has not been clinically validated and is not intended to replace certified medical or emergency monitoring systems.

---

# Citation

If you use this work, please cite the associated research manuscript:

**"An Ensemble CNN-GRU Deep Learning Framework for Fall Detection in People with Disabilities."**

**Authors:**

- Abdulrahman A. Alzahrani
- Shahid Hussain
- Sahbi Boubaker

The complete bibliographic citation, publication details, and DOI will be provided when available.

---

# Authors

**Abdulrahman A. Alzahrani**  
Department of Information System and Technology  
College of Computer Science and Engineering  
University of Jeddah, Jeddah, Saudi Arabia  

King Salman Center for Disability Research  
Riyadh, Saudi Arabia  

Email: aasalzahrani1@uj.edu.sa

**Shahid Hussain**  
Assistant Professor in Data Analytics  
Department of Business and Accounting  
Atlantic Technological University (ATU)  
Galway, Ireland  

Email: shahid.hussain@atu.ie

**Sahbi Boubaker**  
Department of Computer and Network Engineering  
College of Computer Science and Engineering  
University of Jeddah, Jeddah, Saudi Arabia  

Email: sboubaker@uj.edu.sa

For questions, feedback, or research collaboration, please contact the authors.

---

# License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

The KFall dataset remains subject to its original licensing and usage conditions.
