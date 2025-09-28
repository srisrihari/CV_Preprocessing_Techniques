# Computer Vision Project: Motorbike Classification
## Comprehensive Viva Presentation Document

---

## Table of Contents
1. [Problem Statement & Case Study](#1-problem-statement--case-study)
2. [Project Overview & Methodology](#2-project-overview--methodology)
3. [Dataset Selection & Preparation](#3-dataset-selection--preparation)
4. [Technical Implementation](#4-technical-implementation)
5. [Image Processing Pipeline](#5-image-processing-pipeline)
6. [Feature Engineering & Dimensionality Reduction](#6-feature-engineering--dimensionality-reduction)
7. [Model Selection & Training](#7-model-selection--training)
8. [Evaluation Methodology](#8-evaluation-methodology)
9. [Results & Analysis](#9-results--analysis)
10. [Technical Decisions & Rationale](#10-technical-decisions--rationale)
11. [Techniques Used vs Not Used](#11-techniques-used-vs-not-used)
12. [Conclusions & Future Work](#12-conclusions--future-work)

---

## 1. Problem Statement & Case Study

### 1.1 Problem Definition
I chose to develop an **automated motorbike detection system** for traffic monitoring applications. The core challenge was to create a robust computer vision system that can accurately distinguish between motorbikes and other objects in real-world scenarios.

### 1.2 Why This Problem?
I selected this problem because:
- **Real-world Application**: Traffic monitoring systems are widely deployed in smart cities
- **Binary Classification Simplicity**: Allows focus on image processing techniques rather than complex multi-class scenarios
- **Clear Visual Distinctions**: Motorbikes have distinctive shapes, making it ideal for demonstrating various computer vision techniques
- **Practical Impact**: Can be integrated into traffic management, parking systems, and security applications

### 1.3 Dataset Selection Rationale
I chose the **Caltech-101 dataset** specifically because:
- **Quality Images**: High-resolution, well-curated images with clear object visibility
- **Balanced Representation**: Sufficient motorbike samples (798 images) for robust training
- **Diverse Non-motorbike Classes**: 100+ other categories provide excellent negative samples
- **Academic Standard**: Widely used benchmark dataset ensuring reproducible results

### 1.4 Why Only Motorbikes?
I focused exclusively on motorbikes rather than all vehicles because:
- **Focused Learning**: Allows deep analysis of specific object characteristics
- **Processing Technique Demonstration**: Better showcases the impact of image processing on a specific object type
- **Computational Efficiency**: Enables thorough experimentation within resource constraints
- **Clear Success Metrics**: Binary classification provides unambiguous performance evaluation

---

## 2. Project Overview & Methodology

### 2.1 Two-Notebook Approach
I implemented a **structured comparative methodology** using two separate notebooks:

#### Notebook 1: Raw Data Baseline (`1_raw_data_training.ipynb`)
- **Purpose**: Establish baseline performance using minimal preprocessing
- **Data**: Raw pixel values directly fed to models
- **Traditional ML**: Flattened 150,528 pixel features (224×224×3)
- **CNNs**: Normalized raw images [0,1]

#### Notebook 2: Processed Data Analysis (`2_processed_data_training.ipynb`)
- **Purpose**: Demonstrate impact of comprehensive image processing
- **Data**: Enhanced images with sophisticated preprocessing pipeline
- **Traditional ML**: Engineered features (HOG, LBP, color histograms) + PCA
- **CNNs**: Processed images with improved contrast and noise reduction

### 2.2 Experimental Design Philosophy
I designed this approach to:
- **Isolate Variables**: Only image processing changes between experiments
- **Fair Comparison**: Identical model architectures and hyperparameters
- **Quantify Impact**: Measure exact performance improvements from processing
- **Educational Value**: Clearly demonstrate the importance of preprocessing

---

## 3. Dataset Selection & Preparation

### 3.1 Data Collection Strategy
From the Caltech-101 dataset, I extracted:
- **Motorbikes**: 798 images from the "Motorbikes" category
- **Non-motorbikes**: 4,522 images from 100+ other categories (randomly sampled)

### 3.2 Balanced Dataset Creation
I implemented careful balancing to ensure fair evaluation:
```
Original Distribution:
- Motorbikes: 798 images
- Non-motorbikes: 4,522 images (5.7:1 ratio)

Balanced Distribution:
- Motorbikes: 798 images
- Non-motorbikes: 798 images (1:1 ratio)
```

### 3.3 Train-Test Split Strategy
I used an 80-20 split with stratification:
- **Training Set**: 1,276 images (638 motorbikes + 638 non-motorbikes)
- **Test Set**: 320 images (160 motorbikes + 160 non-motorbikes)
- **Random Seed**: 42 (for reproducibility across both notebooks)

### 3.4 Why This Split?
- **Sufficient Training Data**: 80% provides adequate samples for deep learning
- **Reliable Testing**: 20% gives statistically significant evaluation
- **Balanced Classes**: Prevents bias toward majority class
- **Consistent Evaluation**: Same split used in both notebooks for fair comparison

---

## 4. Technical Implementation

### 4.1 Development Environment
- **Language**: Python 3.11
- **Key Libraries**: TensorFlow/Keras, OpenCV, scikit-learn, scikit-image
- **Hardware**: CPU-based training (accessible to all students)
- **Reproducibility**: Fixed random seeds (42) across all experiments

### 4.2 Code Organization
I structured the project with clear separation of concerns:
- **Data Loading**: Consistent image loading and preprocessing functions
- **Model Creation**: Standardized model architectures
- **Training Pipeline**: Identical training procedures for fair comparison
- **Evaluation**: Comprehensive metrics calculation and visualization

---

## 5. Image Processing Pipeline

### 5.1 Comprehensive Processing Strategy
I implemented a **multi-stage enhancement pipeline** based on computer vision fundamentals:

#### Stage 1: Noise Reduction
- **Bilateral Filtering**: Edge-preserving smoothing
- **Parameters**: d=9, σ_color=75, σ_space=75
- **Rationale**: Reduces sensor noise while maintaining object boundaries

#### Stage 2: Contrast Enhancement
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization)
- **Parameters**: clipLimit=2.0, tileGridSize=(8,8)
- **Rationale**: Improves local contrast without over-amplifying noise

#### Stage 3: Color Enhancement
- **HSV Saturation Boost**: 30% increase in saturation channel
- **Rationale**: Makes color features more distinctive for classification

#### Stage 4: Linear Adjustments
- **Brightness/Contrast**: α=1.1, β=10
- **Formula**: new_pixel = α × old_pixel + β
- **Rationale**: Fine-tune overall image appearance

#### Stage 5: Edge Enhancement
- **Unsharp Masking**: strength=0.8, σ=1.0
- **Rationale**: Sharpens object boundaries for better feature detection

### 5.2 Processing Impact Analysis
My analysis showed measurable improvements in pixel statistics:
```
Statistical Changes (Mean ± Std):
- Red Channel: 209.5±78.8 → 216.5±74.6 (+7.0, -4.1)
- Green Channel: 208.8±79.5 → 215.5±75.6 (+6.6, -3.9)  
- Blue Channel: 212.1±74.7 → 220.1±68.8 (+8.1, -5.9)
```

**[VISUAL PLACEHOLDER: Image Processing Technique Demonstrations]**
*Insert side-by-side comparisons showing original vs processed images for each technique*

---

## 6. Feature Engineering & Dimensionality Reduction

### 6.1 Feature Extraction Strategy
For traditional ML models, I implemented comprehensive feature engineering:

#### 6.1.1 HOG (Histogram of Oriented Gradients)
- **Dimensions**: 26,244 features
- **Parameters**: orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2)
- **Purpose**: Captures shape and edge information

#### 6.1.2 LBP (Local Binary Patterns)
- **Dimensions**: 26 features  
- **Parameters**: radius=3, n_points=24, method='uniform'
- **Purpose**: Texture analysis and local pattern recognition

#### 6.1.3 Color Histograms
- **Dimensions**: 96 features (32 bins × 3 channels)
- **Purpose**: Color distribution characteristics

#### 6.1.4 Statistical Features
- **Dimensions**: 18 features
- **Content**: Mean, std, min, max, percentiles for each RGB channel
- **Purpose**: Global intensity characteristics

### 6.2 PCA Implementation & Analysis
I applied PCA for dimensionality reduction with multiple variance retention levels:

```
PCA Analysis Results:
- 95% Variance: 4 components (selected for final models)
- 99% Variance: 14 components  
- 99.9% Variance: 792 components

Dimensionality Reduction:
Raw Pixels: 150,528 → Extracted Features: 26,384 → PCA: 4
Total Reduction: 150,528 → 4 (99.997% reduction)
```
![alt text](605cfe67-a80f-4cf3-9b6e-cdba26b33629.png)
### 6.3 Why 95% Variance Retention?
I chose 95% variance retention because:
- **Noise Reduction**: Eliminates less important variance (often noise)
- **Overfitting Prevention**: Fewer features reduce overfitting risk
- **Computational Efficiency**: Dramatically faster training and prediction
- **Information Preservation**: Retains most important patterns
- **Practical Balance**: Good trade-off between compression and information retention


### 6.4 SVD Compression Analysis
I included SVD analysis to understand how processing affects image compression:

```
SVD Compression Results (50 components):
- Original Image PSNR: 40.22 dB
- Processed Image PSNR: 34.79 dB
- Quality Difference: -5.43 dB

Interpretation: Original images compress better under SVD, 
but processed images show enhanced features for classification.
```
![alt text](9c19b98c-1833-4e08-ab6b-9a8fe2ef8384.png)

---

## 7. Model Selection & Training

### 7.1 Model Architecture Choices
I selected six models representing different approaches:

#### 7.1.1 CNN Models
**Custom CNN Architecture:**
```
Total Parameters: 9,679,554
Architecture:
- Conv2D layers with increasing filters (32→64→128)
- MaxPooling for spatial reduction
- Dropout for regularization
- Dense layers for classification
```

**VGG16 Transfer Learning:**
- **Frozen Parameters**: 14,714,688
- **Trainable Parameters**: 131,842
- **Strategy**: Feature extraction with custom classifier

**ResNet50 Transfer Learning:**
- **Frozen Parameters**: 23,587,712  
- **Trainable Parameters**: 525,058
- **Strategy**: Feature extraction with custom classifier

#### 7.1.2 Traditional ML Models
- **SVM**: RBF kernel, C=1.0, gamma='scale'
- **Random Forest**: 100 estimators, unlimited depth
- **Logistic Regression**: C=1.0, LBFGS solver

### 7.2 Training Configuration
I used identical training parameters for fair comparison:
```
CNN Training:
- Epochs: 15
- Batch Size: 32
- Validation Split: 0.2
- Early Stopping: patience=5
- Learning Rate Reduction: ReduceLROnPlateau
- Optimizer: Adam (lr=0.001)
```



---

## 8. Evaluation Methodology

### 8.1 Metrics Selection
I chose **Accuracy** and **F1-Score** as primary evaluation metrics.

#### 8.1.1 Why Accuracy?
- **Balanced Dataset**: With 50-50 class distribution, accuracy is meaningful
- **Interpretability**: Easy to understand and communicate
- **Standard Metric**: Widely used in classification tasks
- **Fair Comparison**: Consistent across all models

#### 8.1.2 Why F1-Score?
- **Balanced Measure**: Harmonic mean of precision and recall
- **Robust to Class Imbalance**: Even with balanced data, provides additional insight
- **Single Metric**: Combines both false positives and false negatives
- **Industry Standard**: Commonly used in binary classification

#### 8.1.3 Why Not Other Metrics?
**Precision/Recall Separately**: F1-score already combines these optimally
**AUC-ROC**: Less interpretable for stakeholders, F1 provides clearer insight
**Confusion Matrix**: Used for analysis but not primary metric
**Top-k Accuracy**: Not applicable to binary classification

### 8.2 Statistical Analysis Approach
I implemented comprehensive statistical analysis:
- **Performance Comparison**: Raw vs Processed data results
- **Model Type Analysis**: CNN vs Traditional ML performance
- **Improvement Quantification**: Absolute and percentage changes
- **Significance Assessment**: Standard deviation and range analysis

---

## 9. Results & Analysis

### 9.1 Raw Data Baseline Results (Notebook 1)
```
Model Performance on Raw Data:
                           Model    Accuracy    F1-Score    Training Time
                      Custom CNN      0.9750      0.9753        217.9s
                  VGG16 Transfer      0.9563      0.9560       1041.1s
               ResNet50 Transfer      0.8406      0.8579        276.9s
                SVM (Raw Pixels)      0.9469      0.9457         48.9s
      Random Forest (Raw Pixels)      0.9344      0.9338          3.5s
Logistic Regression (Raw Pixels)      0.9312      0.9321          5.4s

Key Insights:
- Best Performance: Custom CNN (97.50% accuracy)
- CNN Average: 92.40% accuracy
- Traditional ML Average: 93.75% accuracy
- Performance Gap: -1.35% (Traditional ML slightly better)
```

### 9.2 Processed Data Results (Notebook 2)
```
Model Performance on Processed Data:
                                   Model    Accuracy    F1-Score    Training Time
                              Custom CNN      0.9906      0.9907        365.2s
                          VGG16 Transfer      0.9594      0.9602        975.7s
                       ResNet50 Transfer      0.8719      0.8832        339.6s
                SVM (Processed Features)      0.7188      0.7514          0.0s
      Random Forest (Processed Features)      0.7344      0.7478          0.4s
Logistic Regression (Processed Features)      0.7219      0.7562          0.0s

Key Insights:
- Best Performance: Custom CNN (99.06% accuracy)
- CNN Average: 94.06% accuracy  
- Traditional ML Average: 72.50% accuracy
- Performance Gap: +21.56% (CNNs significantly better)
```

### 9.3 Comparative Analysis
```
Performance Improvements (Processed vs Raw):
                           Model    Accuracy Δ    F1-Score Δ
                      Custom CNN        +1.56%        +1.54%
                  VGG16 Transfer        +0.31%        +0.42%
               ResNet50 Transfer        +3.13%        +2.53%
                             SVM       -22.81%       -19.43%
                   Random Forest       -20.00%       -18.60%
              Logistic Regression       -20.93%       -17.59%

Statistical Summary:
- CNN Models: +1.67% average improvement
- Traditional ML: -21.25% average decline
- Best Individual Improvement: ResNet50 (+3.13%)
- Worst Performance Drop: SVM (-22.81%)
```
![alt text](2e0472a4-63f3-45fd-8301-fe98833af1a4.png)


### 9.4 Key Findings & Interpretations

#### 9.4.1 CNN Models Benefited from Processing
- **Custom CNN**: Achieved highest accuracy (99.06%) with processing
- **Consistent Improvement**: All CNN models showed positive gains
- **Reason**: Enhanced image quality improves learned feature representations

#### 9.4.2 Traditional ML Models Declined with Processing
- **Dramatic Performance Drop**: 20-23% accuracy decrease
- **Root Cause**: PCA dimensionality reduction (26,384 → 4 features)
- **Trade-off**: Computational efficiency vs information retention

#### 9.4.3 Processing Pipeline Effectiveness
- **Image Enhancement**: Successfully improved visual quality
- **Feature Quality**: Better for CNN feature learning
- **Compression Impact**: Some information loss during aggressive dimensionality reduction


---

## 10. Technical Decisions & Rationale

### 10.1 Image Processing Technique Selection

#### 10.1.1 Linear Transformations
**Choice**: Brightness/contrast adjustment (α=1.1, β=10)
**Rationale**: 
- Simple mathematical operation preserves pixel relationships
- Computationally efficient for real-time applications
- Addresses common lighting variations in traffic scenarios

#### 10.1.2 RGB/Colorization Techniques
**Choice**: HSV saturation enhancement (+30%)
**Rationale**:
- HSV separates color from intensity, robust to lighting changes
- Saturation boost makes color features more distinctive
- Particularly effective for motorbike color identification

#### 10.1.3 Noise Reduction
**Choice**: Bilateral filtering over Gaussian
**Rationale**:
- Preserves edges while reducing noise
- Critical for maintaining object boundary information
- Better preparation for feature extraction algorithms

#### 10.1.4 Contrast Enhancement  
**Choice**: CLAHE over global histogram equalization
**Rationale**:
- Adaptive to local image characteristics
- Prevents over-amplification of noise
- Addresses varying lighting conditions in traffic images

### 10.2 Feature Engineering Decisions

#### 10.2.1 HOG Features
**Rationale**: Captures shape and edge information crucial for object recognition
**Parameters**: Optimized for motorbike-sized objects in 224×224 images

#### 10.2.2 LBP Features
**Rationale**: Texture analysis complements shape information from HOG
**Advantage**: Robust to illumination changes

#### 10.2.3 Color Histograms
**Rationale**: Motorbikes often have distinctive color patterns
**Implementation**: RGB channel histograms capture color distribution

### 10.3 PCA Implementation Decision
**Choice**: 95% variance retention
**Rationale**:
- Balances information preservation with computational efficiency
- Removes noise components while retaining signal
- Prevents overfitting in traditional ML models
- Enables fast training and prediction

---

## 11. Techniques Used vs Not Used

### 11.1 Techniques I Implemented

#### 11.1.1 Image Processing
✅ **Linear Transformations**: Brightness/contrast adjustment
✅ **Color Space Conversions**: RGB→HSV→RGB pipeline  
✅ **Noise Reduction**: Bilateral filtering
✅ **Contrast Enhancement**: CLAHE
✅ **Edge Enhancement**: Unsharp masking
✅ **Statistical Analysis**: Comprehensive pixel distribution analysis

#### 11.1.2 Feature Engineering
✅ **HOG**: Shape and edge detection
✅ **LBP**: Texture analysis
✅ **Color Histograms**: Color distribution features
✅ **Statistical Features**: Global image characteristics
✅ **PCA**: Dimensionality reduction and noise removal

#### 11.1.3 Model Architectures
✅ **Custom CNN**: Tailored architecture for binary classification
✅ **Transfer Learning**: VGG16 and ResNet50 feature extraction
✅ **Traditional ML**: SVM, Random Forest, Logistic Regression

### 11.2 Techniques I Deliberately Did NOT Use

#### 11.2.1 Advanced CNN Architectures
❌ **EfficientNet, Vision Transformers, DenseNet**
**Reasoning**:
- Focus on fundamental comparison rather than state-of-the-art performance
- Educational value: Understanding basic principles more important
- Computational constraints: Simpler models train faster for demonstration
- Fair comparison: Consistent complexity across experiments

#### 11.2.2 Complex Feature Engineering
❌ **SIFT, SURF, ORB keypoint detectors**
**Reasoning**:
- HOG and LBP provide sufficient feature diversity for demonstration
- Computational efficiency: Faster extraction for large datasets
- Interpretability: Simpler features easier to understand and debug
- Scope management: Focus on processing impact rather than feature complexity

#### 11.2.3 Advanced Preprocessing
❌ **Morphological operations, Gabor filters, Wavelet transforms**
**Reasoning**:
- Selected techniques already demonstrate key processing concepts
- Diminishing returns: Additional techniques might not show clear benefits
- Complexity management: Keep pipeline understandable and reproducible
- Time constraints: Comprehensive analysis of chosen techniques more valuable

#### 11.2.4 Extensive Hyperparameter Tuning
❌ **Grid search, Bayesian optimization, AutoML**
**Reasoning**:
- Focus on processing impact rather than optimization
- Fair comparison: Same hyperparameters ensure processing is only variable
- Educational clarity: Isolate the effect of image processing
- Resource efficiency: Comprehensive tuning requires extensive computation

### 11.3 Alternative Approaches Considered

#### 11.3.1 Data Augmentation
**Considered**: Rotation, scaling, flipping
**Decision**: Not implemented to maintain controlled comparison
**Rationale**: Would confound processing effects with augmentation benefits

#### 11.3.2 Ensemble Methods
**Considered**: Model averaging, voting classifiers
**Decision**: Individual model analysis more informative
**Rationale**: Better understanding of each approach's strengths/weaknesses

---

## 12. Conclusions & Future Work

### 12.1 Key Achievements
1. **Successful Demonstration**: Proved image processing impact on CNN performance
2. **Comprehensive Analysis**: Thorough comparison across multiple model types
3. **Educational Value**: Clear methodology for understanding preprocessing importance
4. **Practical Insights**: Identified optimal approaches for motorbike classification

### 12.2 Main Findings
1. **CNN Benefit**: Image processing consistently improves CNN performance (1.67% average)
2. **Traditional ML Challenge**: Aggressive dimensionality reduction hurts traditional ML
3. **Processing Effectiveness**: Multi-stage pipeline successfully enhances image quality
4. **Model Selection**: Custom CNN achieved best performance (99.06% accuracy)

### 12.3 Limitations & Future Improvements
1. **PCA Aggressiveness**: Consider higher variance retention for traditional ML
2. **Dataset Size**: Larger dataset could improve generalization
3. **Real-world Testing**: Evaluate on actual traffic camera footage
4. **Processing Optimization**: Fine-tune parameters for specific deployment scenarios

### 12.4 Practical Applications
This work provides a foundation for:
- **Traffic Monitoring Systems**: Automated vehicle counting and classification
- **Smart Parking**: Motorbike detection in parking facilities  
- **Security Systems**: Perimeter monitoring and access control
- **Urban Planning**: Traffic pattern analysis and infrastructure planning

---

---

## Appendix A: Detailed Technical Specifications

### A.1 Hardware & Software Environment
```
Development Environment:
- OS: Ubuntu 20.04 LTS
- Python: 3.11
- RAM: 16GB (recommended for dataset processing)
- Storage: 3.1GB total project size
- GPU: CPU-only training (accessible to all students)

Key Dependencies:
- TensorFlow: 2.15.0
- OpenCV: 4.8.1
- scikit-learn: 1.3.0
- scikit-image: 0.21.0
- NumPy: 1.24.3
- Matplotlib: 3.7.2
```

### A.2 Dataset Statistics
```
Final Balanced Dataset:
- Total Images: 1,596
- Training: 1,276 (80%)
  - Motorbikes: 638
  - Non-motorbikes: 638
- Testing: 320 (20%)
  - Motorbikes: 160
  - Non-motorbikes: 160
- Image Resolution: 224×224×3 (RGB)
- File Format: JPEG
- Total Size: 158MB
```

### A.3 Processing Pipeline Parameters
```
Bilateral Filter:
- d: 9 (neighborhood diameter)
- sigmaColor: 75 (color space filtering)
- sigmaSpace: 75 (coordinate space filtering)

CLAHE:
- clipLimit: 2.0 (contrast limiting threshold)
- tileGridSize: (8,8) (grid size for histogram equalization)

HSV Enhancement:
- Saturation multiplier: 1.3 (30% increase)
- Hue: unchanged
- Value: unchanged

Linear Transform:
- Alpha (contrast): 1.1 (10% increase)
- Beta (brightness): 10 (slight brightness boost)

Unsharp Masking:
- Sigma: 1.0 (Gaussian blur standard deviation)
- Strength: 0.8 (enhancement strength)
```

---

## Appendix B: Detailed Results Tables

### B.1 Complete Raw Data Results
```
Raw Data Performance (Notebook 1):
Model                    | Accuracy | F1-Score | Training Time | Parameters
-------------------------|----------|----------|---------------|------------
Custom CNN              |  0.9750  |  0.9753  |    217.9s    | 9,679,554
VGG16 Transfer          |  0.9563  |  0.9560  |   1041.1s    |   131,842*
ResNet50 Transfer       |  0.8406  |  0.8579  |    276.9s    |   525,058*
SVM (Raw Pixels)        |  0.9469  |  0.9457  |     48.9s    |     N/A
Random Forest           |  0.9344  |  0.9338  |      3.5s    |     N/A
Logistic Regression     |  0.9312  |  0.9321  |      5.4s    |     N/A

*Trainable parameters only (frozen backbone excluded)
```

### B.2 Complete Processed Data Results
```
Processed Data Performance (Notebook 2):
Model                    | Accuracy | F1-Score | Training Time | Features
-------------------------|----------|----------|---------------|----------
Custom CNN              |  0.9906  |  0.9907  |    365.2s    | Image
VGG16 Transfer          |  0.9594  |  0.9602  |    975.7s    | Image
ResNet50 Transfer       |  0.8719  |  0.8832  |    339.6s    | Image
SVM (PCA Features)      |  0.7188  |  0.7514  |      0.0s    | 4 PCA
Random Forest (PCA)     |  0.7344  |  0.7478  |      0.4s    | 4 PCA
Logistic Regression     |  0.7219  |  0.7562  |      0.0s    | 4 PCA
```

### B.3 Improvement Analysis
```
Performance Changes (Processed - Raw):
Model                    | Accuracy Δ | F1-Score Δ | Interpretation
-------------------------|------------|------------|----------------
Custom CNN              |   +0.0156  |   +0.0154  | Moderate Gain
VGG16 Transfer          |   +0.0031  |   +0.0042  | Minimal Gain
ResNet50 Transfer       |   +0.0313  |   +0.0253  | Significant Gain
SVM                     |   -0.2281  |   -0.1943  | Major Decline
Random Forest           |   -0.2000  |   -0.1860  | Major Decline
Logistic Regression     |   -0.2093  |   -0.1759  | Major Decline

Summary Statistics:
- CNN Average Improvement: +1.67%
- Traditional ML Average Decline: -21.25%
- Best Individual Gain: ResNet50 (+3.13%)
- Worst Individual Loss: SVM (-22.81%)
```

---



