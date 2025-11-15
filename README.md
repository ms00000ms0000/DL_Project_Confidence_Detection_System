 # 🎯 Confidence Detection System — Deep Learning Model

## 📘 Project Description

The **Confidence Detection System** is a Deep Learning-based multi-class classification model that predicts a person’s **confidence state** (e.g., *Confident*, *Neutral*, *Low Confidence*) using pose-based features extracted from human body coordinates.
Built using a **Sequential Artificial Neural Network (ANN)**, the model achieves an accuracy of approximately **79%**, making it a strong baseline for behavioral and psychological posture analysis.

---

## 🔍 About the Project

This project applies deep learning to pose-estimation data to understand how body metrics relate to confidence levels.
The dataset includes **5949 samples** with **18 pose-related features**, from eye–shoulder alignment to wrist and hip ratios.
All categorical attributes were label-encoded, and numerical features were standardized before model training.

The model classifies each sample into one of **3 confidence levels**, using softmax multi-class output probabilities.

---

## 🧠 Model Architecture

The model is a **Sequential ANN** built using **TensorFlow/Keras**, consisting of:

* **Input Layer:** 18 numerical pose-based features
* **Hidden Layers:**

  * Dense(10) + LeakyReLU
  * Dense(20) + LeakyReLU
  * Dense(20) + LeakyReLU
  * Dense(20) + LeakyReLU
  * Dense(20) + LeakyReLU
* **Output Layer:** Dense(3) with **Softmax** activation (multi-class)
* **Optimizer:** **Adam**
* **Loss Function:** **Categorical Cross-Entropy**
* **Metric:** Accuracy

The model outputs three probability scores and selects the class with the highest value using **argmax**.

---

## 🧾 Dataset Description

The dataset contains **5949 samples** with **19 columns**, consisting of body posture features and a confidence label.

| Column                     | Description                                  |
| :------------------------- | :------------------------------------------- |
| `eye_shoulder_y_ratio`     | Vertical ratio between eye and shoulder      |
| `shoulder_y_diff`          | Shoulder vertical difference                 |
| `wrist_distance_x`         | Horizontal wrist distance                    |
| `wrist_shoulder_ratio`     | Wrist–shoulder ratio                         |
| `nose_eye_center_offset_x` | Horizontal offset of nose from eye-center    |
| `shoulder_span`            | Shoulder width                               |
| `hip_shoulder_y_diff`      | Hip–shoulder vertical difference             |
| `body_lean_x`              | Body lean intensity                          |
| `shoulder_center_x`        | X-coordinate of shoulder center              |
| `hip_center_x`             | X-coordinate of hip center                   |
| `spine_angle`              | Spine tilt angle                             |
| `eye_distance`             | Eye distance                                 |
| `head_tilt_angle`          | Head tilt                                    |
| `eye_distance_ratio`       | Eye distance ratio                           |
| `shoulder_slope`           | Slope of shoulders                           |
| `head_direction`           | Encoded head direction                       |
| `arm_position`             | Encoded arm position                         |
| `posture`                  | Overall posture category                     |
| `confidence_label`         | Target label (0, 1, 2 for confidence levels) |

All categorical columns were label-encoded using **LabelEncoder**.

---

## ⚙️ Tech Stack & Libraries

**Languages:**

* Python 🐍

**Libraries & Frameworks:**

* **TensorFlow / Keras** – Deep Learning Model
* **NumPy** – Numerical Computations
* **Pandas** – Data Processing
* **Matplotlib** – Visualization
* **Scikit-learn** – Label Encoding, Standard Scaling, Train-Test Split

---

## 🚀 Features

* Predicts human confidence level from pose-based features
* Fully preprocessed: encoding + scaling
* Multi-class classification using softmax
* Trained for **50 epochs**
* Achieved **~79% accuracy**
* Includes sample prediction module

---

## 📊 Results

The final trained ANN model achieved a classification accuracy of:

### 🎯 **~79% Accuracy**

The model shows stable convergence with decreasing loss over epochs.
Predictions on sample inputs show correct multi-class classification behavior.

---

## 📁 Repository Structure

```
📦 DL_Project_Confidence_Detection
│
├── DL_model_confidence.ipynb                                           # Jupyter Notebook with full project code
├── confidence_features.csv                                             # Dataset used for training
└── README.md                                                           # Project documentation (this file)
```

---

## 🧪 How to Run

## 1. Clone the repository:

```bash
git clone https://github.com/ms00000ms0000/DL_Project_Confidence_Detection.git
cd DL_Project_Confidence_Detection
```

## 2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## 3. Run the notebook:

```bash
jupyter notebook DL_model_confidence.ipynb
```

## 4. Train the model — predictions and accuracy will appear at the end.

---

## 📈 Future Improvements

* Upgrade ANN to CNN/LSTM for sequence-based pose analysis
* Integrate model with **MediaPipe + OpenCV** for real-time confidence detection
* Deploy model with **Flask**, **Streamlit**, or a mobile app
* Add explainability using **LIME/SHAP** for psychological interpretation
* Improve dataset balance and feature richness for higher accuracy

---

 
