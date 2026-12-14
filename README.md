# 🧠 ML Laboratory: Which Algorithm Thinks Like What?

An interactive machine learning laboratory built using Python
and Streamlit that enables users to explore, compare, visualize,
and understand the behavior of different machine learning
classification algorithms on real-world datasets.

## 🚀 Live Demo

**Explore the application:**

https://ml-laboratory.streamlit.app/

No installation is required to access the live application.

## 📖 Overview

Choosing the right machine learning algorithm can be challenging,
especially when different algorithms perform differently on
the same dataset.

ML Laboratory provides an interactive platform to experiment
with multiple classification algorithms, automate data
preprocessing, optimize hyperparameters, compare performance,
and visualize decision boundaries.

The application helps students, developers, and machine learning
enthusiasts understand not only which algorithm performs better,
but also why it performs better.

## ✨ Key Features

- Custom CSV dataset upload
- Built-in sample dataset selection
- Automatic missing value detection and handling
- Data imputation, categorical encoding, and feature scaling
- Interactive target column selection
- Training of four machine learning classification algorithms
- Hyperparameter optimization using GridSearchCV
- Cross-validation-based performance analysis
- Comparative model evaluation
- PCA-based decision boundary visualization
- Algorithm-specific performance explanations
- Interactive Streamlit dashboard

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Scikit-learn | Machine learning and preprocessing |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data and decision boundary visualization |
| GitHub | Version control and source code management |
| Streamlit Community Cloud | Application deployment |

## 🏗️ Project Architecture

The application follows a machine learning workflow that
transforms raw datasets into interactive model comparisons
and visual explanations.

```mermaid
flowchart TD
    A[User] --> B[Streamlit User Interface]
    B --> C{Dataset Selection}
    C --> D[Upload CSV Dataset]
    C --> E[Select Sample Dataset]
    D --> F[Target Column Selection]
    E --> F
    F --> G[Data Analysis]
    G --> H[Data Preprocessing]
    H --> I[Missing Value Imputation]
    H --> J[Categorical Encoding]
    H --> K[Feature Scaling]
    I --> L[Model Training and Optimization]
    J --> L
    K --> L
    L --> M[KNN]
    L --> N[Decision Tree]
    L --> O[SVM]
    L --> P[Logistic Regression]
    M --> Q[GridSearchCV and Cross Validation]
    N --> Q
    O --> Q
    P --> Q
    Q --> R[Model Performance Evaluation]
    R --> S[Performance Metrics]
    R --> T[PCA Decision Boundaries]
    R --> U[Algorithm Explanations]
    S --> V[Interactive Results Dashboard]
    T --> V
    U --> V
```

## 📂 Project Structure

```text
ML-Laboratory/
│
├── appp.py
├── config_data.py
├── train_model.py
├── requirements.txt
└── README.md
```

## 🤖 Machine Learning Algorithms

| Algorithm | Working Principle |
|---|---|
| K-Nearest Neighbors (KNN) | Classifies samples based on the majority class among neighboring data points. |
| Decision Tree | Makes predictions using hierarchical feature-based decision rules. |
| Support Vector Machine (SVM) | Identifies a maximum-margin decision boundary between classes. |
| Logistic Regression | Estimates class probabilities using a logistic function. |

## ⚙️ Application Workflow

### 1. Dataset Selection

Users can upload their own CSV dataset or select an available
sample dataset.

### 2. Data Analysis

The application examines the dataset and identifies missing
values and preprocessing requirements.

### 3. Data Preprocessing

The dataset is prepared for machine learning using:

- Missing value imputation
- Categorical feature encoding
- Numerical feature scaling

### 4. Model Training

Four classification algorithms are trained and compared:

- K-Nearest Neighbors
- Decision Tree
- Support Vector Machine
- Logistic Regression

### 5. Hyperparameter Optimization

GridSearchCV evaluates different hyperparameter combinations
using cross-validation to identify suitable model configurations.

### 6. Model Evaluation

The trained models are evaluated using multiple classification
performance metrics.

### 7. Visualization and Interpretation

Principal Component Analysis (PCA) enables two-dimensional
visualization of decision boundaries.

The application also provides explanations to help users
understand the strengths and limitations of each algorithm.

## 📊 Performance Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified samples. |
| Precision | Proportion of positive predictions that are correct. |
| Recall | Proportion of actual positive samples correctly identified. |
| F1-Score | Harmonic mean of precision and recall. |
| Cross-Validation Score | Estimates model performance across different data folds. |

## 💻 Installation and Local Setup

### Prerequisites

- Python
- pip
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/himasripulapa/ML-Laboratory.git
```

### Step 2: Navigate to the Project Directory

```bash
cd ML-Laboratory
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run appp.py
```

### Step 5: Open in Browser

Visit:

http://localhost:8501

## 📋 How to Use

1. Open the live application or run it locally.
2. Upload a CSV dataset or select a sample dataset.
3. Select the target column.
4. Click **Run Experiment**.
5. Explore the data and missing values.
6. Examine the preprocessing results.
7. Compare model performance metrics.
8. Visualize decision boundaries.
9. Understand the behavior of different algorithms.

## 🎯 Project Objectives

- Simplify machine learning concepts through experimentation.
- Understand how different classification algorithms behave.
- Automate common data preprocessing operations.
- Demonstrate the importance of hyperparameter tuning.
- Compare algorithms using multiple evaluation metrics.
- Improve understanding of decision boundaries.
- Support data-driven model selection.

## 🌍 Use Cases

- Machine learning education
- Academic laboratory experiments
- Classification model benchmarking
- Exploratory machine learning analysis
- Algorithm performance comparison
- Understanding model decision boundaries
- Student research and experimentation

## 🔮 Future Enhancements

- Integration of Random Forest and XGBoost
- Support for regression algorithms
- Interactive hyperparameter configuration
- Feature importance visualization
- Confusion matrix and ROC curve visualization
- Automated model recommendations
- Downloadable experiment reports
- Trained model export functionality
- Explainable AI using SHAP and LIME

## ☁️ Deployment

The application is deployed using Streamlit Community Cloud,
making it accessible through a web browser without requiring
local installation.

**Live Application:**

https://ml-laboratory.streamlit.app/

**Source Code:**

https://github.com/himasripulapa/ML-Laboratory

## 👩‍💻 Author

**Pulapa Hima Sri**

B.Tech - Computer Science and Engineering

- GitHub: https://github.com/himasripulapa
- LinkedIn: https://www.linkedin.com/in/hima-sri-pulapa-5a5244330/

## 🤝 Contributions

Contributions, suggestions, and improvements are welcome.

Feel free to fork the repository, raise an issue, or submit
a pull request.

---

⭐ If you find this project useful, consider giving the
repository a star.

**Learn. Experiment. Compare. Understand Machine Learning.**
