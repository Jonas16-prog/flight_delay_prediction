# Flight Delay Prediction using Machine Learning

## Overview

This project explores the prediction of flight delays using statistical learning and machine learning classification models. The work combines mathematical theory, manual algorithm implementation, exploratory data analysis, and empirical evaluation on real-world flight datasets.

The primary objective is to understand how different classification approaches behave theoretically and practically when predicting whether a flight will be delayed.

The project focuses on comparing:

- Linear Regression
- Logistic Regression
- Gaussian Naive Bayes
- Perceptron (single-layer neural classifier)

A strong emphasis is placed on:

- manual implementation of algorithms,
- probabilistic interpretation,
- optimization techniques,
- and the theoretical relationship between generative and discriminative models.

---

# Project Objectives

The main goals of this project are:

- Perform exploratory statistical analysis of flight delay data
- Study the mathematical foundations of supervised classification models
- Implement machine learning algorithms manually from scratch
- Compare discriminative and generative approaches
- Analyze model assumptions and limitations
- Evaluate model performance using multiple classification metrics
- Explore the theoretical equivalence between Logistic Regression and Gaussian Naive Bayes

---

# Dataset

The project uses the **2015 Flight Delays and Cancellations** dataset containing U.S. domestic flight information.

The dataset includes:

- Airlines
- Airports
- Flight schedules
- Departure delays
- Arrival delays
- Flight duration
- Delay causes
- Traffic information

The original dataset was cleaned and preprocessed before training.

---

# Target Variable

The binary classification target is defined as:

```python
IS_DELAYED = 1 if ARRIVAL_DELAY > 15 else 0
```

Meaning:

- `0` → non-delayed flight
- `1` → delayed flight

---

# Exploratory Data Analysis (EDA)

Several exploratory analyses were performed before model training.

Key observations include:

- Flight delays tend to accumulate throughout the day
- High-traffic airports generally experience more delays
- Departure delay is strongly correlated with arrival delay
- Weather variables were not sufficiently informative in this context
- Delay distributions are highly asymmetric with significant outliers

The exploratory phase also motivated:

- feature selection,
- removal of weak variables,
- and simplification of the prediction task.

---

# Data Preprocessing

The preprocessing pipeline includes:

- Missing value handling
- Feature selection
- One-Hot Encoding for categorical variables
- Feature normalization
- Train/Test split

Selected features include:

- Month
- Day
- Day of week
- Airline
- Origin airport
- Destination airport
- Scheduled departure
- Departure delay

---

# Machine Learning Models

## 1. Linear Regression

Linear regression was adapted for binary classification through thresholding.

Topics explored:

- Least Squares
- Gradient Descent
- Mean Squared Error (MSE)
- Geometric interpretation of projections

Although the model achieved relatively high accuracy, it struggled with the minority class.

---

## 2. Logistic Regression

The logistic regression model was manually implemented using gradient descent.

Topics explored:

- Sigmoid function
- Log-loss optimization
- Maximum Likelihood Estimation (MLE)
- Gradient computation
- Probabilistic interpretation
- Decision boundaries

This model achieved the best overall balance between:

- accuracy,
- interpretability,
- and robustness.

---

## 3. Gaussian Naive Bayes

A Gaussian Naive Bayes classifier was implemented analytically.

Topics explored:

- Bayes theorem
- Conditional independence
- Gaussian likelihood estimation
- Posterior probabilities
- Log-ratio formulation

The project also studies the structural relationship between:

- Naive Bayes log-ratio,
- and Logistic Regression linear score.

---

## 4. Perceptron

A binary perceptron classifier was implemented manually.

Topics explored:

- Weight updates
- Learning rate
- Linear separability
- Classification errors
- Iterative optimization

The perceptron demonstrated fast convergence and strong baseline performance.

---

# Theoretical Contributions

One of the main theoretical contributions of this project is the study of the mathematical relationship between:

- Logistic Regression
- Gaussian Naive Bayes

The project demonstrates that under Gaussian assumptions and conditional independence:

```math
\log \frac{P(y=1|x)}{P(y=0|x)}
```

can be expressed as a linear function of the input features, leading to a structure similar to Logistic Regression.

This highlights the connection between:

- generative models,
- and discriminative models.

---

# Results


| Model                | Accuracy | Main Observation                      |
| ---------------------- | ---------- | --------------------------------------- |
| Logistic Regression  | 91%      | Best overall trade-off                |
| Perceptron           | 87%      | Fast and stable                       |
| Linear Regression    | 88%      | Weak recall on delayed flights        |
| Gaussian Naive Bayes | 25%      | Poor fit for encoded categorical data |

---

# ROC Curves

## Logistic Regression

![ROC Logistic](result/R_Logistic_ROC.png)

The Logistic Regression model achieved:

- AUC ≈ 0.93

---

## Perceptron

![ROC MLP](result/MLP_ROC.png)

The Perceptron model achieved:

- AUC ≈ 0.92

---

# Training Curves

## Logistic Regression Log-Loss Evolution

![Log Loss](result/Log_loss_evolution.png)

The log-loss decreases progressively during training, confirming stable gradient descent convergence.

---

## Perceptron Learning Curve

![Perceptron](result/Perceptron_learning_graph.png)

The number of classification errors decreases rapidly during iterations, showing effective learning.

---

# Naive Bayes vs Logistic Regression

The following graph compares:

- Naive Bayes log-ratio
- Logistic Regression linear score

![Naive Bayes vs Logistic](result/log_rati_bayes_&_Logistique_regre.png)

This experiment empirically illustrates the theoretical relationship between the two models.

---

# Project Structure

```bash
flight-delay-prediction/
│
├── data/
│   ├── airlines.csv
│   ├──airports.csv
│   └──few_flights.csv
│
├── notebooks/
│   ├── manual_implementations.ipynb
│   └── predictions_and_evaluation.ipynb
│
├── preprocessing_notebook/
│   └──Data_preprocessing.ipynb
│
├── result/
│   ├── Log_loss_evolution.png
│   ├── MLP_ROC.png
│   ├── Perceptron_learning_graph.png
│   ├── R_Logistic_ROC.png
│   └── log_rati_bayes_&_Logistique_regre.png
│
├── report/
│   └── Rapport_Projet_Komi_.pdf
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- SciPy

---

# Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/flight-delay-prediction.git
cd flight-delay-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

---

# Academic Report

The full academic report is available here:

```text
report/Rapport_Projet_Komi.pdf
```

The report includes:

- mathematical derivations,
- theoretical analysis,
- experimental evaluation,
- and manual implementations.

---

# Key Takeaways

This project demonstrates that:

- Logistic Regression offers the best compromise between performance and interpretability
- Naive Bayes performance strongly depends on distribution assumptions
- Manual implementation significantly improves understanding of ML optimization
- Theoretical links exist between seemingly different machine learning approaches
- Data preprocessing and feature engineering strongly influence model behavior

---

# Possible Future Improvements

Potential extensions include:

- Regularization (Ridge / Lasso)
- Support Vector Machines (SVM)
- Decision Trees and Random Forests
- Neural Networks
- Probability calibration
- Hyperparameter optimization
- Real-time prediction dashboard using Streamlit

---

# Author

Komi Jonas Amehunke

Departement of Mathematics, Computer Science and Numerical Science
University of Geneva

---

# License

This project is intended for academic and educational purposes.
