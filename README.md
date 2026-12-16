# Predicting Financial Stress Using Mobile Money Transaction Data

## Project Overview

Can mobile money transaction records help us identify customers who may experience financial stress before it happens?

Mobile money plays an important role in everyday financial activities. People use it to receive money, send money, make payments, deposit funds and withdraw cash.

However, changes in a customer's transaction behaviour may provide early signs of financial difficulty.

This project uses six months of mobile money transaction history to build a machine learning model that predicts whether a customer is likely to experience financial stress within the next 30 days.

The goal is to identify possible warning signs early enough to support better financial decision-making and customer support.

## Problem Statement

Financial stress can affect how customers manage their money. Changes in transaction frequency, amounts sent and received, deposits, withdrawals and account balances may provide useful information about a customer's financial condition.

The challenge is to determine whether these transaction patterns can help predict future financial stress.

This project approaches the problem as a **binary classification task**, where the model predicts whether a customer is likely to experience financial stress in the next 30 days.

## Project Objectives

The main objectives of this project are to:

- Explore mobile money transaction data and understand customer behaviour.
- Identify patterns that may be associated with financial stress.
- Examine how customer profiles, transaction activities and account balances relate to financial stress.
- Prepare the data for machine learning.
- Train and compare different classification models.
- Tune the best-performing model to improve its predictions.
- Evaluate model performance using the required evaluation metrics.
- Identify important features that may help predict financial stress.

## Dataset Description

The dataset contains mobile money transaction records covering six months of customer activity.

### Dataset Summary

| Description | Details |
|---|---|
| Number of rows | 40,000 |
| Number of columns | 184 |
| Numerical columns | 178 |
| Object columns | 6 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Target variable | `liquidity_stress_next_30d` |

### Main Features

The dataset contains different groups of features:

**1. Customer Information**

These include:
- Age
- Gender
- Region
- Smartphone ownership
- Customer segment
- Earning pattern

**2. Customer Activity**

- `x_90_d_activity_rate`: Measures how active a customer has been on the mobile money platform over the last 90 days.

**3. Transaction Information**

The dataset contains monthly records of different transaction types:

- Paybill payments
- Merchant payments
- Bank transfers
- Money sent to other people
- Money received from other people
- Deposits
- Withdrawals

For these transaction types, the dataset provides information such as transaction volume, total transaction amount, highest transaction amount and number of unique transaction partners or agents.

**4. Account Balances**

- Average daily account balances for each of the six months.

**5. Target Variable**

The target variable is `liquidity_stress_next_30d`.

It indicates whether a customer is expected to experience financial stress within the next 30 days.

- `0` = No financial stress
- `1` = Financial stress

## Evaluation Metrics

The project uses two main evaluation metrics:

| Metric | Weight | Purpose |
|---|---:|---|
| Log Loss | 60% | Measures how accurate the predicted probabilities are. |
| ROC-AUC | 40% | Measures how well the model separates customers who experience financial stress from those who do not. |

**Log Loss:** Lower values are better. It is important because the model needs to produce reliable probabilities, not just class predictions.

**ROC-AUC:** Higher values are better. It measures how well the model distinguishes between the two classes.

Since the evaluation places more weight on Log Loss, producing reliable probability predictions is especially important.

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was carried out to understand the dataset, identify patterns and examine possible relationships between customer behaviour and financial stress.

### 1. Dataset Inspection

The dataset was examined to understand its size, data types and general structure.

Findings:
- The dataset contains 40,000 rows and 184 columns.
- It contains numerical and categorical features.
- No missing values were found.
- No duplicate rows were found.

### 2. Target Variable Distribution

The target variable was examined to understand the distribution of customers across the two classes.

| Class | Meaning | Number of Customers | Percentage |
|---|---|---:|---:|
| 0 | No financial stress | 34,000 | 85% |
| 1 | Financial stress | 6,000 | 15% |

**Key Finding:** The target variable is imbalanced because customers without financial stress make up 85% of the dataset, while customers with financial stress make up 15%.

This means accuracy alone may not give a complete picture of model performance. Log Loss and ROC-AUC are therefore important evaluation metrics.

### 3. Customer Profile Analysis

The customer information was examined to understand the distribution of customers.

Some findings include:
- Female customers make up approximately 59.77% of the dataset.
- Male customers make up approximately 40.23%.
- Smartphone users account for approximately 54.89% of customers.
- Weekly earners make up the largest earning-pattern group, at approximately 60.29%.
- MVC is the largest customer segment, accounting for approximately 51.33%.

When customer profiles were compared with financial stress:
- Customer segment showed the most noticeable difference.
- HVC customers had a financial stress rate of 19.03%.
- LVC customers had a rate of 17.23%.
- MVC customers had the lowest rate at 12.56%.
- Differences across gender, region, smartphone ownership and earning pattern were relatively small.

**Key Finding:** Customer segment showed a more noticeable difference in financial stress rates than the other customer profile features.

### 4. Customer Activity Analysis

The `x_90_d_activity_rate` feature was examined to understand how frequently customers used mobile money during the last 90 days.

Findings:
- Average activity rate: approximately 50.42%.
- Median activity rate: approximately 50.85%.
- Minimum: 0.
- Maximum: 1.

The distribution showed that most customers had activity rates around the middle, while fewer customers had very low or very high activity rates.

**Key Finding:** Customers have different levels of mobile money activity, which may provide useful information about their transaction behaviour.

### 5. Transaction Behaviour Analysis

The different transaction categories were examined across all six months.

These included:
- Paybill payments
- Merchant payments
- Bank transfers
- Money sent
- Money received
- Deposits
- Withdrawals

The analysis examined transaction frequency, total amounts, highest transaction amounts and the number of unique transaction partners or agents.

Some transaction features had many zero values, showing that not every customer used every transaction type regularly.

For several transaction features, the average values were much higher than the median values. This suggests that transaction amounts varied considerably between customers, with some customers recording much larger transactions than others.

### 6. Account Balance Analysis

The average daily account balances were examined across the six months.

Findings:
- Average balances were generally between 14,600 and 14,800.
- Median balances were much lower, at approximately 5,060 to 5,083.
- Some customers maintained much higher balances than others.
- Overall average balances remained fairly similar across the six months.

**Key Finding:** Account balances varied greatly between customers, which may provide useful information for predicting financial stress.

### 7. Transaction Behaviour Compared with Financial Stress

The transaction features were compared between customers who experienced financial stress and those who did not.

The following patterns were observed:

**Money Sent**
- Customers who experienced financial stress generally sent money more frequently.
- They also recorded higher total amounts sent and higher average highest-transaction amounts.

**Money Received**
- Customers who experienced financial stress generally received higher total amounts.
- Their receiving frequency and number of senders changed across the six months.

**Deposits**
- Customers who experienced financial stress recorded lower deposit activity in M1–M3.
- However, they recorded higher deposit activity and total deposit amounts in M4–M6.

**Withdrawals**
- Customers who experienced financial stress generally withdrew higher total amounts.
- Their withdrawal frequency also changed across the six months.

**Paybill and Merchant Payments**
- Customers who experienced financial stress generally recorded slightly higher transaction volumes and total payment amounts.

**Bank Transfers**
- Their bank transfer frequency was lower in M1–M3 but slightly higher in M4–M6.
- Total transfer amounts were also higher in the older months.

**Key Finding:** Customers who experienced financial stress showed different transaction patterns from those who did not. Changes in transaction activity and amounts across the six months may provide useful information for prediction.

### 8. Correlation Analysis

Correlation analysis was used to examine the linear relationship between numerical features and the target variable.

The highest positive correlations included:

| Feature | Correlation |
|---|---:|
| `m2_deposit_agents` | 0.0796 |
| `m6_daily_avg_bal` | 0.0767 |
| `m3_deposit_agents` | 0.0738 |
| `m1_deposit_agents` | 0.0733 |
| `m5_daily_avg_bal` | 0.0722 |

The results showed that no individual numerical feature had a strong linear relationship with financial stress.

A separate correlation check was also carried out between numerical features. No feature pairs had an absolute correlation greater than 0.90.

**Key Finding:** No individual feature showed a strong linear relationship with the target. However, several features may still provide useful information when combined in a machine learning model.

## Data Preparation

After completing the initial EDA, the data was prepared for machine learning.

### 1. Separating Features and Target

The target variable, `liquidity_stress_next_30d`, was separated from the other columns.

- `X` contains the input features.
- `y` contains the target variable.

The `ID` column was excluded from the model features because it is used to identify customers rather than describe their transaction behaviour.

### 2. Train-Validation Split

The dataset was divided into training and validation sets.

A stratified split was used to maintain the original target distribution in both sets.

| Dataset | Number of Rows |
|---|---:|
| Training set | 32,000 |
| Validation set | 8,000 |

Both sets maintained the same target distribution of approximately 85% class 0 and 15% class 1.

The validation set was used to evaluate how well the models performed on data they had not seen during training.

### 3. Handling Categorical Features

The dataset contained five categorical features:

- Gender
- Region
- Smartphone
- Segment
- Earning pattern

One-Hot Encoding was used to convert these categories into numerical columns that machine learning models could understand.

The encoder was configured with `handle_unknown='ignore'` to handle categories that may appear in validation data but were not present during training.

### 4. Scaling Numerical Features

StandardScaler was used to scale numerical features for the Logistic Regression model.

This helps prevent features with larger numerical values from having an unfair influence on the model simply because of their scale.

The processed training and validation data contained 194 features after encoding.

## Model Development

Four initial machine learning models were trained and evaluated.

The models were:

1. Logistic Regression
2. Random Forest Classifier
3. Extra Trees Classifier
4. HistGradientBoosting Classifier

Each model was evaluated using Log Loss and ROC-AUC.

Probability predictions were obtained using `predict_proba()` because the project requires predicted probabilities.

### Initial Model Results

| Model | Log Loss | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.3777 | 0.7507 |
| Random Forest | 0.3514 | 0.7894 |
| Extra Trees | 0.3771 | 0.7473 |
| HistGradientBoosting | 0.2872 | 0.8747 |

**Observation:** HistGradientBoosting performed best among the four initial models. It recorded the lowest Log Loss and highest ROC-AUC.

## Hyperparameter Tuning

After comparing the initial models, HistGradientBoosting was selected for further improvement.

RandomizedSearchCV was used to test different combinations of model settings.

The tuning process explored:
- Learning rate
- Number of iterations
- Maximum number of leaf nodes
- Minimum samples per leaf
- L2 regularisation

Three-fold cross-validation was used, with negative Log Loss as the scoring measure.

### Best Parameters Found

| Parameter | Best Value |
|---|---:|
| Learning rate | 0.05 |
| Maximum iterations | 300 |
| Maximum leaf nodes | 45 |
| Minimum samples per leaf | 50 |
| L2 regularisation | 1 |

The best cross-validation Log Loss was approximately 0.2851.

### Tuned Model Results

The tuned model was evaluated on the validation set.

- Log Loss: **0.2859**
- ROC-AUC: **0.8763**

The tuned model performed slightly better than the original HistGradientBoosting model.

## Overfitting Assessment

An overfitting check was carried out by comparing the tuned model's performance on the training and validation sets.

| Metric | Training | Validation |
|---|---:|---:|
| Log Loss | 0.1706 | 0.2859 |
| ROC-AUC | 0.9797 | 0.8763 |

The model performed much better on the training data than on the validation data.

This suggests that the model may be overfitting. In other words, it learned the training data very well but did not perform equally well on unseen data.

### Regularised Model

Another HistGradientBoosting model was trained with stronger regularisation to reduce overfitting.

The model used:
- 200 iterations
- Learning rate of 0.03
- Maximum of 15 leaf nodes
- Minimum of 70 samples per leaf
- L2 regularisation of 5

Its results were:

- Log Loss: 0.3267
- ROC-AUC: 0.8398

Although the regularised model reduced the difference between training and validation performance, its validation results were worse.

Therefore, the tuned HistGradientBoosting model remains the best-performing model so far.

## Model Comparison

The table below summarises all the models evaluated so far.

| Model | Log Loss | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.3777 | 0.7507 |
| Random Forest | 0.3514 | 0.7894 |
| Extra Trees | 0.3771 | 0.7473 |
| Original HistGradientBoosting | 0.2872 | 0.8747 |
| Tuned HistGradientBoosting | **0.2859** | **0.8763** |
| Regularised HistGradientBoosting | 0.3267 | 0.8398 |

The tuned HistGradientBoosting model currently gives the best validation results, with a Log Loss of 0.2859 and ROC-AUC of 0.8763.

## Current Best Model

**Tuned HistGradientBoosting Classifier**

| Evaluation Metric | Result |
|---|---:|
| Validation Log Loss | 0.2859 |
| Validation ROC-AUC | 0.8763 |

This is the best model based on the validation results obtained so far.

However, the model still shows signs of overfitting. Further analysis and improvement are needed before making a final model selection.

## Tools and Technologies

The following tools and libraries have been used in this project:

- **Python** – Main programming language.
- **Jupyter Notebook** – Data analysis and model development environment.
- **Pandas** – Data loading, cleaning and manipulation.
- **NumPy** – Numerical operations.
- **Matplotlib and Seaborn** – Data visualisation.
- **Scikit-learn** – Data preprocessing, model training, hyperparameter tuning and evaluation.
- **Git and GitHub** – Project version control and documentation.

## Project Workflow

The project has followed these main stages:

1. Understanding the project problem.
2. Loading and inspecting the dataset.
3. Checking data types, missing values and duplicates.
4. Exploring the target variable.
5. Carrying out customer profile analysis.
6. Examining customer activity and transaction behaviour.
7. Comparing transaction patterns with financial stress.
8. Performing correlation analysis.
9. Separating features and target.
10. Splitting the data into training and validation sets.
11. Encoding categorical features and scaling numerical features where needed.
12. Training initial machine learning models.
13. Comparing model performance.
14. Tuning the HistGradientBoosting model.
15. Checking for overfitting.
16. Training a more regularised model and comparing its performance.

## Remaining Tasks

The project is still in progress. The following tasks remain:

- [ ] Carry out feature importance analysis to identify the features that contribute most to prediction.
- [ ] Explore feature engineering to create additional useful features from the six months of transaction history.
- [ ] Compare the performance of the models after feature engineering.
- [ ] Further assess overfitting and model performance.
- [ ] Select the final model based on validation results.
- [ ] Retrain the selected model using the full training dataset.
- [ ] Generate probability predictions for the separate test dataset, if required.
- [ ] Prepare the final predictions and project report.

## Conclusion

This project explores how mobile money transaction history can be used to predict customers who may experience financial stress within the next 30 days.

The EDA showed differences in transaction behaviour and account balances between customers who experienced financial stress and those who did not.

Several machine learning models were trained and compared. HistGradientBoosting performed best among the initial models, and hyperparameter tuning produced a small improvement.

The current best model achieved a validation Log Loss of 0.2859 and ROC-AUC of 0.8763.

Although these results are promising, the model still shows signs of overfitting. More work is needed on feature importance, feature engineering and final model selection.

The overall aim is to develop a model that can identify possible early signs of financial stress from mobile money transaction behaviour.

---

**Project Status:** In Progress

**Current Best Model:** Tuned HistGradientBoosting Classifier

**Best Validation Log Loss:** 0.2859

**Best Validation ROC-AUC:** 0.8763
