# Tool Price & Type Prediction with KNN

University Machine Learning project (Nov–Dec 2026), built in a team of 4.

This project applies the **k-nearest neighbors (KNN)** algorithm to the *Multi-Task Tool Prediction* dataset to solve two tasks:
- **Regression**: predict a tool's price (`Price`)
- **Classification**: predict its type (`ToolType`, 56 classes)

> Note: the notebook's comments and explanations are written in French.

## Dataset

- 100,000 observations, 24 columns (dimensions, weight, power, torque, battery, manufacturer, material, etc.)
- Source: [https://www.kaggle.com/competitions/multi-task-tool-prediction/data]

## Methodology

1. **Data inspection**: data types, duplicates, missing values
2. **Cleaning**: dropped the `Id` column; dropped `Battery_Type` (79% missing) while keeping a missing-value indicator
3. **One-hot encoding** of categorical variables
4. **Standardization** (`StandardScaler`) fitted on the training set only, to avoid data leakage
5. **Train/test split**: 80% / 20% (`random_state=42`, stratified for classification)
6. **Choosing the best K** by comparing performance across several values
7. **Evaluation** of the final model

## Results

| Task | Best K | Results |
|---|---|---|
| Regression (price) | 19 | R² = 0.85 · MAE = 411.9 · RMSE = 530.3 |
| Classification (tool type) | 17 | Accuracy = 20.8% · Weighted F1 = 0.205 |

**Analysis:**
- Price is predicted well. It is strongly correlated with battery capacity (0.84), power (0.79) and torque (0.77).
- Classification is harder: with 56 classes, random guessing would give about 2%, so the model performs roughly 10 times better than chance. Some tools are recognized well (e.g. Screwdriver, F1 = 0.86), while others are often confused because their physical characteristics are similar.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter / Anaconda

## Getting started

```bash
git clone https://github.com/[your-username]/knn-tool-prediction.git
cd knn-tool-prediction
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook knn_tool_prediction.ipynb
```

Place `Multi-Task Tool Prediction.csv` in the same folder as the notebook.

## Possible improvements

- Try other models (Random Forest, Gradient Boosting) for classification
- Reduce the number of features or group similar classes together
