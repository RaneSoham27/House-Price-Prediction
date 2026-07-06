# 🏠 House Price Prediction using Simple Linear Regression

A beginner-friendly Machine Learning project that predicts house prices based on house area using **Simple Linear Regression**.

This project demonstrates the complete Machine Learning workflow, including dataset loading, data exploration, missing value handling, categorical encoding, train-test split, model training, prediction, evaluation, and visualization.

---

# 📌 Project Objective

The objective of this project is to predict the price of a house based on its area (in square feet) using Simple Linear Regression.

### Example

```text
Input  : 1200 sq.ft
Output : Predicted House Price in Lakhs
```

---

# 📂 Dataset Information

The dataset contains the following features:

| Column | Description |
|--------|-------------|
| Area | Size of the house in square feet |
| Bedrooms | Number of bedrooms |
| Age | Age of the house |
| Location | Urban or Rural |
| Price | House price in Lakhs |

### Model Input

For this project, the model uses only:

```text
Area → Price
```

The remaining columns are included to demonstrate data preprocessing techniques such as missing value handling and categorical encoding.

---

# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

# 📚 Machine Learning Concepts Covered

- CSV File Handling
- Pandas DataFrame
- Data Exploration
- Missing Value Handling
- SimpleImputer
- Label Encoding
- One Hot Encoding
- ColumnTransformer
- Feature Selection
- Train-Test Split
- Simple Linear Regression
- Best Fit Line
- Prediction
- Model Evaluation
- MAE
- MSE
- RMSE
- R² Score
- Data Visualization

---

# 🔄 Machine Learning Workflow

```text
Load Dataset
      │
      ▼
Explore Dataset
      │
      ▼
Handle Missing Values
      │
      ▼
Encode Categorical Data
      │
      ▼
Create Features (X) and Target (y)
      │
      ▼
Train-Test Split
      │
      ▼
Train Simple Linear Regression Model
      │
      ▼
Predict House Prices
      │
      ▼
Evaluate Model
      │
      ▼
Visualize Results
```

---


# 📊 Output Graphs

## Training Set Regression

![Training Regression](images/training_regression.png)

---

## Testing Set Regression

![Testing Regression](images/testing_regression.png)

---

# ▶️ How to Run the Project

### Clone the repository

```bash
git clone https://github.com/RaneSoham27/House-Price-Prediction.git
```

### Move into the project folder

```bash
cd House-Price-Prediction
```

### Install the required libraries

```bash
pip install -r requirements.txt
```

### Run the project

```bash
python src/main.py
```

---

# 🧪 Sample Prediction

```text
==================================================
🏠 HOUSE PRICE PREDICTION SYSTEM
==================================================

Enter House Area (sq.ft): 1200

Predicted House Price : ₹ 41.43 Lakhs
==================================================
```

---

# 📈 Model Evaluation Metrics

The project evaluates the trained model using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

These metrics help measure how accurately the model predicts house prices.

---

# 📌 Key Learnings

During this project, I learned:

- Loading datasets using Pandas
- Exploring and understanding datasets
- Handling missing values using SimpleImputer
- Encoding categorical variables
- Splitting datasets into training and testing sets
- Training a Simple Linear Regression model
- Predicting new values
- Evaluating model performance
- Visualizing regression results using Matplotlib

---

# 🚀 Future Improvements

- Multiple Linear Regression
- Polynomial Regression
- Larger Real-World Dataset
- Correlation Heatmap
- Streamlit Web Application
- Model Deployment
- Better Prediction Accuracy

---

# 📌 Note

This is a beginner-level Machine Learning project created to understand the complete workflow of **Simple Linear Regression**.

The prediction may not be perfectly accurate because the model currently uses only one independent variable (**Area**) for prediction.

In future versions, additional features such as Bedrooms, Age, and Location will be used to improve prediction accuracy using Multiple Linear Regression.

---

# 👨‍💻 Author

**Soham Rane**

---

## ⭐ If you found this project useful, consider giving it a Star on GitHub!