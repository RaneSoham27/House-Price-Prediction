# ==========================================
# House Price Prediction
# Simple Linear Regression Project
# ==========================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. Load Dataset
# ==========================================

def load_dataset(file_path):
    dataset = pd.read_csv(file_path)
    return dataset


# ==========================================
# 2. Explore Dataset
# ==========================================

def explore_dataset(dataset):
    print("\n========== DATASET PREVIEW ==========")
    print(dataset.head())

    print("\n========== DATASET SHAPE ==========")
    print(dataset.shape)

    print("\n========== DATASET INFO ==========")
    print(dataset.info())

    print("\n========== STATISTICAL SUMMARY ==========")
    print(dataset.describe())

    print("\n========== MISSING VALUES ==========")
    print(dataset.isnull().sum())


# ==========================================
# 3. Handle Missing Values
# ==========================================

def handle_missing_values(dataset):
    age_imputer = SimpleImputer(
        missing_values=np.nan,
        strategy="mean"
    )

    dataset[["Age"]] = age_imputer.fit_transform(dataset[["Age"]])

    location_imputer = SimpleImputer(
        missing_values=np.nan,
        strategy="most_frequent"
    )

    dataset[["Location"]] = location_imputer.fit_transform(dataset[["Location"]])

    print("\n========== MISSING VALUES AFTER IMPUTATION ==========")
    print(dataset.isnull().sum())

    return dataset


# ==========================================
# 4. Encode Categorical Data
# ==========================================

def encode_categorical_data(dataset):
    label_encoder = LabelEncoder()

    dataset["Location_Label"] = label_encoder.fit_transform(dataset["Location"])

    print("\n========== LABEL ENCODING ==========")
    print(dataset[["Location", "Location_Label"]])

    column_transformer = ColumnTransformer(
        transformers=[
            ("encoder", OneHotEncoder(), ["Location"])
        ],
        remainder="passthrough"
    )

    encoded_data = column_transformer.fit_transform(
        dataset[["Location", "Area", "Bedrooms", "Age", "Price"]]
    )

    print("\n========== ONE HOT ENCODING ==========")
    print(encoded_data)

    return dataset


# ==========================================
# 5. Split Features and Target
# ==========================================

def split_features_target(dataset):
    X = dataset.iloc[:, 0:1].values
    y = dataset.iloc[:, -2].values

    return X, y


# ==========================================
# 6. Train Test Split
# ==========================================

def split_train_test(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0
    )

    print("\n========== TRAIN TEST SHAPES ==========")
    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test :", y_test.shape)

    return X_train, X_test, y_train, y_test


# ==========================================
# 7. Train Model
# ==========================================

def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)

    print("\n========== MODEL PARAMETERS ==========")
    print("Slope / Coefficient:", model.coef_)
    print("Intercept:", model.intercept_)

    return model


# ==========================================
# 8. Make Predictions
# ==========================================

def make_predictions(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\n========== ACTUAL VS PREDICTED ==========")
    print("Actual Price\tPredicted Price")

    for actual, predicted in zip(y_test, y_pred):
        print(f"{actual}\t\t{predicted:.2f}")

    return y_pred


# ==========================================
# 9. Evaluate Model
# ==========================================

def evaluate_model(y_test, y_pred):
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\n========== MODEL EVALUATION ==========")
    print("Mean Absolute Error :", mae)
    print("Mean Squared Error  :", mse)
    print("Root Mean Squared Error :", rmse)
    print("R2 Score :", r2)


# ==========================================
# 10. Visualize Results
# ==========================================

def visualize_results(X_train, y_train, X_test, y_test, model):
    os.makedirs("images", exist_ok=True)

    plt.scatter(X_train, y_train, color="blue", label="Actual Training Data")
    plt.plot(X_train, model.predict(X_train), color="red", label="Regression Line")
    plt.title("House Price Prediction - Training Set")
    plt.xlabel("Area (sq.ft)")
    plt.ylabel("Price (Lakhs)")
    plt.legend()
    plt.savefig("images/training_regression.png", dpi=300)
    plt.show()

    plt.scatter(X_test, y_test, color="green", label="Actual Test Data")
    plt.plot(X_train, model.predict(X_train), color="red", label="Regression Line")
    plt.title("House Price Prediction - Test Set")
    plt.xlabel("Area (sq.ft)")
    plt.ylabel("Price (Lakhs)")
    plt.legend()
    plt.savefig("images/testing_regression.png", dpi=300)
    plt.show()


# ==========================================
# 11. Predict Custom House Price
# ==========================================

def predict_custom_price(model):
    print("\n" + "=" * 50)
    print("🏠 HOUSE PRICE PREDICTION SYSTEM")
    print("=" * 50)

    area = float(input("\nEnter House Area (sq.ft): "))

    predicted_price = model.predict([[area]])

    print("-" * 50)
    print(f"Predicted House Price : ₹ {predicted_price[0]:.2f} Lakhs")
    print("-" * 50)


# ==========================================
# Main Function
# ==========================================

def main():
    dataset_path = "dataset/house_price.csv"

    dataset = load_dataset(dataset_path)

    explore_dataset(dataset)

    dataset = handle_missing_values(dataset)

    dataset = encode_categorical_data(dataset)

    X, y = split_features_target(dataset)

    X_train, X_test, y_train, y_test = split_train_test(X, y)

    model = train_model(X_train, y_train)

    y_pred = make_predictions(model, X_test, y_test)

    evaluate_model(y_test, y_pred)

    visualize_results(X_train, y_train, X_test, y_test, model)

    predict_custom_price(model)


if __name__ == "__main__":
    main()