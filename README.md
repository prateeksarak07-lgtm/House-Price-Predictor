# 🏠 House Price Prediction

A Machine Learning project that predicts house prices based on important property features such as area, number of bedrooms, and number of bathrooms using **Linear Regression**.

## 📌 Project Overview

The objective of this project is to build a regression model that estimates house prices using historical property data.

The project covers the basic Machine Learning workflow, including data generation, data analysis, visualization, model training, prediction, and performance evaluation.

## 🛠️ Technologies Used

- **Python** – Programming language
- **NumPy** – Numerical computations
- **Pandas** – Data manipulation and analysis
- **Matplotlib & Seaborn** – Data visualization
- **Scikit-learn** – Machine Learning model and evaluation
- **Joblib** – Model serialization (if used)

## 📂 Project Structure

```text
House-Price-Prediction/
│
├── GenerateData.py      # Generates the dataset
├── House.py             # Data analysis and model training
├── houseprices.csv      # Dataset
└── README.md            # Project documentation
```

## 📊 Dataset Description

The dataset contains the following features:

| Feature | Description |
|---|---|
| Area | Area of the house in square feet |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Price | House price in lakhs (target variable) |

**Note:** The current dataset is synthetically generated for learning and experimentation. It does not represent actual market prices.

## ⚙️ Machine Learning Workflow

1. Generate and load the dataset.
2. Explore the dataset using Pandas.
3. Analyze relationships between features using visualizations.
4. Separate independent variables (X) and target variable (y).
5. Split the dataset into training and testing sets.
6. Train a Linear Regression model.
7. Predict house prices using the trained model.
8. Evaluate model performance.

## 🤖 Algorithm

**Linear Regression**

Linear Regression is a supervised Machine Learning algorithm used to predict continuous numerical values.

The model estimates house prices using:

\[
Price = b_0+b_1(Area)+b_2(Bedrooms)+b_3(Bathrooms)
\]

Where:
- \(b_0\) = Intercept
- \(b_1,b_2,b_3\) = Model coefficients

## 📈 Model Evaluation

The model is evaluated using the following metrics:

- **MAE (Mean Absolute Error):** Average absolute prediction error.
- **MSE (Mean Squared Error):** Average squared prediction error.
- **RMSE (Root Mean Squared Error):** Square root of MSE.
- **R² Score:** Measures how well the model explains variations in house prices.

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/House-Price-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd House-Price-Prediction
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 4. Generate the dataset (optional)

```bash
python GenerateData.py
```

### 5. Run the model

```bash
python House.py
```

## 🎯 Learning Outcomes

- Understanding the fundamentals of supervised Machine Learning.
- Working with datasets using Pandas and NumPy.
- Performing exploratory data analysis (EDA).
- Understanding Linear Regression.
- Training and testing ML models.
- Evaluating regression model performance.

## 🔮 Future Improvements

- Use real-world housing datasets.
