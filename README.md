#  AutoScope – UK Used Car Price Prediction & Market Segmentation

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-green)
![Status](https://img.shields.io/badge/Project-Completed-success)

##  Project Overview

**AutoScope** is a machine learning-based application developed to predict the estimated selling price of used cars in the UK and identify their market segments using unsupervised learning techniques.

The project combines supervised and unsupervised machine learning to provide two major functionalities:

1. **Used Car Price Prediction:** Estimates the market price of a used car based on its specifications using regression algorithms.
2. **Market Segmentation:** Groups similar used cars into different market segments using clustering algorithms.

The application provides an interactive interface built with Streamlit, allowing users to enter car specifications, obtain estimated prices, and explore the characteristics of the corresponding market segment.

##  Project Objectives

- Analyze the UK used-car market using historical vehicle data.
- Perform data cleaning and exploratory data analysis.
- Identify important factors influencing used-car prices.
- Develop and compare multiple regression models.
- Interpret model predictions using SHAP analysis.
- Apply dimensionality reduction using PCA.
- Perform customer and vehicle market segmentation using clustering.
- Compare K-Means, Hierarchical Clustering, and DBSCAN.
- Develop an interactive Streamlit application for real-time predictions.

##  Dataset Description

The dataset consists of used-car records collected from 11 UK car-brand datasets and combined into a single dataset.

**Dataset details:**

| Attribute | Description |
|---|---|
| Source | UK used-car CSV datasets |
| Number of source files | 11 |
| Combined cleaned records | 105,985 |
| Target variable | `price` |
| Regression task | Used-car price prediction |
| Classification task | Not included in the current application |
| Clustering task | Market segmentation |

### Important Features

| Feature | Description |
|---|---|
| brand | Manufacturer of the car |
| year | Manufacturing year |
| car_age | Age of the car |
| mileage | Total distance travelled |
| transmission | Manual, Automatic, Semi-Auto, etc. |
| fuelType | Petrol, Diesel, Hybrid, Electric, etc. |
| tax | Vehicle road tax |
| mpg | Miles per gallon |
| engineSize | Engine capacity |
| price | Selling price of the vehicle |

The `car_age` feature is derived using:

```python
car_age = 2026 - year
```

## 🧹 1. Data Cleaning

The initial dataset contains multiple CSV files from different manufacturers.

The datasets are combined and cleaned before performing further analysis.

### Cleaning activities

- Combined the 11 individual datasets.
- Checked dataset dimensions and column information.
- Removed duplicate records.
- Handled missing values.
- Corrected inconsistent data types.
- Checked invalid and inconsistent values.
- Created the derived feature `car_age`.
- Saved the cleaned dataset separately from the original source files.

**Output:**

`cleaned_data/used_cars_cleaned.csv`

## 📊 2. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the characteristics and distributions of the dataset.

### Analysis performed

- Univariate analysis
- Bivariate analysis
- Multivariate analysis
- Numerical feature distributions
- Categorical feature distributions
- Correlation analysis
- Relationship between mileage and price
- Relationship between car age and price
- Brand-wise price comparisons
- Fuel-type and transmission analysis
- Engine-size and price relationships

### Purpose

EDA helps identify patterns, relationships, distributions, and potential factors that influence used-car prices.

## ⚙️ 3. Data Preprocessing

The preprocessing stage prepares the dataset for machine learning algorithms.

### Numerical Features

- Missing-value handling using median imputation.
- Feature scaling using StandardScaler.

### Categorical Features

- Missing-value handling using most-frequent imputation.
- Categorical encoding using OneHotEncoder.

### Preprocessing Pipeline

Scikit-learn's `ColumnTransformer` and `Pipeline` are used to organize preprocessing and model training.

This ensures that the preprocessing steps are applied consistently during training and prediction.

## 🤖 4. Used Car Price Prediction – Regression

The regression module predicts the estimated selling price of a used car based on its features.

### Features Used

```python
[
    "brand",
    "car_age",
    "mileage",
    "transmission",
    "fuelType",
    "tax",
    "mpg",
    "engineSize"
]
```

**Target variable:** `price`

### Algorithms Implemented

| Algorithm | Description |
|---|---|
| Decision Tree Regressor | Predicts prices using decision-based splits |
| Random Forest Regressor | Combines multiple decision trees |
| XGBoost Regressor | Uses gradient boosting to improve prediction performance |

### Model Evaluation Metrics

The models are evaluated using:

**R² Score**

Measures how well the model explains the variation in the target variable.

**Mean Absolute Error (MAE)**

Measures the average absolute difference between actual and predicted prices.

**Root Mean Squared Error (RMSE)**

Measures prediction errors while penalizing larger errors more heavily.

### Model Comparison

The models are compared using training and testing R² scores, MAE, and RMSE to identify the most suitable model.

The XGBoost model was selected as the final price prediction model based on its test performance.

### Saved Model

`best_car_price_model.pkl`

## 🔍 5. SHAP Analysis – Model Explainability

SHAP (SHapley Additive exPlanations) is used to understand how individual features influence the model's predictions.

### Objectives

- Identify important features affecting car prices.
- Understand positive and negative feature contributions.
- Explain individual model predictions.
- Improve the interpretability of the regression model.

### SHAP Visualizations

- SHAP Summary Plot
- SHAP Bar Plot
- SHAP Dependence Plot
- SHAP Feature Importance Analysis

SHAP helps explain why the model predicts a particular price for a vehicle.

## 📉 6. Principal Component Analysis (PCA)

Principal Component Analysis is used as a dimensionality reduction technique.

### Objectives

- Reduce the dimensionality of the processed feature space.
- Identify major patterns in the dataset.
- Visualize high-dimensional data in two dimensions.
- Support the visualization of clustering results.

### Visualization

The first two principal components, PC1 and PC2, are used to visualize the clustering results.

## 🧩 7. Market Segmentation – Clustering

Unsupervised learning is used to group similar vehicles based on their specifications.

### Features Used

```python
[
    "brand",
    "car_age",
    "mileage",
    "transmission",
    "fuelType",
    "tax",
    "mpg",
    "engineSize"
]
```

The target variable `price` is excluded from clustering.

### Clustering Algorithms

**1. K-Means Clustering**

- Divides the dataset into four clusters.
- Uses cluster centroids to assign vehicles.
- Supports assigning new car inputs using `predict()`.

**2. Hierarchical Clustering**

- Builds a hierarchy of clusters.
- Uses a dendrogram to understand cluster relationships.
- Helps explore hierarchical structures in the dataset.

**3. DBSCAN**

- Groups points based on density.
- Identifies dense regions and noise points.
- Does not require specifying the number of clusters beforehand.

### Clustering Evaluation Metrics

| Metric | Purpose |
|---|---|
| Silhouette Score | Measures cluster separation and cohesion |
| Davies-Bouldin Index | Evaluates similarity between clusters |
| Calinski-Harabasz Index | Measures between-cluster and within-cluster dispersion |

### K-Means Segment Profiles

The final K-Means clusters are analyzed using average price, average car age, average mileage, and the most common brand, fuel type, and transmission.

The current cluster profiles are:

| Cluster | Dominant Brand | Common Fuel | Common Transmission | Average Price |
|---|---|---|---|---:|
| 0 | Ford | Diesel | Manual | £11,028.66 |
| 1 | Ford | Petrol | Manual | £14,225.47 |
| 2 | Ford | Diesel | Manual | £11,129.30 |
| 3 | Mercedes | Diesel | Semi-Auto | £26,784.67 |

These profiles describe the most common characteristics of vehicles in each cluster. Individual vehicles are assigned based on their distance from the learned K-Means centroids.

## 🌐 8. Streamlit Web Application

The final application integrates the trained regression and clustering models into a single interactive interface.

### Application Features

**1. Car Details Input**

Users can enter:

- Brand
- Manufacturing year
- Mileage
- Transmission
- Fuel type
- Tax
- MPG
- Engine size

**2. Price Prediction**

The trained XGBoost regression pipeline estimates the selling price.

**3. Market Segment Prediction**

The trained K-Means model assigns the entered vehicle to one of the four clusters.

**4. Segment Profile**

Displays:

- Average segment price
- Average car age
- Average mileage
- Dominant brand
- Common fuel type
- Common transmission

**5. Clustering Visualization**

Users can explore clustering visualizations for:

- K-Means
- Hierarchical Clustering
- DBSCAN

**6. Prediction Details**

The application also displays distances from the input vehicle to the K-Means cluster centres.

### UI Design

The application uses:

- Streamlit for the user interface.
- Custom CSS for styling.
- Matplotlib and Seaborn for visualizations.
- A light grey background.
- White result cards.
- Dark dropdown menus.
- Yellow prediction buttons.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Regression | Decision Tree, Random Forest, XGBoost |
| Clustering | K-Means, Hierarchical, DBSCAN |
| Model Explainability | SHAP |
| Dimensionality Reduction | PCA |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## 📁 Project Structure

```text
AutoScope/
│
├── cleaned_data/
│   ├── used_cars_cleaned.csv
│   └── final_cluster_profiles.csv
│
├── models/
│   ├── kmeans_model.pkl
│   ├── clustering_preprocessor.pkl
│   ├── kmeans_plot.csv
│   ├── hierarchical_plot.csv
│   └── dbscan_plot.csv
│
├── notebooks/
│   ├── 01_DATA_CLEANING.ipynb
│   ├── 02_PREPROCESSING.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_REGRESSION.ipynb
│   ├── 05_SHAP_ANALYSIS.ipynb
│   ├── 06_PCA.ipynb
│   ├── 07_CLUSTERING.ipynb
│   └── 08_CLUSTER_ANALYSIS.ipynb
│
├── best_car_price_model.pkl
├── app.py
├── requirements.txt
└── README.md
```

*Note: Adjust the folder names in this structure to match your actual GitHub repository.*

## 💻 Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### Step 2: Navigate to the Project Folder

```bash
cd AutoScope
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 📦 Requirements

The project uses the following Python libraries:

```text
streamlit
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
shap
joblib
jupyter
```

You can save these dependencies in a `requirements.txt` file.

For reproducibility, it is recommended to use the same package versions used during model training.

## 📈 Project Workflow

```text
Raw UK Used Car Datasets
          |
          v
    Data Cleaning
          |
          v
 Exploratory Data Analysis
          |
          v
   Data Preprocessing
          |
          +------------------------+
          |                        |
          v                        v
   Regression Models         Clustering
          |                        |
          v                        v
   Model Evaluation          PCA Analysis
          |                        |
          v                        v
   XGBoost Selection       Cluster Evaluation
          |                        |
          v                        v
    SHAP Analysis          Segment Analysis
          |                        |
          +------------+-----------+
                       |
                       v
                Streamlit App
                       |
                       v
            Price & Segment Prediction
```

## 🚀 Future Enhancements

Potential improvements for future versions include:

- Hyperparameter optimization for regression and clustering models.
- Improved model generalization and prediction accuracy.
- Additional vehicle features such as model, trim, and vehicle condition.
- Interactive comparison of different vehicle prices.
- Advanced market trend analysis.
- Integration with live used-car listings.
- Model monitoring and periodic retraining.
- Deployment using Streamlit Community Cloud.

## ⚠️ Limitations

- Predicted prices are estimates based on historical training data.
- Actual market prices may vary depending on vehicle condition, location, demand, and other factors.
- Clustering results depend on feature selection, preprocessing, and the trained K-Means centroids.
- Cluster descriptions represent dominant characteristics, not strict rules for every vehicle.
- The model may perform differently on vehicles with specifications outside the training data distribution.

