# RatingLens AI — Restaurant Rating & Intelligence Engine

<div align="center">

# 🍽️ RatingLens AI

### An Intelligent Restaurant Analytics & Rating Prediction Platform

<img src="https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Streamlit-Framework-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
<img src="https://img.shields.io/badge/Scikit--Learn-Machine_Learning-orange?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/Plotly-Visualization-3F4F75?style=for-the-badge&logo=plotly&logoColor=white"/>
<img src="https://img.shields.io/badge/Folium-Geo_Mapping-green?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Deployment-Streamlit_Cloud-46E3B7?style=for-the-badge&logo=streamlit&logoColor=white"/>

<br/>

**An end-to-end Machine Learning application developed as part of the Cognifyz Technologies Machine Learning Internship. RatingLens AI transforms restaurant data into meaningful predictions, business insights, personalized restaurant discovery, and interactive geographical visualizations.**

<br/>

[🚀 Live Application](https://ratinglens-restaurant-rating-intelligence-ufxv6ex8ighwaaylbsm6.streamlit.app/) 
&nbsp; | &nbsp;
[💻 GitHub Repository](https://github.com/ASHISH8652/RatingLens-Restaurant-Rating-Intelligence)

</div>

---

## 📌 About The Project

**RatingLens AI** is a Machine Learning-powered restaurant intelligence platform designed to analyze restaurant data, predict customer ratings, and discover restaurants based on user preferences.

The application combines Machine Learning, Data Analytics, Data Visualization, and external API integration into one interactive dashboard.

Instead of simply displaying restaurant information, RatingLens AI helps users understand how different factors influence restaurant ratings and explore restaurant markets through interactive visualizations.

### 🎯 Project Objectives

- Build a Machine Learning model to predict restaurant ratings.
- Understand the relationship between restaurant features and customer ratings.
- Explore restaurant market trends using interactive visualizations.
- Recommend restaurants based on location, cuisine, and budget.
- Visualize restaurant locations through interactive maps.
- Integrate live weather information for additional contextual insights.

---

## ✨ Key Features

### 🎯 1. Restaurant Rating Prediction

- Predicts restaurant ratings using a trained Random Forest Regressor.
- Accepts multiple restaurant-related inputs.
- Uses a Scikit-Learn preprocessing and prediction pipeline.
- Displays predicted ratings on a 0–5 scale.
- Provides an experimental model confidence indicator based on prediction variation across decision trees.

### 📊 2. Machine Learning Model Evaluation

- Implements Linear Regression.
- Implements Random Forest Regressor.
- Implements Gradient Boosting Regressor.
- Compares models using evaluation metrics.
- Selects the best-performing model based on R² score.
- Saves the trained model using Joblib.

**Current Model Performance**

| Evaluation Metric | Result |
|---|---:|
| Algorithm | Random Forest Regressor |
| R² Score | 0.5834 |
| Mean Absolute Error (MAE) | 0.2607 |
| Number of Estimators | 100 |
| Prediction Range | 0–5 |

### 🤖 3. Content-Based Restaurant Recommender

Discover restaurants according to your preferences.

Features:

- Select your preferred city.
- Enter your preferred cuisine.
- Set your maximum budget.
- Filter restaurants using the selected preferences.
- Rank matching restaurants using ratings and popularity.
- Display the top five recommendations.

### 🌤️ 4. Live Weather Integration

- Integrates OpenWeatherMap API.
- Retrieves weather information for the selected city.
- Displays temperature and weather conditions.
- Generates contextual suggestions based on weather conditions.
- Includes fallback handling when API credentials are unavailable.

### 📈 5. Interactive Business Analytics

Explore restaurant market trends using Plotly.

Visualizations include:

- Average cost versus restaurant ratings.
- Price range distribution.
- Restaurant rating comparisons.
- Top cuisine analysis.
- Rating distribution across popular cuisines.

### 🗺️ 6. Interactive Geographical Mapping

- Visualizes restaurant locations using Folium.
- Displays restaurant coordinates.
- Shows restaurant names, cuisines, and ratings.
- Uses color-coded markers to represent rating categories.
- Supports interactive map navigation.
- Includes satellite map visualization.

### 🎨 7. Premium Dashboard Interface

- Modern dark-themed dashboard.
- Custom CSS styling.
- Glassmorphism-inspired interface.
- Interactive dashboard tabs.
- Responsive layout.
- Custom metric cards and visual components.

### 📥 8. Downloadable Prediction Reports

- Generates prediction reports.
- Includes predicted restaurant ratings.
- Displays weather information.
- Allows users to download reports in TXT format.

---

## 🧠 How RatingLens AI Works

The application follows an end-to-end Machine Learning workflow.

```text
                  Restaurant Dataset
                          |
                          ▼
                 Data Loading & Analysis
                          |
                          ▼
                 Data Preprocessing
                          |
                          ▼
                  Feature Engineering
                          |
             ┌────────────┼────────────┐
             ▼            ▼            ▼
        Linear         Random       Gradient
       Regression      Forest       Boosting
             │            │            │
             └────────────┼────────────┘
                          |
                          ▼
                   Model Evaluation
                          |
                          ▼
                 Best Model Selection
                          |
                          ▼
                  Model Serialization
                     (Joblib)
                          |
                          ▼
                  Streamlit Dashboard
                          |
             ┌────────────┼────────────┐
             ▼            ▼            ▼
         Prediction   Analytics    Recommender
             │            │            │
             └────────────┼────────────┘
                          |
                          ▼
                   Geo-Mapping
                          |
                          ▼
                Weather Integration
                          |
                          ▼
                 Interactive Insights
```

### 🔬 Machine Learning Pipeline

The prediction system uses the following input features:

| Feature | Description |
|---|---|
| Country Code | Restaurant country identifier |
| City | Restaurant location |
| Cuisines | Available restaurant cuisines |
| Average Cost for Two | Estimated dining cost |
| Price Range | Restaurant price category |
| Table Booking | Table booking availability |
| Online Delivery | Online delivery availability |
| Votes | Number of customer votes |

**Target Variable:** `Aggregate rating`

The preprocessing pipeline uses:

- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- ColumnTransformer for combining preprocessing operations.
- Scikit-Learn Pipeline for integrating preprocessing and model training.

To prevent direct target leakage, `Rating color` and `Rating text` are excluded from the training features.

---

## 🚀 Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend Framework | Streamlit |
| Machine Learning | Scikit-Learn |
| ML Algorithms | Linear Regression, Random Forest, Gradient Boosting |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly Express |
| Geographical Mapping | Folium, Streamlit-Folium |
| Data Cleaning | ftfy |
| Model Serialization | Joblib |
| External API | OpenWeatherMap |
| Map Tiles | CARTO, Esri |
| Development | Jupyter Notebook, VS Code |
| Deployment | Streamlit Community Cloud |
| Version Control | Git & GitHub |

---

## 📂 Project Structure

```text
RatingLens-Restaurant-Rating-Intelligence/
│
├── app.py
│
├── data/
│   ├── raw/
│   │   └── Dataset .csv
│   │
│   └── processed/
│       └── cleaned_restaurants.csv
│
├── models/
│   └── best_rating_model.pkl
│
├── notebooks/
│   └── 01_eda_cleaning.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── generate_data.py
│   ├── feature_importance.py
│   └── init.py
│
├── feature_importance.png
│
├── requirements.txt
│
├── .gitignore
│
├── LICENSE
│
└── README.md
```

### 📁 Directory Explanation

| File / Directory | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `data/raw/` | Original restaurant dataset |
| `data/processed/` | Processed restaurant dataset |
| `models/` | Saved Machine Learning model |
| `notebooks/` | Exploratory Data Analysis |
| `src/data_loader.py` | Dataset loading utilities |
| `src/preprocessing.py` | Data preprocessing |
| `src/train.py` | Model training and evaluation |
| `src/generate_data.py` | Data generation and preparation |
| `src/feature_importance.py` | Feature importance visualization |
| `requirements.txt` | Python dependencies |
| `feature_importance.png` | Feature importance visualization |

---

## ⚙️ Installation & Setup

Follow these steps to run RatingLens AI on your local machine.

### 1. Prerequisites

Make sure you have installed:

- Python 3.10 or higher.
- Git.
- VS Code or Jupyter Notebook.
- A working internet connection.

### 2. Clone Repository

```bash
git clone https://github.com/ASHISH8652/RatingLens-Restaurant-Rating-Intelligence.git

cd RatingLens-Restaurant-Rating-Intelligence
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 5. Configure API Keys

RatingLens AI supports OpenWeatherMap and CARTO API integration.

Create a folder named `.streamlit` in the project directory.

Inside it, create:

```text
.streamlit/
    secrets.toml
```

Add your API credentials:

```toml
OPENWEATHER_KEY = "your_openweather_api_key"
CARTO_KEY = "your_carto_api_key"
```

**Important:** Never upload your actual API keys or secrets to a public GitHub repository.

### 6. Run the Application

```bash
streamlit run app.py
```

Open your browser:

```text
http://localhost:8501
```

Your RatingLens AI dashboard is now ready!

---

## 🎯 Train Your Machine Learning Model

The project includes a separate model-training pipeline.

### Step 1: Prepare the Dataset

Ensure the original dataset exists at:

```text
data/raw/Dataset .csv
```

### Step 2: Configure the Training Script

Open:

```text
src/train.py
```

Update the dataset path in `load_data()` to use the local project directory instead of the original absolute Windows path.

### Step 3: Train the Models

Execute:

```bash
python src/train.py
```

The training script evaluates:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

### Step 4: Evaluate Performance

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### Step 5: Save the Best Model

The best-performing model is automatically saved to:

```text
models/best_rating_model.pkl
```

The Streamlit application loads this trained model for predictions.

---

## 🌐 Deployment (Streamlit Community Cloud)

RatingLens AI is deployed using Streamlit Community Cloud.

### Deployment Steps

1. Push your project to GitHub.
2. Visit Streamlit Community Cloud.
3. Sign in using your GitHub account.
4. Select **Create App**.
5. Choose the RatingLens AI repository.
6. Select the `main` branch.
7. Set the main file path to:

```text
app.py
```

8. Open Advanced Settings.
9. Add your API credentials under Secrets.

```toml
OPENWEATHER_KEY = "your_openweather_api_key"
CARTO_KEY = "your_carto_api_key"
```

10. Click Deploy.

**Deployment Platform:** Streamlit Community Cloud

---

## ⚠️ Honest Technical Notes

- The current Random Forest model achieves an R² score of approximately 0.5834 on its reported evaluation.
- The confidence indicator is derived from variation among individual decision-tree predictions. It should not be interpreted as a statistically calibrated probability of correctness.
- The recommender currently uses preference-based filtering and ranking, not collaborative filtering or deep learning.
- Weather information requires a valid OpenWeatherMap API key. Without it, the application uses fallback values.
- CARTO map tiles support an alternative fallback configuration.
- The training script currently contains an original local Windows dataset path that must be updated before running training on another machine.
- The deployed application uses the saved model and dataset included in the repository.

---

## 📊 Project Roadmap

### Completed Features

- [x] Restaurant dataset loading.
- [x] Exploratory Data Analysis.
- [x] Data preprocessing.
- [x] Feature engineering.
- [x] Linear Regression implementation.
- [x] Random Forest implementation.
- [x] Gradient Boosting implementation.
- [x] Model evaluation and selection.
- [x] Model serialization using Joblib.
- [x] Restaurant rating prediction.
- [x] Model performance metrics.
- [x] Content-based restaurant recommender.
- [x] Interactive business analytics.
- [x] Geographical restaurant mapping.
- [x] OpenWeatherMap integration.
- [x] Custom Streamlit dashboard.
- [x] Downloadable prediction reports.
- [x] Streamlit Cloud deployment.

### Planned Improvements

- [ ] Improve prediction accuracy through advanced feature engineering.
- [ ] Add explainable AI using SHAP.
- [ ] Develop a hybrid recommendation system.
- [ ] Implement collaborative filtering.
- [ ] Add restaurant comparison functionality.
- [ ] Introduce user authentication.
- [ ] Add saved restaurant collections.
- [ ] Build a mobile-friendly interface.
- [ ] Introduce automated model monitoring.
- [ ] Improve weather-based restaurant recommendations.

---

## 🔮 Future Vision

The long-term vision of RatingLens AI is to evolve into a more comprehensive restaurant intelligence platform.

Potential future capabilities include:

**1. Explainable AI**

Understand why a particular restaurant received a predicted rating through feature importance and model explanations.

**2. Advanced Recommendation Engine**

Combine content-based filtering and collaborative filtering to provide more personalized restaurant recommendations.

**3. Intelligent Business Insights**

Help restaurant owners understand customer preferences, market trends, and factors influencing customer ratings.

**4. Improved Prediction Models**

Experiment with additional Machine Learning techniques and feature engineering to improve prediction performance.

**5. Enhanced User Experience**

Develop a more personalized dashboard with restaurant comparisons, saved collections, and improved mobile accessibility.

---

## 🌐 Live Demo

Experience the deployed application:

<div align="center">

### 🍽️ RatingLens AI — Live Application

[![Open Application](https://img.shields.io/badge/OPEN_LIVE_APPLICATION-Visit_RatingLens_AI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ratinglens-restaurant-rating-intelligence-ufxv6ex8ighwaaylbsm6.streamlit.app/)

<br/>

[View Source Code](https://github.com/ASHISH8652/RatingLens-Restaurant-Rating-Intelligence)

</div>

---

## 👨‍💻 Developer

**Ashish Kumar Prusty**

Machine Learning & Data Science Enthusiast

📍 Odisha, India

- GitHub: [ASHISH8652](https://github.com/ASHISH8652)
- LinkedIn: [Ashish Kumar Prusty](https://www.linkedin.com/in/ashish-kumar-prusty-7947ba263/)

### Internship Collaboration

Developed as part of the **Cognifyz Technologies Machine Learning Internship**, focusing on practical Machine Learning implementation, restaurant data analysis, predictive modeling, and interactive application development.

---

## 📄 License

This project is distributed under the MIT License.

See the [LICENSE](LICENSE) file for more information.

---

<div align="center">

### ⭐ Support This Project

If you find RatingLens AI interesting or useful, consider giving this repository a star!

**Your support motivates further development and improvement.**

<br/>

Made with ❤️ and Python by **Ashish Kumar Prusty**

🍽️ **RatingLens AI — Turning Restaurant Data Into Intelligence.**

</div>
