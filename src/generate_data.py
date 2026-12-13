import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import ftfy

# 1. Load and prepare data
def load_data():
    # Dynamically find the project root directory
    # This works no matter where you run the script from!
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_path = os.path.join(BASE_DIR, "data", "raw", "Dataset .csv")
    
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Cannot find {raw_path}. Make sure the CSV is there.")
    
    try:
        df = pd.read_csv(raw_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(raw_path, encoding="latin1")

    # Fix text encoding
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda x: ftfy.fix_text(x) if isinstance(x, str) else x)

    # Basic Cleaning
    df = df.dropna(subset=["Cuisines"])
    df = df[df["Aggregate rating"] > 0].copy() # Only rated restaurants
    
    # Convert Yes/No to 1/0
    binary_cols = ["Has Table booking", "Has Online delivery"]
    for col in binary_cols:
        df[col] = df[col].map({"Yes": 1, "No": 0}).astype(int)

    print(f"Training data shape: {df.shape[0]} rows")
    return df

# 2. Prepare Features and Target
def prepare_features(df):
    features = [
        "Country Code", "City", "Cuisines", "Average Cost for two", 
        "Price range", "Has Table booking", "Has Online delivery", "Votes"
    ]
    target = "Aggregate rating"
    
    X = df[features]
    y = df[target]
    
    numeric_features = ["Average Cost for two", "Price range", "Votes"]
    categorical_features = ["Country Code", "City", "Cuisines", "Has Table booking", "Has Online delivery"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ])
    
    return X, y, preprocessor

# 3. Train and Evaluate
def train_and_evaluate():
    df = load_data()
    X, y, preprocessor = prepare_features(df)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_r2 = -float("inf")
    best_model_name = ""
    
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R²:   {r2:.4f}")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model = pipeline
            best_model_name = name
            
    print(f"\n🏆 Best Model: {best_model_name} (R² Score: {best_r2:.4f})")
    
    # Dynamically save the model in the models/ folder
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "best_rating_model.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    joblib.dump(best_model, model_path)
    print(f"✅ Saved best model to {model_path}")

if __name__ == "__main__":
    train_and_evaluate()