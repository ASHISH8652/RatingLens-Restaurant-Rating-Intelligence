import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt

def analyze_importance():
    # 1. Load the saved model
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "best_rating_model.pkl")
    
    if not os.path.exists(model_path):
        print("Model not found. Run train.py first!")
        return

    pipeline = joblib.load(model_path)
    
    # 2. Extract the trained Random Forest model and the Preprocessor
    rf_model = pipeline.named_steps['model']
    preprocessor = pipeline.named_steps['preprocessor']
    
    # 3. Get feature names after One-Hot Encoding
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_features = cat_encoder.get_feature_names_out()
    num_features = preprocessor.transformers_[0][2]
    
    all_feature_names = list(num_features) + list(cat_features)
    
    # 4. Get feature importances from the Random Forest
    importances = rf_model.feature_importances_
    
    # 5. Create a DataFrame to sort them
    feature_imp_df = pd.DataFrame({
        "Feature": all_feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)
    
    # Print the Top 15 features
    print("\n--- Top 15 Most Influential Features for Restaurant Ratings ---")
    print(feature_imp_df.head(15).to_string(index=False))
    
    # 6. Plot the Top 15 features
    plt.figure(figsize=(10, 6))
    top_15 = feature_imp_df.head(15)
    
    # Clean up the feature names for the plot (remove "cat__" and "num__" prefixes)
    top_15['Feature'] = top_15['Feature'].str.replace('cat__', '').str.replace('num__', '')
    
    plt.barh(top_15['Feature'], top_15['Importance'], color='skyblue')
    plt.xlabel('Importance Score')
    plt.title('Top 15 Features Influencing Restaurant Ratings')
    plt.gca().invert_yaxis() # Highest importance at the top
    plt.tight_layout()
    
    # Save the plot
    plot_path = os.path.join(BASE_DIR, "feature_importance.png")
    plt.savefig(plot_path)
    print(f"\n✅ Saved feature importance plot to: {plot_path}")

if __name__ == "__main__":
    analyze_importance()