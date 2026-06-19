"""
🏠 HOUSE PRICE PREDICTION - COMPLETE PROJECT
🤖 Algorithms: Linear Regression, Random Forest
💰 Currency: Indian Rupees (₹)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🏠 HOUSE PRICE PREDICTION SYSTEM")
print("🤖 AI-Powered Real Estate Price Estimator")
print("💰 Currency: Indian Rupees (₹)")
print("="*70)

# ============================================
# 📊 STEP 1: CREATE SYNTHETIC DATASET
# ============================================

def create_indian_dataset(n=1000):
    """Generate synthetic Indian real estate dataset"""
    np.random.seed(42)
    
    area = np.random.randint(600, 5000, n)
    bedrooms = np.random.randint(1, 6, n)
    location = np.random.choice(['Mumbai', 'Bangalore', 'Delhi', 'Pune', 'Chennai'], n)
    age = np.random.randint(0, 45, n)
    floors = np.random.randint(1, 4, n)
    proximity_to_metro = np.random.choice([0, 1, 2], n, p=[0.3, 0.4, 0.3])
    floor_number = np.random.randint(1, 20, n)
    total_floors = np.random.randint(3, 25, n)
    parking = np.random.choice([0, 1], n, p=[0.3, 0.7])
    furnished = np.random.choice([0, 1, 2], n, p=[0.4, 0.35, 0.25])
    
    # Location-based pricing
    loc_base = {'Mumbai': 25000, 'Bangalore': 18000, 'Delhi': 20000, 'Pune': 15000, 'Chennai': 14000}
    base_prices = np.array([loc_base[l] for l in location])
    
    # Complex price formula
    price = (
        area * base_prices * 0.8 +
        bedrooms * 500000 +
        np.array([{'Mumbai': 2000000, 'Bangalore': 1200000, 'Delhi': 1500000, 
                   'Pune': 800000, 'Chennai': 700000}[l] for l in location]) +
        -2000 * age ** 1.2 +
        floors * 300000 +
        proximity_to_metro * 800000 +
        floor_number * 15000 +
        parking * 250000 +
        furnished * 300000 +
        0.5 * area * (proximity_to_metro + 1) * 100 +
        np.random.normal(0, 200000, n)
    )
    
    price = np.maximum(price, 1500000)
    
    return pd.DataFrame({
        'area_sqft': area, 'bedrooms': bedrooms, 'location': location,
        'age_years': age, 'floors': floors, 'proximity_to_metro': proximity_to_metro,
        'floor_number': floor_number, 'total_floors': total_floors,
        'parking': parking, 'furnished': furnished, 'price_rupees': price
    })

# Create dataset
df = create_indian_dataset(1000)
print("\n📊 DATASET CREATED SUCCESSFULLY!")
print(f"   Total Samples: {len(df):,}")
print(f"   Features: {len(df.columns)-1}")
print(f"\n📋 First 5 rows:")
print(df.head())

# ============================================
# 🔍 STEP 2: EXPLORATORY DATA ANALYSIS
# ============================================

print("\n🎨 GENERATING EDA VISUALIZATIONS...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Indian Real Estate - Data Analysis', fontsize=16, fontweight='bold')

# Price distribution
axes[0, 0].hist(df['price_rupees']/1000000, bins=30, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Price Distribution (₹ Crores)')
axes[0, 0].set_xlabel('Price (₹ Crores)')
axes[0, 0].set_ylabel('Frequency')

# Area vs Price
axes[0, 1].scatter(df['area_sqft'], df['price_rupees']/1000000, alpha=0.4, c='green', s=20)
axes[0, 1].set_title('Area vs Price')
axes[0, 1].set_xlabel('Area (sq ft)')
axes[0, 1].set_ylabel('Price (₹ Crores)')

# Location boxplot
df.boxplot(column='price_rupees', by='location', ax=axes[0, 2], grid=True)
axes[0, 2].set_title('Location Price Distribution')
axes[0, 2].set_xlabel('Location')
axes[0, 2].set_ylabel('Price (₹)')

# Age vs Price
axes[1, 0].scatter(df['age_years'], df['price_rupees']/1000000, alpha=0.4, c='red', s=20)
axes[1, 0].set_title('Age Depreciation Pattern')
axes[1, 0].set_xlabel('Age (years)')
axes[1, 0].set_ylabel('Price (₹ Crores)')

# Bedrooms analysis
df.groupby('bedrooms')['price_rupees'].mean().plot(kind='bar', ax=axes[1, 1], color='orange')
axes[1, 1].set_title('Bedrooms vs Average Price')
axes[1, 1].set_xlabel('Bedrooms')
axes[1, 1].set_ylabel('Avg Price (₹)')

# Correlation heatmap
numeric_cols = ['area_sqft', 'bedrooms', 'age_years', 'floors', 'proximity_to_metro', 
                'floor_number', 'total_floors', 'parking', 'furnished', 'price_rupees']
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=axes[1, 2])
axes[1, 2].set_title('Feature Correlation Matrix')

plt.tight_layout()
plt.savefig('eda_analysis.png', dpi=300)
plt.show()
print("✅ EDA plots saved as 'eda_analysis.png'")

# ============================================
# ⚙️ STEP 3: PREPROCESSING
# ============================================

print("\n⚙️  PREPROCESSING DATA...")

X = df.drop('price_rupees', axis=1)
y = df['price_rupees']

categorical_features = ['location']
numeric_features = ['area_sqft', 'bedrooms', 'age_years', 'floors', 
                    'proximity_to_metro', 'floor_number', 'total_floors', 
                    'parking', 'furnished']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"✅ Training set: {X_train.shape[0]:,} samples")
print(f"✅ Test set: {X_test.shape[0]:,} samples")

# ============================================
# 🤖 STEP 4: LINEAR REGRESSION
# ============================================

print("\n" + "="*70)
print("📈 MODEL 1: LINEAR REGRESSION")
print("="*70)

lr_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

lr_pipeline.fit(X_train, y_train)
y_pred_lr = lr_pipeline.predict(X_test)

mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)
mape_lr = mean_absolute_percentage_error(y_test, y_pred_lr) * 100

print(f"MAE : ₹{mae_lr:,.2f}")
print(f"RMSE: ₹{rmse_lr:,.2f}")
print(f"R²  : {r2_lr:.4f}")
print(f"MAPE: {mape_lr:.2f}%")

# ============================================
# 🌲 STEP 5: RANDOM FOREST
# ============================================

print("\n" + "="*70)
print("🌲 MODEL 2: RANDOM FOREST (WITH HYPERPARAMETER TUNING)")
print("="*70)

rf_preprocessor = ColumnTransformer([
    ('num', 'passthrough', numeric_features),
    ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
])

rf_pipeline = Pipeline([
    ('preprocessor', rf_preprocessor),
    ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
])

param_grid = {
    'regressor__n_estimators': [100, 200],
    'regressor__max_depth': [10, 20, None],
    'regressor__min_samples_split': [2, 5],
    'regressor__min_samples_leaf': [1, 2]
}

grid_search = GridSearchCV(rf_pipeline, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_
print(f"\n✅ Best Parameters: {grid_search.best_params_}")

y_pred_rf = best_rf.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)
mape_rf = mean_absolute_percentage_error(y_test, y_pred_rf) * 100

print(f"\nMAE : ₹{mae_rf:,.2f}")
print(f"RMSE: ₹{rmse_rf:,.2f}")
print(f"R²  : {r2_rf:.4f}")
print(f"MAPE: {mape_rf:.2f}%")

# ============================================
# 🏆 STEP 6: MODEL COMPARISON
# ============================================

print("\n" + "="*70)
print("🏆 MODEL COMPARISON")
print("="*70)

comparison = pd.DataFrame({
    'Metric': ['MAE (₹)', 'RMSE (₹)', 'R² Score', 'MAPE (%)'],
    'Linear Regression': [f'{mae_lr:,.0f}', f'{rmse_lr:,.0f}', f'{r2_lr:.4f}', f'{mape_lr:.2f}%'],
    'Random Forest': [f'{mae_rf:,.0f}', f'{rmse_rf:,.0f}', f'{r2_rf:.4f}', f'{mape_rf:.2f}%']
})
print(comparison.to_string(index=False))

if r2_rf > r2_lr:
    best_model = best_rf
    best_name = "Random Forest"
    improvement = ((r2_rf - r2_lr) / abs(r2_lr)) * 100
    print(f"\n🏆 WINNER: {best_name}")
    print(f"   R² Improvement: {improvement:.2f}%")
else:
    best_model = lr_pipeline
    best_name = "Linear Regression"

# ============================================
# 🧠 STEP 7: FEATURE IMPORTANCE
# ============================================

if best_name == "Random Forest":

    # Get feature importances
    importances = best_rf.named_steps['regressor'].feature_importances_

    # Get encoded location names
    encoder = best_rf.named_steps['preprocessor'].named_transformers_['cat']

    encoded_features = encoder.get_feature_names_out(categorical_features)

    # Combine all feature names
    feature_names = numeric_features + list(encoded_features)

    # Safety check
    min_len = min(len(feature_names), len(importances))

    feat_imp = pd.DataFrame({
        'Feature': feature_names[:min_len],
        'Importance': importances[:min_len] * 100
    })

    feat_imp = feat_imp.sort_values(
        by='Importance',
        ascending=False
    )

    print("\n🔑 TOP 10 IMPORTANT FEATURES:")
    print(feat_imp.head(10).to_string(index=False))

    # Plot
    plt.figure(figsize=(10, 6))

    plt.barh(
        feat_imp.head(10)['Feature'],
        feat_imp.head(10)['Importance']
    )

    plt.xlabel('Importance (%)')
    plt.title('Top 10 Feature Importance')

    plt.gca().invert_yaxis()

    plt.tight_layout()

    plt.savefig(
        'feature_importance.png',
        dpi=300
    )

    plt.show()

    print("\n✅ Feature importance plot saved as 'feature_importance.png'")
# ============================================
# 📊 STEP 8: PREDICTIONS VISUALIZATION
# ============================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')

# Linear Regression
axes[0].scatter(y_test/1000000, y_pred_lr/1000000, alpha=0.5, c='blue', s=20)
axes[0].plot([y.min()/1000000, y.max()/1000000], [y.min()/1000000, y.max()/1000000], 'r--', lw=2)
axes[0].set_xlabel('Actual Price (₹ Crores)')
axes[0].set_ylabel('Predicted Price (₹ Crores)')
axes[0].set_title(f'Linear Regression\nR² = {r2_lr:.4f}')
axes[0].grid(True, alpha=0.3)

# Random Forest
axes[1].scatter(y_test/1000000, y_pred_rf/1000000, alpha=0.5, c='green', s=20)
axes[1].plot([y.min()/1000000, y.max()/1000000], [y.min()/1000000, y.max()/1000000], 'r--', lw=2)
axes[1].set_xlabel('Actual Price (₹ Crores)')
axes[1].set_ylabel('Predicted Price (₹ Crores)')
axes[1].set_title(f'Random Forest\nR² = {r2_rf:.4f}')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('predictions_comparison.png', dpi=300)
plt.show()
print("✅ Prediction comparison saved as 'predictions_comparison.png'")

# ============================================
# 🏠 STEP 9: PREDICT NEW PROPERTIES
# ============================================

print("\n" + "="*70)
print("🏠 SAMPLE PROPERTY PREDICTIONS")
print("="*70)

test_properties = [
    {
        'area_sqft': 1200,
        'bedrooms': 2,
        'location': 'Mumbai',
        'age_years': 5,
        'floors': 1,
        'proximity_to_metro': 2,
        'floor_number': 8,
        'total_floors': 15,
        'parking': 1,
        'furnished': 2
    },

    {
        'area_sqft': 2500,
        'bedrooms': 4,
        'location': 'Bangalore',
        'age_years': 3,
        'floors': 2,
        'proximity_to_metro': 1,
        'floor_number': 1,
        'total_floors': 2,
        'parking': 1,
        'furnished': 1
    }
]
for i, prop in enumerate(test_properties, 1):
    input_df = pd.DataFrame([prop])
    price_lr = lr_pipeline.predict(input_df)[0]
    price_rf = best_rf.predict(input_df)[0]
    
    print(f"\n🏡 Property #{i}: {prop['bedrooms']}BHK, {prop['area_sqft']} sqft, {prop['location']}")
    print(f"   💰 Linear Regression: ₹{price_lr:,.2f} (₹{price_lr/1000000:.2f} Cr)")
    print(f"   💰 Random Forest:     ₹{price_rf:,.2f} (₹{price_rf/1000000:.2f} Cr)")

# ============================================
# 💾 STEP 10: SAVE MODELS
# ============================================

print("\n" + "="*70)
print("💾 SAVING TRAINED MODELS")
print("="*70)

joblib.dump(best_rf, 'best_house_price_model.pkl')
joblib.dump(lr_pipeline, 'linear_regression_model.pkl')
joblib.dump(preprocessor, 'preprocessor.pkl')

print("✅ Best model saved as 'best_house_price_model.pkl'")
print("✅ Linear Regression saved as 'linear_regression_model.pkl'")
print("✅ Preprocessor saved as 'preprocessor.pkl'")

# ============================================
# 🔄 STEP 11: LOAD & USE MODEL DEMO
# ============================================

print("\n" + "="*70)
print("🔄 MODEL LOADING DEMONSTRATION")
print("="*70)

loaded_model = joblib.load('best_house_price_model.pkl')

new_house = pd.DataFrame({
    'area_sqft': [2000], 'bedrooms': [3], 'location': ['Delhi'], 'age_years': [10],
    'floors': [1], 'proximity_to_metro': [1], 'floor_number': [5],
    'total_floors': [12], 'parking': [1], 'furnished': [1]
})

predicted = loaded_model.predict(new_house)[0]
print(f"🏠 New Property: 3BHK, 2000 sqft, Delhi, 10 years old")
print(f"💰 AI Estimated Price: ₹{predicted:,.2f} (₹{predicted/1000000:.2f} Crores)")

print("\n" + "="*70)
print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
print(f"🏆 Best Model: {best_name} with R² = {max(r2_lr, r2_rf):.4f}")
print("📁 All files saved in current directory")
print("="*70)