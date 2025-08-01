import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os

# Load dataset
df = pd.read_csv('car_dataset.csv')

# Separate features and target
X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

# Define categorical and numerical columns
categorical_features = ['Car_Name', 'Fuel_Type', 'Seller_Type', 'Transmission']
numerical_features = [col for col in X.columns if col not in categorical_features]

# Preprocessing
categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first'))
])

numerical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='mean'))
])

preprocessor = ColumnTransformer([
    ('cat', categorical_transformer, categorical_features),
    ('num', numerical_transformer, numerical_features)
])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Train the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# Save model
os.makedirs('model', exist_ok=True)
with open('model/car_model.pkl', 'wb') as f:
    pickle.dump(pipeline, f)

print("✅ Model trained and saved to model/car_model.pkl")
