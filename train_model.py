import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load cleaned data
df_cleaned = pd.read_csv("insurance.csv")

# One-hot encode categorical columns
categorical_cols = ['sex', 'smoker', 'region'] 
df_encoded = pd.get_dummies(df_cleaned, columns=categorical_cols, drop_first=True)

# Define target and features
X_train = df_encoded.drop('charges', axis=1)
y_train = df_encoded['charges']

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'model.pkl')


# Save feature columns
feature_columns = X_train.columns.tolist()
joblib.dump(feature_columns, 'feature_columns.pkl')

