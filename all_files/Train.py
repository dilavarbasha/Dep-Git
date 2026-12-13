#!/usr/bin/env python
# coding: utf-8

# In[1]:


import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Load dataset
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# 2. Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 3. Save the trained model and target names
joblib.dump(
    {"model": model, "target_names": data.target_names}, "iris_model.pkl"
)
print("Model trained and saved as iris_model.pkl")

