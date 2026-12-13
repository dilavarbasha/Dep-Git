#!/usr/bin/env python
# coding: utf-8

# In[1]:


import joblib
import numpy as np
import streamlit as st

st.title("Iris Flower Species Predictor")
st.write("Adjust the sliders below to predict the flower species.")


# Load the trained model
@st.cache_resource
def load_model():
  return joblib.load("iris_model.pkl")


artifact = load_model()
model = artifact["model"]
target_names = artifact["target_names"]

# Input widgets
sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.3)
petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3)

# Predict button
if st.button("Predict"):
  features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
  prediction = model.predict(features)[0]
  probability = model.predict_proba(features).max()

  st.success(
      f"**Predicted Species:** {target_names[prediction].capitalize()}"
  )
  st.info(f"**Confidence:** {probability:.2%}")


# In[ ]:




