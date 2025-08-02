import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
data = {
 'weather': ['sunny', 'rainy', 'Overcast', 'sunny', 'rainy', 'sunny',
'Overcast', 'rainy', 'Sunny', 'rainy'],
 'Time of day': ['morning', 'morning', 'afternoon', 'afternoon', 'evening', 'morning', 'morning', 'afternoon', 'evening', 'morning'],
 'sleep quality': ['poor', 'good', 'poor', 'good', 'poor', 'good', 'poor', 'good', 'good', 'poor'],
 'mood': ['tired', 'fresh', 'tired', 'energetic', 'tired', 'fresh', 'tired', 'tired', 'energetic', 'tired'],
 'Buycoffee': ['yes', 'no', 'yes', 'no', 'yes', 'no', 'yes', 'yes', 'no', 'yes']
}
df = pd.DataFrame(data)
# Encode data
df_encoded = df.copy()
label_encoders = {}
for column in df.columns:
 le = LabelEncoder()
 df_encoded[column] = le.fit_transform(df[column])
 label_encoders[column] = le
X = df_encoded.drop('Buycoffee', axis=1)
y = df_encoded['Buycoffee']
model = DecisionTreeClassifier(criterion='entropy')
model.fit(X, y)
st.title("Buycoffee Prediction with ID3 Decision Tree")

# User input
st.sidebar.header("Input Weather Conditions")
def user_input():
 outlook = st.sidebar.selectbox("weather",
df['weather'].unique())
 temp = st.sidebar.selectbox("Time of day",
df['Time of day'].unique())
 humidity = st.sidebar.selectbox("sleep quality",
df['sleep quality'].unique())
 wind = st.sidebar.selectbox("mood", df['mood'].unique())
 return pd.DataFrame([[outlook,temp,humidity,wind]],
 columns=['weather', 'Time of day', 'sleep quality',
'mood'])
input_df = user_input()

# Encode input
input_encoded = input_df.copy()
for col in input_encoded.columns:
 input_encoded[col] =label_encoders[col].transform(input_encoded[col])
# Prediction
prediction = model.predict(input_encoded)[0]
prediction_label =label_encoders['Buycoffee'].inverse_transform([prediction])[0]
st.subheader("Prediction:")
st.success(f"The model predicts: {prediction_label}")
st.subheader("Input Values:")
st.write(input_df)
st.subheader("Training Data:")
st.dataframe(df)
