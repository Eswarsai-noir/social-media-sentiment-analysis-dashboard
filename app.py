import streamlit as st
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt

# ----------------------------
# PATH SETUP
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, 'models/model.pkl')
vectorizer_path = os.path.join(BASE_DIR, 'models/vectorizer.pkl')
data_path = os.path.join(BASE_DIR, 'data/clean_data.csv')

# ----------------------------
# LOAD FILES
# ----------------------------
model = pickle.load(open(model_path, 'rb'))
vectorizer = pickle.load(open(vectorizer_path, 'rb'))
df = pd.read_csv(data_path)

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(page_title="Sentiment Dashboard", layout="wide")

st.title("📊 Social Media Sentiment Analysis Dashboard")

# ----------------------------
# SIDEBAR FILTER
# ----------------------------
st.sidebar.header("Filters")

sentiment_filter = st.sidebar.multiselect(
    "Select Sentiment",
    options=df['sentiment'].unique(),
    default=df['sentiment'].unique()
)

filtered_df = df[df['sentiment'].isin(sentiment_filter)]

# ----------------------------
# KPI METRICS
# ----------------------------
total = len(filtered_df)
positive = len(filtered_df[filtered_df['sentiment'] == 'positive'])
negative = len(filtered_df[filtered_df['sentiment'] == 'negative'])
neutral = len(filtered_df[filtered_df['sentiment'] == 'neutral'])

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Posts", total)
col2.metric("Positive", positive)
col3.metric("Negative", negative)
col4.metric("Neutral", neutral)

st.markdown("---")

# ----------------------------
# PREDICTION
# ----------------------------
st.subheader("🔍 Predict Sentiment")

user_input = st.text_input("Enter text")

if st.button("Analyze"):
    if user_input.strip():
        vec = vectorizer.transform([user_input])
        result = model.predict(vec)[0]
        st.success(f"Prediction: {result}")
    else:
        st.warning("Please enter text")

# ----------------------------
# CHARTS
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Bar Chart")
    st.bar_chart(filtered_df['sentiment'].value_counts())

with col2:
    st.subheader("Pie Chart")
    fig, ax = plt.subplots()
    filtered_df['sentiment'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax)
    ax.set_ylabel("")
    st.pyplot(fig)

# ----------------------------
# TABLE
# ----------------------------
st.subheader("Sample Data")
st.dataframe(filtered_df.head(20))