# --- Imports ---
import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

# --- Load Data ---
@st.cache_data
def load_data():
    df = pd.read_csv('online_retail.csv')
    df = df[df['CustomerID'].notnull()]
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    return df

df = load_data()

# --- Product Recommendation Logic ---
cust_prod_matrix = df.pivot_table(index='CustomerID', columns='Description',
                                  values='Quantity', aggfunc='sum', fill_value=0)
prod_cust_matrix = cust_prod_matrix.T
cos_sim_matrix = cosine_similarity(prod_cust_matrix)
product_similarity_df = pd.DataFrame(cos_sim_matrix,
                                     index=prod_cust_matrix.index,
                                     columns=prod_cust_matrix.index)

def get_similar_products(product_name, top_n=5):
    if product_name not in product_similarity_df.columns:
        return f"❌ Product '{product_name}' not found."
    similarities = product_similarity_df[product_name].drop(product_name)
    return similarities.sort_values(ascending=False).head(top_n)

# --- UI Module 1: Product Recommendation ---
st.title("🛒 Product Recommendation System")
product_list = sorted(df['Description'].dropna().unique().tolist())
product = st.selectbox("Select a product to get similar items:", product_list)

if st.button("Get Similar Products"):
    st.subheader("Top 5 Similar Products:")
    st.write(get_similar_products(product))

# --- UI Module 2: Customer Segmentation ---
st.markdown("---")
st.header("🧍 Customer Segmentation Predictor")

# Load model and scaler
kmeans_model = joblib.load('kmeans_model.pkl')
scaler_model = joblib.load('scaler.pkl')

# Inputs
recency = st.number_input("Recency (days since last purchase)", min_value=0)
frequency = st.number_input("Frequency (number of purchases)", min_value=0)
monetary = st.number_input("Monetary (total spend)", min_value=0.0, format="%.2f")

if st.button("Predict Customer Segment"):
    input_rfm = pd.DataFrame([[recency, frequency, monetary]],
                              columns=['Recency', 'Frequency', 'Monetary'])
    scaled_input = scaler_model.transform(input_rfm)
    cluster_label = kmeans_model.predict(scaled_input)[0]
    st.subheader("📊 Predicted Customer Segment:")
    st.write(f"🔹 Cluster {cluster_label}")
