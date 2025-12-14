import streamlit as st
import pandas as pd
import datetime as dt
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.metrics import silhouette_score, silhouette_samples

# --- CONFIGURATION ---
st.set_page_config(page_title="Customer Intelligence", layout="wide")

# --- LOAD MODELS ---
@st.cache_resource
def load_model():
    # Load the Model and Scaler from disk
    try:
        with open('kmeans_model.pkl', 'rb') as file:
            model = pickle.load(file)
        with open('scaler.pkl', 'rb') as file:
            scaler = pickle.load(file)
        return model, scaler
    except FileNotFoundError:
        return None, None

# Load model into memory
model, scaler = load_model()

# Handle missing model files gracefully
if model is None or scaler is None:
    st.error("Error: Model files not found. Please run 'train_full_model.py' first to create 'scaler.pkl' and 'kmeans_model.pkl'.")
    st.stop()

# --- SIDEBAR & HEADER ---
st.title("📊Customer Intelligence Dashboard")
st.markdown("Upload a daily transaction CSV to generate customer segments and actionable marketing lists.")

# File Uploader
uploaded_file = st.file_uploader("Choose a CSV file (e.g., Online Retail II)", type="csv")

if uploaded_file is not None:
    # --- BLOCK 2: LOAD DATA ---
    try:
        df = pd.read_csv(uploaded_file, encoding='ISO-8859-1')
        st.success("File uploaded successfully!")
        
        with st.expander("Show Raw Data Preview"):
            st.dataframe(df.head())

        # --- BLOCK 3: CLEANING & RFM CALCULATION ---
        st.markdown("---")
        st.subheader("Step 1: Data Cleaning & RFM Calculation")

        # 1. Convert Date Column
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

        # 2. Filter Data (Remove Returns 'C' and Negative Quantities)
        df_clean = df[~df['Invoice'].str.contains('C', na=False)]
        df_clean = df_clean[df_clean['Quantity'] > 0]
        
        # 3. Create 'TotalSpend'
        df_clean['TotalSpend'] = df_clean['Quantity'] * df_clean['Price']

        # 4. Set Snapshot Date
        snapshot_date = df_clean['InvoiceDate'].max() + dt.timedelta(days=1)

        # 5. Calculate RFM
        rfm = df_clean.groupby('Customer ID').agg({
            'InvoiceDate': lambda x: (snapshot_date - x.max()).days, # Recency
            'Invoice': 'nunique',                                     # Frequency
            'TotalSpend': 'sum'                                       # Monetary
        }).reset_index()

        rfm.columns = ['Customer ID', 'Recency', 'Frequency', 'Monetary']

        st.write(f"Data Processed. Found {rfm.shape[0]} unique customers.")
        st.dataframe(rfm.head())

        # --- BLOCK 5: PREDICTION & VISUALIZATION ---
        st.markdown("---")
        st.subheader("Step 2: AI Segmentation Results")

        # 1. Safety Filter
        rfm = rfm[rfm['Monetary'] > 0]
        rfm = rfm[rfm['Frequency'] > 0]
        rfm = rfm[rfm['Recency'] > 0]

        # 2. Transform Data (Log Transform)
        rfm_log = rfm[['Recency', 'Frequency', 'Monetary']].apply(np.log1p)
        
        # 3. Scale Data (Using Loaded Scaler)
        try:
            rfm_scaled = scaler.transform(rfm_log)
        except ValueError as e:
            st.error(f"Data Mismatch Error: {e}")
            st.stop()

        # 4. Make Predictions
        rfm['Cluster'] = model.predict(rfm_scaled)

        # 5. Visualize Results
        st.write("### Cluster Overview")
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.scatterplot(
                data=rfm, 
                x='Frequency', 
                y='Monetary', 
                hue='Cluster', 
                palette='viridis',
                s=50, 
                ax=ax
            )
            plt.yscale('log') 
            plt.title("Segments: Frequency vs. Monetary Spend")
            st.pyplot(fig)

        with col2:
            st.write("### Cluster Statistics")
            avg_df = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean().round(2)
            st.dataframe(avg_df)

        # --- BLOCK 6: EVALUATION ---
        st.markdown("---")
        st.subheader("Step 3: Model Quality Evaluation")

        try:
            if rfm.shape[0] == 0:
                raise ValueError("No customers available for evaluation")

            n_labels = int(rfm['Cluster'].nunique())
            if n_labels < 2:
                st.warning(f"Silhouette score requires at least 2 clusters. Found {n_labels}.")
            else:
                # Sample for speed if dataset is large
                if len(rfm) > 5000:
                    rng = np.random.RandomState(42)
                    idx = rng.choice(len(rfm), size=5000, replace=False)
                    Xs = rfm_scaled[idx]
                    labs = rfm['Cluster'].values[idx]
                else:
                    Xs = rfm_scaled
                    labs = rfm['Cluster'].values
                
                score = silhouette_score(Xs, labs)
                st.metric("Silhouette Score (Cluster Separation)", f"{score:.3f}")

                if score > 0.5:
                    st.success("✅ Strong Separation: The customer groups are very distinct.")
                elif score > 0.25:
                    st.warning("⚠️ Moderate Separation: Some groups overlap, but patterns exist.")
                else:
                    st.error("❌ Weak Separation: The groups are very similar.")

        except Exception as e:
            st.info(f"Could not calculate silhouette score: {e}")

        # --- BLOCK 7: ACTIONABLE INSIGHTS (The Business Logic) ---
        st.markdown("---")
        st.subheader("Step 4: Take Action")
        st.markdown("Select a strategy to download the targeted customer list.")

        target_group = st.selectbox(
            "Select a Customer Segment to Target:",
            ["Select a Group...", 
             "At-Risk (High Value, Leaving)", 
             "VIP Champions (Big Spenders)", 
             "New/Recent Users"]
        )

        filtered_df = pd.DataFrame()
        
        # Logic based on your specific cluster stats (Cluster 0=VIP, 2=AtRisk, 3=New)
        if target_group == "VIP Champions (Big Spenders)":
            filtered_df = rfm[rfm['Cluster'] == 0]
            st.success(f"Found {len(filtered_df)} VIP Champions! Strategy: Offer Early Access to Sales.")
            
        elif target_group == "At-Risk (High Value, Leaving)":
            filtered_df = rfm[rfm['Cluster'] == 2]
            st.warning(f"Found {len(filtered_df)} At-Risk Customers! Strategy: Send 'We Miss You' Coupons.")
            
        elif target_group == "New/Recent Users":
            filtered_df = rfm[rfm['Cluster'] == 3]
            st.info(f"Found {len(filtered_df)} New Users! Strategy: Send 'Welcome Back' Nudge.")

        if not filtered_df.empty:
            st.write(f"### Preview of {target_group}")
            st.dataframe(filtered_df.head())
            
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label=f"Download {target_group} CSV",
                data=csv,
                file_name=f"{target_group.replace(' ', '_')}.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"An error occurred while processing the file: {e}")