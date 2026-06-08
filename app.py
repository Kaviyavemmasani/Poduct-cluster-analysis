import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load
import os

st.set_page_config(
    page_title="Product Cluster Analytics Hub",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-title { font-size: 36px; font-weight: bold; color: #0F172A; margin-bottom: 5px; }
    .subtitle { font-size: 16px; color: #475569; margin-bottom: 25px; }
    .section-title { font-size: 22px; font-weight: bold; color: #1F2937; margin-top: 20px; margin-bottom: 10px; }
    .metric-container { background-color: #F8FAFC; padding: 20px; border-radius: 10px; border: 1px solid #E2E8F0; }
    h3 { color: #1E293B; font-weight: 600; }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_serialized_models():
    scaler_path = "product_scaler.joblib"
    model_path = "product_kmeans_model.joblib"
    if os.path.exists(scaler_path) and os.path.exists(model_path):
        return load(scaler_path), load(model_path), False
    return None, None, True

@st.cache_data
def load_inventory_dataset():
    data_path = "Final_Clustered_Inventory_Data.csv"
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    else:
        np.random.seed(42)
        records = 1500
        mock = pd.DataFrame({
            "ITEM CODE": [f"SKU-{i:05d}" for i in range(records)],
            "ITEM DESCRIPTION": np.random.choice(["CABERNET SAUVIGNON - 750ML", "IPA CRAFT BEER 6PK", "VODKA PREMIUM - 1.75L", "CHARDONNAY BOX - 3L"], records),
            "ITEM TYPE": np.random.choice(["WINE", "BEER", "LIQUOR"], records),
            "RETAIL SALES": np.random.exponential(scale=60, size=records),
            "WAREHOUSE SALES": np.random.exponential(scale=200, size=records),
            "RETAIL TRANSFERS": np.random.exponential(scale=30, size=records),
            "sales_ratio": np.random.uniform(0, 5, records),
            "total_sales": np.random.exponential(scale=300, size=records),
            "log_retail_sales": np.random.uniform(0, 8, records),
            "Final_Cluster": np.random.choice([0, 1, 2, 3], size=records, p=[0.70, 0.22, 0.06, 0.02])
        })
        return mock

scaler, model, is_fallback_active = load_serialized_models()
df_inventory = load_inventory_dataset()

st.sidebar.markdown("### Distribution Control Center")
st.sidebar.markdown("Use these filters to segment your historical sales and predict categories for new SKUs")

app_navigation = st.sidebar.radio(
    "Select Interface View:",
    ["Operational Dashboard", "Cluster Composition Explorer", "Real-Time SKU Tier Predictor"]
)

if is_fallback_active:
    st.sidebar.info("Running in demo mode with generated data framework Export files from your notebook to link live pipeline data")
else:
    st.sidebar.success("Linked directly to local persistent model files")

if app_navigation == "Operational Dashboard":
    st.markdown('<div class="main-title">Product Cluster Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Continuous analytical insight into supply-chain channels and product portfolio health</div>', unsafe_allow_html=True)
    st.write("---")
    
    st.markdown('<div class="section-title">Strategic Cluster Profiles Summary</div>', unsafe_allow_html=True)
    
    cluster_profiles = df_inventory.groupby("Final_Cluster").agg({
        "ITEM CODE": "count",
        "RETAIL SALES": "mean",
        "WAREHOUSE SALES": "mean",
        "total_sales": "mean",
        "sales_ratio": "mean"
    }).rename(columns={"ITEM CODE": "SKU Allocation Count"}).round(2)
    
    st.dataframe(cluster_profiles, use_container_width=True)
    
    st.markdown('<div class="section-title">Inventory Operations Matrix</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.info("High-Velocity Segments (High Mean Total Sales)\n\nStrategy: Core product focus Maintain safety stock levels to prevent stockouts\n\nLogistics: Place items in fast-pick zones near warehouse loading docks")
    with c2:
        st.warning("Low-Velocity / Long-Tail Segments (Low Sales Volume)\n\nStrategy: Consolidate procurement cadence Shift towards Just-In-Time stock control\n\nLogistics: Audit quarterly for obsolete inventory or potential markdowns")

elif app_navigation == "Cluster Composition Explorer":
    st.markdown('<div class="main-title">Statistical Distribution Workspace</div>', unsafe_allow_html=True)
    st.write("---")
    
    cluster_options = sorted(df_inventory["Final_Cluster"].unique())
    selected_segments = st.multiselect("Isolate Segments for Structural Evaluation:", cluster_options, default=cluster_options)
    
    working_subset = df_inventory[df_inventory["Final_Cluster"].isin(selected_segments)]
    
    if working_subset.empty:
        st.error("Select at least one cluster to generate analytical plots")
    else:
        vis_col1, vis_col2 = st.columns(2)
        
        with vis_col1:
            st.markdown("#### Log Sales Volumetric Density Relationship")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.scatterplot(
                data=working_subset,
                x="total_sales",
                y="sales_ratio",
                hue="Final_Cluster",
                palette="tab10",
                alpha=0.7,
                ax=ax
            )
            ax.set_xscale("log")
            ax.set_title("Log Total Unit Velocity vs. Sales Channel Ratio")
            st.pyplot(fig)
            
        with vis_col2:
            st.markdown("#### Portfolio Product Category Mix")
            if "ITEM TYPE" in working_subset.columns:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.countplot(data=working_subset, x="ITEM TYPE", hue="Final_Cluster", palette="muted", ax=ax)
                plt.xticks(rotation=45, ha="right")
                ax.set_title("SKU Class Mix Classified Within Tiers")
                st.pyplot(fig)
            else:
                st.info("Item Type descriptions are not found in the source array Check your merge execution steps")

        st.markdown("#### Granular SKU Data Asset Inspection")
        display_cols = [c for c in ["ITEM CODE", "ITEM DESCRIPTION", "ITEM TYPE", "RETAIL SALES", "WAREHOUSE SALES", "total_sales", "Final_Cluster"] if c in working_subset.columns]
        st.dataframe(working_subset[display_cols], use_container_width=True)

elif app_navigation == "Real-Time SKU Tier Predictor":
    st.markdown('<div class="main-title">Dynamic Product Classification Matrix</div>', unsafe_allow_html=True)
    st.write("Input sales metrics for new or unclassified product lines to get an instant cluster assignment from the saved pipeline model")
    st.write("---")
    
    if is_fallback_active:
        st.error("Live model files were not detected in the root directory Please generate them via your notebook script to enable active evaluation pipelines")
    else:
        st.markdown("### Enter Product Performance Metrics")
        
        form_col1, form_col2 = st.columns(2)
        with form_col1:
            input_retail = st.number_input("Projected Retail Sales Volume (Units):", min_value=0.0, value=25.0)
            input_warehouse = st.number_input("Projected Warehouse Sales Volume (Units):", min_value=0.0, value=150.0)
            input_transfers = st.number_input("Projected Retail Transfers (Units):", min_value=0.0, value=5.0)
        
        with form_col2:
            derived_ratio = input_retail / (input_warehouse + 1.0)
            derived_total = input_retail + input_warehouse + input_transfers
            derived_log_retail = np.log1p(input_retail)
            
            st.markdown("#### Engineered Pipeline Variables")
            st.write(f"Computed Sales Ratio: {derived_ratio:.4f}")
            st.write(f"Computed Total Sales: {derived_total:.2f}")
            st.write(f"Computed Log Retail Sales: {derived_log_retail:.4f}")
            
        if st.button("Run Pipeline Classification", type="primary"):
            raw_input_vector = np.array([[input_retail, input_warehouse, input_transfers, derived_ratio, derived_total, derived_log_retail]])
            transformed_vector = scaler.transform(raw_input_vector)
            assigned_cluster = model.predict(transformed_vector)[0]
            
            st.success(f"Model Evaluation Result: This item belongs to Cluster {assigned_cluster}")
            
            context_match = df_inventory[df_inventory["Final_Cluster"] == assigned_cluster]
            if not context_match.empty:
                st.markdown(f"Cluster Context: Items in this category typically average {context_match['total_sales'].mean():.1f} total unit movements per period")