"""
Flipkart Customer Segmentation App
====================================
Run with:  streamlit run app.py

Pipeline:
1. Upload Dataset
2. Data Preprocessing
3. Train / Segment Customers (K-Means)
4. Dashboard Overview
5. Customer Segmentation
6. Cluster Analysis
7. Customer Insights
8. PCA Cluster Visualization
9. Business Recommendations
10. Download Results
"""

import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Flipkart Customer Segmentation",
    page_icon="🛒",
    layout="wide",
)

# Columns the model absolutely needs to run K-Means
REQUIRED_COLUMNS = ["customer id", "annual spending", "orderscount"]

# Optional demographic / behavioural columns used only if present
OPTIONAL_COLUMNS = {
    "age": ["age"],
    "gender": ["gender"],
    "state": ["state"],
    "payment_method": ["payment method", "payment_method", "paymentmethod"],
    "preferred_category": ["preferred category", "preferred_category", "category"],
}

SEGMENT_NAMES_4 = ["High Value", "Regular", "Budget", "Inactive"]

RECOMMENDATIONS = {
    "High Value": "🏆 Premium Offers — early access to sales, premium membership perks, personal shopping assistance, exclusive products.",
    "Regular": "💳 Loyalty Program — reward points, tiered loyalty benefits, cross-sell bundles to nudge them toward High Value.",
    "Budget": "🎟️ Coupons & Discounts — targeted coupons, flash-sale alerts, free-shipping thresholds to increase basket size.",
    "Inactive": "📧 Win-back Campaign — re-engagement emails, steep first-order-back discounts, personalized product reminders.",
}

# ----------------------------------------------------------------------
# SESSION STATE INIT
# ----------------------------------------------------------------------
for key, default in {
    "raw_df": None,
    "clean_df": None,
    "scaled_features": None,
    "feature_cols": None,
    "scaler": None,
    "clustered_df": None,
    "kmeans_model": None,
    "silhouette": None,
    "k_used": None,
    "available_optional": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def find_optional_columns(df):
    """Detect which optional demographic columns exist in the uploaded data (case-insensitive)."""
    lower_map = {c.lower().strip(): c for c in df.columns}
    found = {}
    for canonical, aliases in OPTIONAL_COLUMNS.items():
        for alias in aliases:
            if alias in lower_map:
                found[canonical] = lower_map[alias]
                break
    return found


# ----------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------
st.sidebar.title("🛒 Flipkart Segmentation")
page = st.sidebar.radio(
    "Navigate",
    [
        "📂 Upload CSV",
        "⚙️ Preprocessing",
        "🤖 Train Model",
        "📊 Dashboard",
        "👥 Segments",
        "📈 Cluster Analysis",
        "🧠 PCA Visualization",
        "🧬 Customer Insights",
        "💼 Business Recommendations",
        "⬇️ Download Results",
    ],
)

st.sidebar.markdown("---")
if st.session_state.clustered_df is not None:
    st.sidebar.success(f"✅ Model trained (K={st.session_state.k_used})")
else:
    st.sidebar.info("Upload data and train the model to unlock all pages.")

# ========================================================================
# 1. UPLOAD DATASET
# ========================================================================
if page == "📂 Upload CSV":
    st.title("1️⃣ Upload Dataset")

    uploaded = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])

    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)
            df.columns = [c.strip().lower() for c in df.columns]
            st.session_state.raw_df = df
            st.success(f"Loaded **{uploaded.name}** successfully.")
        except Exception as e:
            st.error(f"Could not read file: {e}")

    if st.session_state.raw_df is not None:
        df = st.session_state.raw_df

        st.subheader("Dataset Information")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", f"{df.shape[0]:,}")
        c2.metric("Columns", df.shape[1])
        c3.metric("Memory", f"{df.memory_usage(deep=True).sum()/1024**2:.2f} MB")

        st.subheader("Preview (First 5 Rows)")
        st.dataframe(df.head(5), use_container_width=True)

        st.subheader("Column Data Types")
        st.dataframe(df.dtypes.astype(str).rename("dtype"), use_container_width=True)

        st.subheader("Validate Required Columns")
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            st.error(f"❌ Missing required columns: {missing}. "
                     f"Required: {REQUIRED_COLUMNS}")
        else:
            st.success(f"✅ All required columns present: {REQUIRED_COLUMNS}")
            found_optional = find_optional_columns(df)
            st.session_state.available_optional = found_optional
            if found_optional:
                st.info(f"Bonus columns detected and will power Customer Insights: "
                        f"{list(found_optional.keys())}")
            else:
                st.warning("No demographic columns (age/gender/state/payment/category) found — "
                           "the Customer Insights page will be limited.")
    else:
        st.info("⬆️ Upload a file to get started.")

# ========================================================================
# 2. DATA PREPROCESSING
# ========================================================================
elif page == "⚙️ Preprocessing":
    st.title("2️⃣ Data Preprocessing")

    if st.session_state.raw_df is None:
        st.warning("Please upload a dataset first.")
    else:
        df = st.session_state.raw_df.copy()
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]

        if missing_cols:
            st.error(f"Cannot preprocess — missing columns: {missing_cols}")
        else:
            st.subheader("Missing Values")
            miss = df.isna().sum()
            miss_df = pd.DataFrame({"column": miss.index, "missing_count": miss.values})
            miss_df["missing_%"] = (miss_df["missing_count"] / len(df) * 100).round(2)
            st.dataframe(miss_df, use_container_width=True)

            strategy = st.radio(
                "Missing value strategy",
                ["Drop rows with any missing required value", "Fill numeric with median"],
                horizontal=True,
            )

            st.subheader("Duplicate Records")
            dup_count = df.duplicated().sum()
            dup_id_count = df.duplicated(subset=["customer id"]).sum() if "customer id" in df.columns else 0
            c1, c2 = st.columns(2)
            c1.metric("Full duplicate rows", int(dup_count))
            c2.metric("Duplicate customer IDs", int(dup_id_count))

            if st.button("🧹 Run Cleaning", type="primary"):
                clean = df.copy()

                # missing values
                if strategy.startswith("Drop"):
                    clean = clean.dropna(subset=REQUIRED_COLUMNS)
                else:
                    for col in REQUIRED_COLUMNS[1:]:
                        clean[col] = clean[col].fillna(clean[col].median())

                # duplicates
                clean = clean.drop_duplicates()
                if "customer id" in clean.columns:
                    clean = clean.drop_duplicates(subset=["customer id"], keep="first")

                # coerce numeric types, drop invalid rows
                for col in ["annual spending", "orderscount"]:
                    clean[col] = pd.to_numeric(clean[col], errors="coerce")
                clean = clean.dropna(subset=["annual spending", "orderscount"])

                # remove negative / nonsensical values
                clean = clean[(clean["annual spending"] >= 0) & (clean["orderscount"] >= 0)]

                # feature engineering: avg order value
                clean["avg order value"] = np.where(
                    clean["orderscount"] > 0,
                    clean["annual spending"] / clean["orderscount"],
                    0,
                )

                st.session_state.clean_df = clean.reset_index(drop=True)
                st.success("Cleaning complete!")

            if st.session_state.clean_df is not None:
                clean = st.session_state.clean_df
                st.subheader("Data Cleaning Status")
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows before", f"{len(df):,}")
                c2.metric("Rows after", f"{len(clean):,}")
                c3.metric("Rows removed", f"{len(df) - len(clean):,}")

                st.subheader("Encoding & Scaling Preview")
                feature_cols = ["annual spending", "orderscount", "avg order value"]
                scaler = StandardScaler()
                scaled = scaler.fit_transform(clean[feature_cols])
                st.session_state.scaler = scaler
                st.session_state.feature_cols = feature_cols
                st.session_state.scaled_features = scaled

                scaled_preview = pd.DataFrame(scaled, columns=[f"{c}_scaled" for c in feature_cols]).head(5)
                st.dataframe(scaled_preview, use_container_width=True)

                st.subheader("Preprocessing Summary")
                st.write(f"- Features used for clustering: **{feature_cols}**")
                st.write(f"- Scaling method: **StandardScaler** (zero mean, unit variance)")
                st.write(f"- Final clean dataset: **{len(clean):,} rows**")

# ========================================================================
# 3. TRAIN / SEGMENT CUSTOMERS
# ========================================================================
elif page == "🤖 Train Model":
    st.title("3️⃣ Train / Segment Customers")

    if st.session_state.clean_df is None or st.session_state.scaled_features is None:
        st.warning("Please complete Preprocessing first.")
    else:
        clean = st.session_state.clean_df
        scaled = st.session_state.scaled_features

        st.subheader("Elbow Method (Optional)")
        if st.checkbox("Compute elbow curve (K=2 to 10)"):
            inertias = []
            k_range = range(2, 11)
            with st.spinner("Computing inertia for each K..."):
                for k in k_range:
                    km = KMeans(n_clusters=k, random_state=42, n_init=10)
                    km.fit(scaled)
                    inertias.append(km.inertia_)
            fig = px.line(x=list(k_range), y=inertias, markers=True,
                          labels={"x": "Number of Clusters (K)", "y": "Inertia"},
                          title="Elbow Method")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Select Number of Clusters (K)")
        k = st.slider("K", min_value=2, max_value=8, value=4)

        if st.button("🚀 Run K-Means", type="primary"):
            with st.spinner("Training K-Means model..."):
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(scaled)
                sil = silhouette_score(scaled, labels)

                result = clean.copy()
                result["cluster"] = labels

                # rank clusters by mean annual spending descending
                cluster_rank = (
                    result.groupby("cluster")["annual spending"]
                    .mean()
                    .sort_values(ascending=False)
                    .index.tolist()
                )
                if k == 4:
                    name_map = {c: SEGMENT_NAMES_4[i] for i, c in enumerate(cluster_rank)}
                else:
                    name_map = {c: f"Segment {i+1}" for i, c in enumerate(cluster_rank)}
                result["segment"] = result["cluster"].map(name_map)

                st.session_state.clustered_df = result
                st.session_state.kmeans_model = kmeans
                st.session_state.silhouette = sil
                st.session_state.k_used = k

            st.success("Model trained!")

        if st.session_state.clustered_df is not None:
            st.subheader("Silhouette Score")
            sil = st.session_state.silhouette
            st.metric("Silhouette Score", f"{sil:.3f}",
                      help="Ranges -1 to 1. Higher = better-separated clusters.")
            if sil > 0.5:
                st.success("Strong cluster structure.")
            elif sil > 0.25:
                st.info("Reasonable cluster structure.")
            else:
                st.warning("Weak cluster structure — try a different K.")

            st.subheader("Cluster Assignment")
            st.dataframe(
                st.session_state.clustered_df[["customer id", "annual spending", "orderscount",
                                                "avg order value", "segment"]].head(10),
                use_container_width=True,
            )

# ========================================================================
# 4. DASHBOARD OVERVIEW
# ========================================================================
elif page == "📊 Dashboard":
    st.title("4️⃣ Dashboard Overview")

    if st.session_state.clustered_df is None:
        st.warning("Please train the model first.")
    else:
        df = st.session_state.clustered_df
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Customers", f"{len(df):,}")
        c2.metric("Total Revenue", f"₹{df['annual spending'].sum():,.0f}")
        c3.metric("Avg Order Value", f"₹{df['avg order value'].mean():,.2f}")
        c4.metric("Avg Purchase Frequency", f"{df['orderscount'].mean():.2f} orders")
        c5.metric("Total Segments", df["segment"].nunique())

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                px.histogram(df, x="annual spending", nbins=40, title="Annual Spending Distribution"),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                px.histogram(df, x="orderscount", nbins=30, title="Order Count Distribution"),
                use_container_width=True,
            )

# ========================================================================
# 5. CUSTOMER SEGMENTATION
# ========================================================================
elif page == "👥 Segments":
    st.title("5️⃣ Customer Segmentation")

    if st.session_state.clustered_df is None:
        st.warning("Please train the model first.")
    else:
        df = st.session_state.clustered_df
        st.subheader("Segment Distribution")

        seg_counts = df["segment"].value_counts().reset_index()
        seg_counts.columns = ["segment", "count"]
        seg_counts["percent"] = (seg_counts["count"] / len(df) * 100).round(1)

        col1, col2 = st.columns([1, 1])
        with col1:
            st.plotly_chart(
                px.pie(seg_counts, names="segment", values="count", title="Segment Share", hole=0.4),
                use_container_width=True,
            )
        with col2:
            st.dataframe(seg_counts, use_container_width=True)

        st.subheader("Segment Detail Cards")
        cols = st.columns(len(seg_counts))
        for i, row in seg_counts.iterrows():
            seg_df = df[df["segment"] == row["segment"]]
            with cols[i]:
                st.markdown(f"**{row['segment']}**")
                st.metric("Customers", f"{int(row['count']):,}")
                st.metric("Avg Spend", f"₹{seg_df['annual spending'].mean():,.0f}")
                st.metric("Avg Orders", f"{seg_df['orderscount'].mean():.1f}")

# ========================================================================
# 6. CLUSTER ANALYSIS
# ========================================================================
elif page == "📈 Cluster Analysis":
    st.title("6️⃣ Cluster Analysis")

    if st.session_state.clustered_df is None:
        st.warning("Please train the model first.")
    else:
        df = st.session_state.clustered_df
        total_revenue = df["annual spending"].sum()

        agg = df.groupby("segment").agg(
            avg_spending=("annual spending", "mean"),
            avg_orders=("orderscount", "mean"),
            avg_order_value=("avg order value", "mean"),
            customers=("customer id", "count"),
            revenue=("annual spending", "sum"),
        ).reset_index()
        agg["revenue_contribution_%"] = (agg["revenue"] / total_revenue * 100).round(2)
        agg = agg.sort_values("avg_spending", ascending=False)

        st.dataframe(agg.round(2), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                px.bar(agg, x="segment", y="avg_spending", title="Avg Spending by Segment", color="segment"),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                px.bar(agg, x="segment", y="revenue_contribution_%", title="Revenue Contribution % by Segment", color="segment"),
                use_container_width=True,
            )

        st.plotly_chart(
            px.bar(agg, x="segment", y="avg_orders", title="Avg Purchase Frequency (Orders) by Segment", color="segment"),
            use_container_width=True,
        )

# ========================================================================
# 7. PCA VISUALIZATION
# ========================================================================
elif page == "🧠 PCA Visualization":
    st.title("8️⃣ PCA Cluster Visualization")

    if st.session_state.clustered_df is None:
        st.warning("Please train the model first.")
    else:
        df = st.session_state.clustered_df
        scaled = st.session_state.scaled_features

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(scaled)
        plot_df = df.copy()
        plot_df["PC1"] = coords[:, 0]
        plot_df["PC2"] = coords[:, 1]

        st.subheader("2D Scatter Plot")
        fig = px.scatter(
            plot_df, x="PC1", y="PC2", color="segment",
            hover_data=["customer id", "annual spending", "orderscount"],
            title=f"PCA Projection (explained variance: {pca.explained_variance_ratio_.sum()*100:.1f}%)",
            opacity=0.6,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Cluster Separation")
        st.write(f"- PC1 explains **{pca.explained_variance_ratio_[0]*100:.1f}%** of variance")
        st.write(f"- PC2 explains **{pca.explained_variance_ratio_[1]*100:.1f}%** of variance")
        st.write(f"- Silhouette Score: **{st.session_state.silhouette:.3f}**")

# ========================================================================
# CUSTOMER INSIGHTS (demographic — only if columns available)
# ========================================================================
elif page == "🧬 Customer Insights":
    st.title("7️⃣ Customer Insights")

    if st.session_state.clustered_df is None:
        st.warning("Please train the model first.")
    else:
        df = st.session_state.clustered_df
        available = st.session_state.available_optional

        if not available:
            st.warning(
                "⚠️ This dataset only contains **customer id, annual spending, orderscount**. "
                "Demographic columns (age, gender, state, payment method, preferred category) "
                "are not present, so this section can't be populated. "
                "Upload a richer dataset with those columns to unlock these insights."
            )
        else:
            if "age" in available:
                st.subheader("Age Distribution")
                st.plotly_chart(px.histogram(df, x=available["age"], nbins=20), use_container_width=True)
            if "gender" in available:
                st.subheader("Gender Distribution")
                st.plotly_chart(px.pie(df, names=available["gender"]), use_container_width=True)
            if "state" in available:
                st.subheader("State-wise Customers")
                state_counts = df[available["state"]].value_counts().reset_index()
                state_counts.columns = ["state", "count"]
                st.plotly_chart(px.bar(state_counts, x="state", y="count"), use_container_width=True)
            if "payment_method" in available:
                st.subheader("Payment Method")
                st.plotly_chart(px.pie(df, names=available["payment_method"]), use_container_width=True)
            if "preferred_category" in available:
                st.subheader("Preferred Category")
                cat_counts = df[available["preferred_category"]].value_counts().reset_index()
                cat_counts.columns = ["category", "count"]
                st.plotly_chart(px.bar(cat_counts, x="category", y="count"), use_container_width=True)

# ========================================================================
# 9. BUSINESS RECOMMENDATIONS
# ========================================================================
elif page == "💼 Business Recommendations":
    st.title("9️⃣ Business Recommendations")

    if st.session_state.clustered_df is None:
        st.warning("Please train the model first.")
    else:
        df = st.session_state.clustered_df
        segments = df["segment"].unique().tolist()

        for seg in segments:
            seg_df = df[df["segment"] == seg]
            with st.container(border=True):
                st.subheader(seg)
                c1, c2, c3 = st.columns(3)
                c1.metric("Customers", f"{len(seg_df):,}")
                c2.metric("Avg Spend", f"₹{seg_df['annual spending'].mean():,.0f}")
                c3.metric("Avg Orders", f"{seg_df['orderscount'].mean():.1f}")
                rec = RECOMMENDATIONS.get(seg, "🎯 Tailor engagement based on this segment's behavior profile.")
                st.write(rec)

# ========================================================================
# 10. DOWNLOAD RESULTS
# ========================================================================
elif page == "⬇️ Download Results":
    st.title("🔟 Download Results")

    if st.session_state.clustered_df is None:
        st.warning("Please train the model first.")
    else:
        df = st.session_state.clustered_df

        st.subheader("Download Segmented CSV")
        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇️ Download Segmented Customers (CSV)",
            data=csv_buf.getvalue(),
            file_name="flipkart_segmented_customers.csv",
            mime="text/csv",
        )

        st.subheader("Download Dashboard Report")
        agg = df.groupby("segment").agg(
            customers=("customer id", "count"),
            avg_spending=("annual spending", "mean"),
            avg_orders=("orderscount", "mean"),
            revenue=("annual spending", "sum"),
        ).reset_index()
        report_buf = io.StringIO()
        report_buf.write("FLIPKART CUSTOMER SEGMENTATION REPORT\n")
        report_buf.write("=" * 45 + "\n\n")
        report_buf.write(f"Total Customers: {len(df):,}\n")
        report_buf.write(f"Total Revenue: {df['annual spending'].sum():,.0f}\n")
        report_buf.write(f"Segments (K): {st.session_state.k_used}\n")
        report_buf.write(f"Silhouette Score: {st.session_state.silhouette:.3f}\n\n")
        report_buf.write("SEGMENT SUMMARY\n")
        report_buf.write(agg.to_string(index=False))
        st.download_button(
            "⬇️ Download Summary Report (TXT)",
            data=report_buf.getvalue(),
            file_name="dashboard_report.txt",
            mime="text/plain",
        )

        st.subheader("Download Charts")
        st.info("Use the camera icon on any Plotly chart (top-right of the chart) "
                "throughout the app to save it as a PNG.")

        st.subheader("Preview: Segmented Data")
        st.dataframe(df.head(20), use_container_width=True)
