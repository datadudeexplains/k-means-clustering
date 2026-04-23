import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import datetime

# Page Configuration
st.set_page_config(page_title="K-Means Sales Visualization", layout="wide")

st.title("🛍️ Weekend Sales Clustering: K-Means Visualization")
st.markdown("""
### Understanding the Scenario
This app simulates **200 sales transactions** over a weekend. We are looking at two specific dimensions:
1. **Units Sold**: How many of an item were bought in one go?
2. **Unit Price**: How much did a single item cost?

K-Means helps us identify "customer profiles," such as those buying bulk cheap items vs. luxury single items.
""")

# 1. Generate Plausible Dataset
@st.cache_data
def generate_data():
    np.random.seed(42)
    # Cluster 1: Party supplies (High units, low price)
    c1 = np.random.multivariate_normal([15, 5], [[5, 0], [0, 2]], 70)
    # Cluster 2: Electronics/Gifts (Low units, high price)
    c2 = np.random.multivariate_normal([2, 80], [[1, 0], [0, 100]], 60)
    # Cluster 3: Standard Grocery (Mid units, mid price)
    c3 = np.random.multivariate_normal([6, 25], [[2, 0], [0, 10]], 70)
    
    data = np.vstack([c1, c2, c3])
    df = pd.DataFrame(data, columns=['Units', 'Price'])
    
    # Add synthetic metadata
    items = ["Soda Case", "Smartphone", "Bread", "Laptop", "Beer 12-pack", "Snacks", "Watch"]
    df['Item'] = [np.random.choice(items) for _ in range(200)]
    df['Date'] = [datetime.date(2026, 4, 18) + datetime.timedelta(days=np.random.randint(0,2)) for _ in range(200)]
    
    # Clip values to ensure they are positive
    df['Units'] = df['Units'].clip(lower=1).round().astype(int)
    df['Price'] = df['Price'].clip(lower=0.5).round(2)
    
    return df

df = generate_data()

# 2. Sidebar Controls
st.sidebar.header("Model Parameters")
k_value = st.sidebar.slider("Select value for K (Clusters)", min_value=2, max_value=6, value=2)

# 3. K-Means Logic
X = df[['Units', 'Price']]
kmeans = KMeans(n_clusters=k_value, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# 4. Visualization
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Visualizing the Clusters")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#FF4B4B', '#1C83E1', '#00C781', '#FFBD45', '#7D35B0', '#A0A0A0']
    
    for i in range(k_value):
        cluster_data = df[df['Cluster'] == i]
        ax.scatter(cluster_data['Units'], cluster_data['Price'], 
                   c=colors[i], label=f'Category {i+1}', s=50, edgecolors='black', alpha=0.7)
    
    # Plot centroids
    centroids = kmeans.cluster_centers_
    ax.scatter(centroids[:, 0], centroids[:, 1], c='white', s=200, marker='X', 
               edgecolors='black', label='Centroids')
    
    ax.set_xlabel("Units Sold")
    ax.set_ylabel("Price ($)")
    ax.legend()
    st.pyplot(fig)

with col2:
    st.subheader("Mathematical Concept")
    st.info(f"""
    **Distance Metric:** Euclidean Distance.
    
    The algorithm calculates the distance between each point and the center (X) of the category.
    
    **Current K = {k_value}**
    The data is partitioned into {k_value} Voronoi cells based on the nearest mean.
    """)

# 5. Tabular Data Display
st.divider()
st.subheader("📋 Category Breakdown")

tabs = st.tabs([f"Category {i+1}" for i in range(k_value)])

for i, tab in enumerate(tabs):
    with tab:
        cluster_df = df[df['Cluster'] == i].drop(columns=['Cluster'])
        st.write(f"Showing **{len(cluster_df)}** items in this group.")
        st.dataframe(cluster_df, use_container_width=True)
        
        # Summary stats for the category
        avg_p = cluster_df['Price'].mean()
        avg_u = cluster_df['Units'].mean()
        st.write(f"**Average Price:** ${avg_p:.2f} | **Average Units per Sale:** {avg_u:.1f}")
