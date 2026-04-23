import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import datetime

# Page Configuration
st.set_page_config(page_title="K-Means & Elbow Method", layout="wide")

st.title("📈 Finding the Optimal K: The Elbow Method")

# 1. Generate the same plausible dataset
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
    
    items = ["Soda Case", "Smartphone", "Bread", "Laptop", "Beer 12-pack", "Snacks", "Watch"]
    df['Item'] = [np.random.choice(items) for _ in range(200)]
    df['Date'] = [datetime.date(2026, 4, 18) + datetime.timedelta(days=np.random.randint(0,2)) for _ in range(200)]
    
    df['Units'] = df['Units'].clip(lower=1).round().astype(int)
    df['Price'] = df['Price'].clip(lower=0.5).round(2)
    return df

df = generate_data()
X = df[['Units', 'Price']]

# --- NEW SECTION: THE ELBOW METHOD ---
st.header("Step 1: The Elbow Analysis")
st.markdown("""
To find the best $k$, we run the algorithm multiple times and calculate the **Inertia** (the sum of squared distances to the nearest centroid). We look for the 'elbow' in the curve.
""")

# Calculate WCSS for k=1 to 10
wcss = []
k_range = range(1, 11)
for i in k_range:
    km = KMeans(n_clusters=i, random_state=42, n_init=10)
    km.fit(X)
    wcss.append(km.inertia_)

# Plot the Elbow Curve
fig_elbow, ax_elbow = plt.subplots(figsize=(10, 4))
ax_elbow.plot(k_range, wcss, marker='o', linestyle='--', color='#FF4B4B')
ax_elbow.set_title('The Elbow Method showing the optimal k')
ax_elbow.set_xlabel('Number of clusters (k)')
ax_elbow.set_ylabel('Inertia (WCSS)')
ax_elbow.set_xticks(k_range)
# Highlight the likely elbow (3)
ax_elbow.annotate('Likely Elbow', xy=(3, wcss[2]), xytext=(5, wcss[2]*1.5),
             arrowprops=dict(facecolor='black', shrink=0.05))

st.pyplot(fig_elbow)

st.info("**Observation:** Notice how the drop in Inertia is very sharp until $k=3$, and then it becomes much flatter. This suggests that 3 is the natural number of categories for this specific sales data.")

# --- STEP 2: CLUSTERING VISUALIZATION ---
st.divider()
st.header("Step 2: Interactive Clustering")

k_selected = st.slider("Based on the elbow above, select your K:", min_value=1, max_value=6, value=3)

kmeans = KMeans(n_clusters=k_selected, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

col1, col2 = st.columns([2, 1])

with col1:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#FF4B4B', '#1C83E1', '#00C781', '#FFBD45', '#7D35B0', '#A0A0A0']
    
    for i in range(k_selected):
        cluster_data = df[df['Cluster'] == i]
        ax.scatter(cluster_data['Units'], cluster_data['Price'], 
                   c=colors[i], label=f'Category {i+1}', s=50, edgecolors='black', alpha=0.7)
    
    centroids = kmeans.cluster_centers_
    ax.scatter(centroids[:, 0], centroids[:, 1], c='white', s=200, marker='X', 
               edgecolors='black', label='Centroids')
    
    ax.set_xlabel("Units Sold")
    ax.set_ylabel("Price ($)")
    ax.legend()
    st.pyplot(fig)

with col2:
    st.write(f"### Results for k={k_selected}")
    st.write(f"**Total Inertia:** {kmeans.inertia_:.2f}")
    st.write("The algorithm has converged on the centers marked with 'X'. Each dot is now assigned to the center it is closest to mathematically.")

# --- STEP 3: DATA TABLES ---
st.divider()
st.subheader("📋 Category Breakdown")
tabs = st.tabs([f"Category {i+1}" for i in range(k_selected)])

for i, tab in enumerate(tabs):
    with tab:
        cluster_df = df[df['Cluster'] == i].drop(columns=['Cluster'])
        st.write(f"Items in this group: **{len(cluster_df)}**")
        st.dataframe(cluster_df, use_container_width=True)
