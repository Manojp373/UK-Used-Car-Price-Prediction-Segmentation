
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="UK Used Car Analytics",
    page_icon="🚗",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #E8E8E8 !important;
    color: #000000 !important;
}

.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp span {
    color: #000000;
}

h1 {
    text-align: center;
    color: #000000 !important;
    font-size: 36px;
    font-weight: 800;
}

.subtitle {
    text-align: center;
    color: #000000 !important;
    font-size: 17px;
    margin-bottom: 30px;
}

.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border-radius: 8px;
}

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #333333 !important;
    color: #FFFFFF !important;
    border-radius: 8px;
}

.stSelectbox svg {
    fill: #FFFFFF !important;
}

div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background-color: #333333 !important;
}

div[data-baseweb="option"] {
    background-color: #333333 !important;
    color: #FFFFFF !important;
}

div[data-baseweb="option"]:hover {
    background-color: #555555 !important;
}

.result-box {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #D0D0D0;
    margin-bottom: 15px;
    font-size: 18px;
}

.car-table {
    width: 100%;
    border-collapse: collapse;
    background-color: #FFFFFF !important;
    color: #000000 !important;
    border-radius: 8px;
    overflow: hidden;
}

.car-table th {
    background-color: #F2F2F2 !important;
    color: #000000 !important;
    padding: 12px;
    text-align: left;
    border: 1px solid #DDDDDD;
}

.car-table td {
    background-color: #FFFFFF !important;
    color: #000000 !important;
    padding: 12px;
    border: 1px solid #DDDDDD;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D0D0D0;
    border-radius: 10px;
    padding: 15px;
}

div[data-testid="stMetric"] * {
    color: #000000 !important;
}

div.stButton > button {
    background-color: #FFD700 !important;
    color: #000000 !important;
    border: 2px solid #D4AF37 !important;
    border-radius: 10px;
    height: 55px;
    width: 100%;
    font-size: 18px;
    font-weight: 800;
}

div.stButton > button:hover {
    background-color: #F5C400 !important;
    color: #000000 !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODELS AND DATA
# --------------------------------------------------

price_model = joblib.load("best_car_price_model.pkl")

kmeans_model = joblib.load("models/kmeans_model.pkl")

cluster_preprocessor = joblib.load(
    "models/clustering_preprocessor.pkl"
)

cluster_profiles = pd.read_csv(
    "cleaned_data/final_cluster_profiles.csv",
    index_col=0
)

# Readable names for the K-Means clusters.
# Keep numeric cluster IDs for internal profile lookup.
cluster_names = {
    0: "Older High-Mileage Cars",
    1: "Affordable Petrol Cars",
    2: "Fuel-Efficient Diesel Cars",
    3: "Premium Luxury Cars"
}

data = pd.read_csv(
    "cleaned_data/used_cars_cleaned.csv"
)

data["car_age"] = 2026 - data["year"]

# Load clustering visualisation data

kmeans_plot = pd.read_csv("models/kmeans_plot.csv")

hierarchical_plot = pd.read_csv(
    "models/hierarchical_plot.csv"
)

dbscan_plot = pd.read_csv("models/dbscan_plot.csv")


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.markdown(
    "<h1>UK Used Car Price Prediction & Segmentation</h1>",
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Predict the estimated price and discover the market segment of your car.</p>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# CAR INPUT SECTION
# --------------------------------------------------

st.header("Enter Car Details")

col1, col2 = st.columns(2)

with col1:

    brand = st.selectbox(
        "Brand",
        [
            "ford", "merc", "vw", "vauxhall",
            "bmw", "audi", "toyota", "skoda", "hyundi"
        ]
    )

    year = st.number_input(
        "Manufacturing Year",
        min_value=1970,
        max_value=2026,
        value=2018,
        step=1
    )

    mileage = st.number_input(
        "Mileage",
        min_value=0,
        value=30000,
        step=1000
    )

    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic", "Semi-Auto", "Other"]
    )


with col2:

    fuelType = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
    )

    tax = st.number_input(
        "Tax (£)",
        min_value=0,
        value=150,
        step=10
    )

    mpg = st.number_input(
        "MPG",
        min_value=0.0,
        value=50.0,
        step=1.0
    )

    engineSize = st.number_input(
        "Engine Size",
        min_value=0.1,
        max_value=7.0,
        value=1.5,
        step=0.1
    )


# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

st.markdown("")

predict_button = st.button(
    "Predict Car Price and Segment",
    use_container_width=True
)


# --------------------------------------------------
# PREDICTION LOGIC
# --------------------------------------------------

if predict_button:

    car_age = 2026 - year

    input_data = pd.DataFrame([{
        "brand": brand,
        "car_age": car_age,
        "mileage": mileage,
        "transmission": transmission,
        "fuelType": fuelType,
        "tax": tax,
        "mpg": mpg,
        "engineSize": engineSize
    }])

    # Price prediction using XGBoost pipeline
    predicted_price = price_model.predict(input_data)[0]

    # K-Means cluster prediction
    cluster_input = cluster_preprocessor.transform(input_data)

    predicted_cluster = int(
        kmeans_model.predict(cluster_input)[0]
    )

    # Calculate distance from each cluster centre
    cluster_distances = kmeans_model.transform(
        cluster_input
    )[0]

    # Save prediction results
    st.session_state["input_data"] = input_data

    st.session_state["predicted_price"] = predicted_price

    st.session_state["predicted_cluster"] = predicted_cluster

    st.session_state["cluster_distances"] = cluster_distances


# --------------------------------------------------
# DISPLAY PREDICTION RESULTS
# --------------------------------------------------

if "predicted_cluster" in st.session_state:

    input_data = st.session_state["input_data"]

    predicted_price = st.session_state["predicted_price"]

    predicted_cluster = st.session_state["predicted_cluster"]
    predicted_segment = cluster_names.get(
        predicted_cluster, "Unclassified Car Segment"
    )

    cluster_distances = st.session_state["cluster_distances"]

    # ----------------------------------------------
    # CAR DETAILS
    # ----------------------------------------------

    st.subheader("Car Details")

    st.markdown(
        input_data.to_html(
            index=False,
            classes="car-table",
            border=0
        ),
        unsafe_allow_html=True
    )

    # ----------------------------------------------
    # PREDICTED PRICE
    # ----------------------------------------------

    st.subheader("Predicted Car Price")

    st.markdown(
        f"""
        <div class="result-box">
            £{predicted_price:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

    # ----------------------------------------------
    # PREDICTED SEGMENT
    # ----------------------------------------------

    st.subheader("Predicted Car Segment")

    st.markdown(
        f"""
        <div class="result-box">
            {predicted_segment}
        </div>
        """,
        unsafe_allow_html=True
    )

    # ----------------------------------------------
    # SEGMENT PROFILE
    # ----------------------------------------------

    st.subheader("Segment Profile")

    profile = cluster_profiles.loc[predicted_cluster]

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Average Price",
            f"£{profile['average_price']:,.2f}"
        )

    with metric2:
        st.metric(
            "Average Car Age",
            f"{profile['average_age']:.1f} years"
        )

    with metric3:
        st.metric(
            "Average Mileage",
            f"{profile['average_mileage']:,.0f}"
        )

    # ----------------------------------------------
    # DOMINANT SEGMENT DETAILS
    # ----------------------------------------------

    st.write(
        f"**Dominant Brand:** {profile['common_brand']}"
    )

    st.write(
        f"**Common Fuel Type:** {profile['common_fuel']}"
    )

    st.write(
        f"**Common Transmission:** {profile['common_transmission']}"
    )

    # ----------------------------------------------
    # CLUSTER DEBUG INFORMATION
    # ----------------------------------------------

    with st.expander("View K-Means Prediction Details"):

        st.write("Input car details:")
        st.dataframe(input_data, use_container_width=True)

        st.write(
            f"**Predicted segment:** {predicted_segment}"
        )

        distance_df = pd.DataFrame({
            "Segment": [
                cluster_names.get(i, f"Unknown Segment {i}")
                for i in range(len(cluster_distances))
            ],
            "Distance": cluster_distances
        })

        distance_df = distance_df.sort_values(
            by="Distance",
            ascending=True
        )

        st.write("Distance from each cluster centre:")

        st.dataframe(
            distance_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "K-Means assigns the car to the cluster with the smallest distance."
        )

    # ----------------------------------------------
    # CLUSTERING VISUALISATION
    # ----------------------------------------------

    st.subheader("Clustering Algorithm Comparison")

    algorithm = st.selectbox(
        "Select Clustering Algorithm",
        ["K-Means", "Hierarchical", "DBSCAN"],
        key="clustering_algorithm"
    )

    if algorithm == "K-Means":

        plot_data = kmeans_plot

    elif algorithm == "Hierarchical":

        plot_data = hierarchical_plot

    else:

        plot_data = dbscan_plot

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=plot_data,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="viridis",
        s=35,
        alpha=0.7,
        ax=ax
    )

    ax.set_title(
        f"{algorithm} Clustering Visualisation",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Principal Component 1")

    ax.set_ylabel("Principal Component 2")

    ax.legend(title="Cluster")

    st.pyplot(fig)

    plt.close(fig)
