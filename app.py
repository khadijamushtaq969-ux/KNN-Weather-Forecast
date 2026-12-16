
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report


# PAGE CONFIGURATION
st.set_page_config(
    page_title="Weather Forecast | KNN Analytics",
    page_icon="🌦️",
    layout="wide"
)


# CUSTOM CSS
st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FC;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(120deg, #102A43, #176B87);
        padding: 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #D9EDF5;
        font-size: 16px;
    }

    .metric-card {
        background: white;
        padding: 22px;
        border-radius: 15px;
        border: 1px solid #E3EAF2;
        box-shadow: 0 3px 12px rgba(20, 50, 80, 0.05);
        min-height: 125px;
    }

    .metric-label {
        color: #64748B;
        font-size: 14px;
        font-weight: 600;
    }

    .metric-value {
        color: #123B5D;
        font-size: 29px;
        font-weight: 750;
        margin-top: 10px;
    }

    .section-title {
        color: #163B5C;
        font-size: 23px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    .info-card {
        background: white;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #E3EAF2;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stSidebar"] {
        background-color: #EAF1F8;
    }

    .footer {
        text-align: center;
        color: #8291A5;
        padding: 25px 0 5px 0;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# LOAD DATA
@st.cache_data
def load_data():
    return pd.read_csv("weather_forecast_data.csv")


df = load_data()


# MODEL TRAINING
x = df[
    [
        'Temperature',
        'Humidity',
        'Wind_Speed',
        'Cloud_Cover',
        'Pressure'
    ]
]

y = df['Rain']

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


# FIND BEST K AND DISTANCE
k_values = range(1, 21)

distances = [
    'euclidean',
    'manhattan',
    'minkowski',
    'chebyshev'
]

best_accuracy = -1
best_k = None
best_distance = None

for distance in distances:
    for k in k_values:

        model = KNeighborsClassifier(
            n_neighbors=k,
            metric=distance
        )

        model.fit(x_train_scaled, y_train)

        predictions = model.predict(x_test_scaled)

        accuracy = accuracy_score(y_test, predictions)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_k = k
            best_distance = distance


# HERO HEADER
st.markdown("""
<div class="hero">
    <h1>🌦️ Weather Forecast Analytics</h1>
    <p>Machine Learning Dashboard | K-Nearest Neighbors Classification</p>
    <p>Explore weather data, model performance and classification results.</p>
</div>
""", unsafe_allow_html=True)


# SIDEBAR
with st.sidebar:
    st.title("🌤️ Dashboard")
    st.write("KNN Weather Analytics")
    st.divider()

    st.subheader("Dataset Information")
    st.write(f"**Records:** {len(df):,}")
    st.write(f"**Features:** {len(x.columns)}")
    st.write(f"**Target:** Rain")
    st.write(f"**Training samples:** {len(x_train):,}")
    st.write(f"**Testing samples:** {len(x_test):,}")

    st.divider()
    st.caption("Machine Learning Project")
    st.caption("KNN Classification")


# PERFORMANCE METRIC CARDS
st.markdown('<div class="section-title">📊 Model Performance Overview</div>',
            unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Records</div>
        <div class="metric-value">{len(df):,}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Best K Value</div>
        <div class="metric-value">{best_k}</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Best Distance</div>
        <div class="metric-value" style="font-size:23px;">{best_distance.title()}</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Test Accuracy</div>
        <div class="metric-value">{best_accuracy * 100:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)


st.write("")


# NAVIGATION TABS
tab1, tab2, tab3 = st.tabs([
    "📁 Dataset",
    "📈 Model Analysis",
    "📋 Classification Report"
])


# TAB 1: DATASET
with tab1:

    st.markdown(
        '<div class="section-title">Dataset Preview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Weather dataset containing temperature, humidity, "
        "wind speed, cloud cover, pressure and rain information."
    )

    st.dataframe(
        df.head(15),
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        '<div class="section-title">Feature Information</div>',
        unsafe_allow_html=True
    )

    feature_info = pd.DataFrame({
        "Feature": x.columns,
        "Data Type": x.dtypes.astype(str).values,
        "Non-Null Values": x.notna().sum().values
    })

    st.dataframe(
        feature_info,
        use_container_width=True,
        hide_index=True
    )


# TAB 2: MODEL ANALYSIS
with tab2:

    st.markdown(
        '<div class="section-title">KNN Accuracy Comparison</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Compare model accuracy for different K values "
        "and distance metrics."
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    for distance in distances:

        accuracies = []

        for k in k_values:

            model = KNeighborsClassifier(
                n_neighbors=k,
                metric=distance
            )

            model.fit(x_train_scaled, y_train)

            predictions = model.predict(x_test_scaled)

            accuracies.append(
                accuracy_score(y_test, predictions) * 100
            )

        ax.plot(
            list(k_values),
            accuracies,
            marker='o',
            linewidth=2,
            markersize=5,
            label=distance.title()
        )

    ax.set_xlabel("K Values", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("KNN Model Accuracy by Distance Metric",
                 fontsize=14, pad=15)

    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown(
        '<div class="section-title">Best Model Configuration</div>',
        unsafe_allow_html=True
    )

    st.success(
        f"Best configuration: K = {best_k} | "
        f"Distance = {best_distance.title()} | "
        f"Accuracy = {best_accuracy * 100:.2f}%"
    )


# TAB 3: CLASSIFICATION REPORT
with tab3:

    st.markdown(
        '<div class="section-title">Classification Report</div>',
        unsafe_allow_html=True
    )

    best_model = KNeighborsClassifier(
        n_neighbors=best_k,
        metric=best_distance
    )

    best_model.fit(x_train_scaled, y_train)

    best_predictions = best_model.predict(x_test_scaled)

    report = classification_report(
        y_test,
        best_predictions,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    st.caption(
        "The report includes precision, recall, F1-score "
        "and support for each class."
    )


# FOOTER
st.markdown("""
<div class="footer">
    Weather Forecast Analytics | KNN Machine Learning Project
</div>
""", unsafe_allow_html=True)
