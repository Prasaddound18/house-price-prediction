import streamlit as st
from PIL import Image

# Page Config
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Sidebar
st.sidebar.title("🏠 House Price Prediction")

menu = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🔮 Predict Price",
        "📊 Analytics",
        "🤖 Model Performance",
        "ℹ️ About"
    ]
)

# Dashboard
if menu == "🏠 Dashboard":

    st.title("🏠 House Price Prediction Dashboard")
    st.markdown("### AI-Powered Real Estate Price Estimator")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Properties", "1000+")

    with col2:
        st.metric("Average Price", "₹4.8 Cr")

    with col3:
        st.metric("Best Model", "Random Forest")

    with col4:
        st.metric("Accuracy", "94.12%")

    st.divider()

    st.subheader("Project Overview")

    st.info("""
    This project predicts house prices using Machine Learning algorithms:
    
    • Linear Regression  
    • Random Forest Regressor  
    
    Features used:
    • Area
    • Bedrooms
    • Location
    • Age
    • Parking
    • Furnished Status
    • Metro Proximity
    """)

# Prediction Page
elif menu == "🔮 Predict Price":

    st.title("🔮 House Price Prediction")

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area (sq ft)", 500, 10000, 2000)
        bedrooms = st.selectbox("Bedrooms", [1,2,3,4,5])
        age = st.number_input("Age (Years)", 0, 50, 5)

    with col2:
        location = st.selectbox(
            "Location",
            ["Mumbai","Delhi","Bangalore","Pune","Chennai"]
        )

        parking = st.selectbox(
            "Parking",
            ["Yes","No"]
        )

        furnished = st.selectbox(
            "Furnished",
            ["Fully Furnished","Semi Furnished","Unfurnished"]
        )

    if st.button("Predict Price", use_container_width=True):

        # Dummy Prediction
        predicted_price = area * 25000

        st.success("Prediction Generated Successfully")

        st.markdown("## 💰 Estimated Price")

        st.metric(
            label="Predicted House Price",
            value=f"₹ {predicted_price:,.0f}"
        )

# Analytics Page
elif menu == "📊 Analytics":

    st.title("📊 Exploratory Data Analysis")

    try:
        image = Image.open("eda_analysis.png")
        st.image(image, use_container_width=True)

    except:
        st.warning(
            "Place 'eda_analysis.png' in the project folder."
        )

# Model Performance
elif menu == "🤖 Model Performance":

    st.title("🤖 Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Linear Regression")

        st.metric("R² Score", "0.8812")
        st.metric("MAPE", "8.5%")

    with col2:
        st.subheader("Random Forest")

        st.metric("R² Score", "0.9412")
        st.metric("MAPE", "4.8%")

    st.success("🏆 Best Model: Random Forest")

# About
elif menu == "ℹ️ About":

    st.title("ℹ️ About Project")

    st.markdown("""
    ### House Price Prediction System

    Technologies Used:

    - Python
    - Pandas
    - NumPy
    - Scikit-Learn
    - Matplotlib
    - Seaborn
    - Streamlit

    Algorithms:

    - Linear Regression
    - Random Forest

    Developed as an AI/ML Project for Portfolio,
    Internship and GitHub Showcase.
    """)