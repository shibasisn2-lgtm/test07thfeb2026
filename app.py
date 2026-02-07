import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score, mean_squared_error

st.set_page_config(page_title="Random Forest Dashboard", layout="wide")
st.title("🌲 Random Forest Interactive Dashboard")

# Sidebar for Upload and Parameters
with st.sidebar:
    st.header("1. Upload Data")
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    
    st.header("2. Model Parameters")
    model_type = st.radio("Select Model Task", ["Classification", "Regression"])
    n_estimators = st.slider("Number of Estimators", 1, 100, 10)
    test_size = st.slider("Test Size (%)", 10, 50, 20) / 100
    random_state = st.number_input("Random State", value=123)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Data Preview")
    st.write(df.head())

    # Selection for Features and Target
    col1, col2 = st.columns(2)
    with col1:
        features = st.multiselect("Select Features (X)", df.columns.tolist())
    with col2:
        target = st.selectbox("Select Target (y)", df.columns.tolist())

    if features and target:
        # Data Preparation
        X = df[features]
        y = df[target]
        
        # Simple Preprocessing (Handling missing values & scaling)
        X = X.fillna(X.mean(numeric_only=True))
        ss = StandardScaler()
        X_scaled = ss.fit_transform(X)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_state
        )

        # Model Training
        if model_type == "Classification":
            model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred)
            
            st.success(f"Model Accuracy: {acc:.2f}")
            st.subheader("Confusion Matrix")
            st.write(cm)

        else: # Regression
            model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Metrics
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            
            st.success(f"R² Score: {r2:.4f}")
            st.info(f"Mean Squared Error: {mse:.4f}")

else:
    st.info("Please upload a CSV file to get started.")