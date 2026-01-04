import streamlit as st
import pandas as pd
import numpy as np
import sys
import subprocess
import joblib

# ---------------- AUTO INSTALL ----------------
def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

try:
    from lazypredict.Supervised import LazyClassifier, LazyRegressor
except ModuleNotFoundError:
    install("lazypredict")
    install("joblib")
    from lazypredict.Supervised import LazyClassifier, LazyRegressor

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="Professional AutoML App", layout="wide")
st.title("🚀 Professional AutoML Web App (Python 3.12 Safe)")
st.write("Upload CSV → Auto train models → Download best model")

uploaded_file = st.file_uploader("📂 Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    target = st.selectbox("🎯 Select Target Column", df.columns)

    if target:
        X = df.drop(columns=[target])
        y = df[target]

        # Auto problem detection
        if y.dtype == "object" or y.nunique() <= 20:
            problem_type = "Classification"
        else:
            problem_type = "Regression"

        st.success(f"Detected problem type: {problem_type}")

        test_size = st.slider("Test Size (%)", 10, 40, 20) / 100

        if st.button("🚀 Run AutoML"):
            X = pd.get_dummies(X, drop_first=True)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            with st.spinner("Training models... ⏳"):
                if problem_type == "Classification":
                    clf = LazyClassifier(verbose=0, ignore_warnings=True)
                    models, predictions = clf.fit(X_train, X_test, y_train, y_test)
                    best_model_name = models.index[0]
                    best_model = clf.models[best_model_name]
                else:
                    reg = LazyRegressor(verbose=0, ignore_warnings=True)
                    models, predictions = reg.fit(X_train, X_test, y_train, y_test)
                    best_model_name = models.index[0]
                    best_model = reg.models[best_model_name]

            st.subheader("🏆 Model Leaderboard")
            st.dataframe(models)

            joblib.dump(best_model, "best_model.pkl")
            st.success(f"Best model saved: {best_model_name}")

            with open("best_model.pkl", "rb") as f:
                st.download_button(
                    "⬇️ Download Best Model",
                    data=f,
                    file_name="best_model.pkl"
                )
