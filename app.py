"""
Streamlit app for:
- Predicting Food Delivery Time (regression)
- Predicting Customer Satisfaction (classification)
- Dashboard with EDA and model comparison
Dataset CSV at data/zomato_delivery.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.impute import SimpleImputer

# Optional: XGBoost
try:
    from xgboost import XGBRegressor, XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

st.set_page_config(page_title="Food Delivery Time & Customer Satisfaction", layout="wide")

# ---------------------------
# Config / Column mapping - FIXED FOR YOUR DATASET
# ---------------------------
DATA_PATH = "data/zomato_delivery.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Actual column names from your dataset
COL_ORDER_ID = "ID"
COL_PERSON_ID = "Delivery_person_ID"
COL_PERSON_AGE = "Delivery_person_Age"
COL_PERSON_RATING = "Delivery_person_Ratings"
COL_REST_LAT = "Restaurant_latitude"
COL_REST_LON = "Restaurant_longitude"
COL_CUST_LAT = "Delivery_location_latitude"
COL_CUST_LON = "Delivery_location_longitude"
COL_ORDER_DATE = "Order_Date"
COL_TIME_ORDERED = "Time_Orderd"
COL_TIME_PICKED = "Time_Order_picked"
COL_WEATHER = "Weather_conditions"
COL_TRAFFIC = "Road_traffic_density"
COL_VEHICLE_CONDITION = "Vehicle_condition"
COL_ORDER_TYPE = "Type_of_order"
COL_VEHICLE_TYPE = "Type_of_vehicle"
COL_MULTIPLE_DELIVERIES = "multiple_deliveries"
COL_FESTIVAL = "Festival"
COL_CITY = "City"
COL_DELIVERY_TIME = "Time_Taken(min)"  # Target for regression

# ---------------------------
# Utility functions
# ---------------------------
@st.cache_data(show_spinner=False)
def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        st.error(f"Dataset not found at `{path}`. Please place CSV in data/ and restart the app.")
        return pd.DataFrame()
    df = pd.read_csv(path, low_memory=False)
    # Basic normalization of column names
    df.columns = [c.strip() for c in df.columns]
    return df

def parse_datetime(df):
    """Parse date and time columns into datetime features"""
    df = df.copy()
    
    # Combine Order_Date and Time_Orderd
    if COL_ORDER_DATE in df.columns and COL_TIME_ORDERED in df.columns:
        try:
            df['order_datetime'] = pd.to_datetime(
                df[COL_ORDER_DATE].astype(str) + ' ' + df[COL_TIME_ORDERED].astype(str),
                errors='coerce'
            )
        except:
            df['order_datetime'] = pd.to_datetime(df[COL_ORDER_DATE], errors='coerce')
    elif COL_ORDER_DATE in df.columns:
        df['order_datetime'] = pd.to_datetime(df[COL_ORDER_DATE], errors='coerce')
    else:
        df['order_datetime'] = pd.NaT
    
    return df

def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance calculation"""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    km = 6371 * c
    return km

def preprocess_and_engineer(df, for_model="both", dropna=True, verbose=False):
    """
    Performs:
      - datetime parsing
      - distance calculation
      - create hour, weekday, weekend, peak_hour
      - simple imputation
      - create target columns for regression/classification
    """
    df = df.copy()
    df = parse_datetime(df)

    # Calculate distance
    if {COL_REST_LAT, COL_REST_LON, COL_CUST_LAT, COL_CUST_LON}.issubset(df.columns):
        df['distance_km'] = haversine_km(
            pd.to_numeric(df[COL_REST_LAT], errors='coerce'),
            pd.to_numeric(df[COL_REST_LON], errors='coerce'),
            pd.to_numeric(df[COL_CUST_LAT], errors='coerce'),
            pd.to_numeric(df[COL_CUST_LON], errors='coerce')
        )
    else:
        df['distance_km'] = np.nan

    # Datetime features
    if 'order_datetime' in df.columns:
        df["order_hour"] = df['order_datetime'].dt.hour
        df["order_day"] = df['order_datetime'].dt.day
        df["order_month"] = df['order_datetime'].dt.month
        df["order_weekday"] = df['order_datetime'].dt.weekday
        df["is_weekend"] = df["order_weekday"].isin([5,6]).astype(int)
        df["is_peak_hour"] = df["order_hour"].apply(
            lambda h: 1 if (h>=11 and h<=14) or (h>=19 and h<=22) else 0 if pd.notna(h) else 0
        )
    else:
        df["order_hour"] = np.nan
        df["order_weekday"] = np.nan
        df["is_weekend"] = 0
        df["is_peak_hour"] = 0

    # Clean and process existing features
    if COL_PERSON_AGE in df.columns:
        df[COL_PERSON_AGE] = pd.to_numeric(df[COL_PERSON_AGE], errors='coerce')
    
    if COL_PERSON_RATING in df.columns:
        df[COL_PERSON_RATING] = pd.to_numeric(df[COL_PERSON_RATING], errors='coerce')
    
    if COL_VEHICLE_CONDITION in df.columns:
        df[COL_VEHICLE_CONDITION] = pd.to_numeric(df[COL_VEHICLE_CONDITION], errors='coerce')
    
    if COL_MULTIPLE_DELIVERIES in df.columns:
        df[COL_MULTIPLE_DELIVERIES] = pd.to_numeric(df[COL_MULTIPLE_DELIVERIES], errors='coerce')

    # Fill categorical columns
    for cat in [COL_TRAFFIC, COL_WEATHER, COL_ORDER_TYPE, COL_VEHICLE_TYPE, COL_FESTIVAL, COL_CITY]:
        if cat in df.columns:
            df[cat] = df[cat].fillna("Unknown").astype(str).str.strip()
        else:
            df[cat] = "Unknown"

    # Create age buckets
    if COL_PERSON_AGE in df.columns:
        df["age_bucket"] = pd.cut(
            df[COL_PERSON_AGE],
            bins=[0, 20, 25, 30, 35, 100],
            labels=["<20", "20-25", "25-30", "30-35", "35+"]
        )
    else:
        df["age_bucket"] = "Unknown"

    # Customer satisfaction target - based on delivery person rating
    # Higher rating (>=4) = satisfied, lower (<4) = unsatisfied
    if COL_PERSON_RATING in df.columns:
        df["satisfied"] = df[COL_PERSON_RATING].apply(
            lambda r: 1 if r >= 4.0 else 0 if pd.notna(r) else np.nan
        )
    else:
        df["satisfied"] = np.nan

    # Clean delivery time target
    if COL_DELIVERY_TIME in df.columns:
        # Remove "(min)" if present and convert to numeric
        if df[COL_DELIVERY_TIME].dtype == 'object':
            df[COL_DELIVERY_TIME] = df[COL_DELIVERY_TIME].str.replace('(min)', '').str.strip()
        df[COL_DELIVERY_TIME] = pd.to_numeric(df[COL_DELIVERY_TIME], errors='coerce')

    # Drop rows missing targets if training models
    if dropna:
        if for_model in ("time", "both") and COL_DELIVERY_TIME in df.columns:
            df = df[df[COL_DELIVERY_TIME].notna()]
        if for_model in ("satisfaction", "both") and "satisfied" in df.columns:
            df = df[df["satisfied"].notna()]

    if verbose:
        st.write("After preprocess shape:", df.shape)
    
    return df

# ---------------------------
# ML model training pipelines
# ---------------------------
def build_pipeline(numeric_features, categorical_features):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ], remainder="drop")
    return preprocessor

def train_regression_models(df, features, target=COL_DELIVERY_TIME, random_state=42):
    X = df[features]
    y = df[target].astype(float)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    preprocessor = build_pipeline(numeric_features, categorical_features)

    models = {}
    results = {}

    # Linear Regression
    pipe_lr = Pipeline(steps=[("pre", preprocessor), ("reg", LinearRegression())])
    pipe_lr.fit(X_train, y_train)
    y_pred = pipe_lr.predict(X_test)
    results["LinearRegression"] = {
        "model": pipe_lr,
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred)
    }
    models["LinearRegression"] = pipe_lr

    # Random Forest
    pipe_rf = Pipeline(steps=[
        ("pre", preprocessor),
        ("reg", RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1))
    ])
    pipe_rf.fit(X_train, y_train)
    y_pred = pipe_rf.predict(X_test)
    results["RandomForest"] = {
        "model": pipe_rf,
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred)
    }
    models["RandomForest"] = pipe_rf

    # XGBoost (optional)
    if XGB_AVAILABLE:
        pipe_xgb = Pipeline(steps=[
            ("pre", preprocessor),
            ("reg", XGBRegressor(n_estimators=100, random_state=random_state, verbosity=0))
        ])
        pipe_xgb.fit(X_train, y_train)
        y_pred = pipe_xgb.predict(X_test)
        results["XGBoost"] = {
            "model": pipe_xgb,
            "MAE": mean_absolute_error(y_test, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "R2": r2_score(y_test, y_pred)
        }
        models["XGBoost"] = pipe_xgb

    return models, results, X_test, y_test

def train_classification_models(df, features, target_col="satisfied", random_state=42):
    df = df.copy()
    df[target_col] = df[target_col].astype(int)
    X = df[features]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    preprocessor = build_pipeline(numeric_features, categorical_features)
    
    models = {}
    results = {}

    # Logistic Regression
    pipe_log = Pipeline(steps=[
        ("pre", preprocessor),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    pipe_log.fit(X_train, y_train)
    y_pred = pipe_log.predict(X_test)
    results["LogisticRegression"] = {
        "model": pipe_log,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion": confusion_matrix(y_test, y_pred)
    }
    models["LogisticRegression"] = pipe_log

    # Random Forest
    pipe_rf = Pipeline(steps=[
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1))
    ])
    pipe_rf.fit(X_train, y_train)
    y_pred = pipe_rf.predict(X_test)
    results["RandomForest"] = {
        "model": pipe_rf,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion": confusion_matrix(y_test, y_pred)
    }
    models["RandomForest"] = pipe_rf

    # XGBoost
    if XGB_AVAILABLE:
        pipe_xgb = Pipeline(steps=[
            ("pre", preprocessor),
            ("clf", XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=random_state))
        ])
        pipe_xgb.fit(X_train, y_train)
        y_pred = pipe_xgb.predict(X_test)
        results["XGBoost"] = {
            "model": pipe_xgb,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "confusion": confusion_matrix(y_test, y_pred)
        }
        models["XGBoost"] = pipe_xgb

    return models, results, X_test, y_test

# ---------------------------
# Streamlit UI
# ---------------------------
def main():
    st.title("🍽️ Food Delivery Time & Customer Satisfaction")
    st.markdown("Build & compare models, visualize insights, and deploy predictions with Streamlit.")

    df = load_data()
    if df.empty:
        return

    st.sidebar.header("Controls")
    task = st.sidebar.selectbox(
        "Choose task",
        ["Exploratory Data Analysis", "Train Models", "Predict Single Order", "Saved Model Predictions"]
    )
    st.sidebar.markdown("---")
    show_raw = st.sidebar.checkbox("Show raw dataset", value=False)
    if show_raw:
        st.write(df.head(200))

    # Preprocess (do not drop rows for EDA)
    df_proc = preprocess_and_engineer(df, for_model="both", dropna=False)

    if task == "Exploratory Data Analysis":
        st.header("Exploratory Data Analysis (EDA)")
        
        with st.expander("Basic Dataset Info"):
            st.write("Rows:", df.shape[0], "| Columns:", df.shape[1])
            st.dataframe(df_proc.describe(include='all').T)

        # Top KPIs
        col1, col2, col3, col4 = st.columns(4)
        if COL_DELIVERY_TIME in df_proc.columns and df_proc[COL_DELIVERY_TIME].notna().any():
            col1.metric("Avg Delivery Time (min)", f"{df_proc[COL_DELIVERY_TIME].mean():.2f}")
            col2.metric("Median Delivery Time (min)", f"{df_proc[COL_DELIVERY_TIME].median():.2f}")
        if "satisfied" in df_proc.columns and df_proc["satisfied"].notna().any():
            col3.metric("Satisfaction Rate", f"{df_proc['satisfied'].mean()*100:.2f}%")
        if "distance_km" in df_proc.columns and df_proc["distance_km"].notna().any():
            col4.metric("Avg Distance (km)", f"{df_proc['distance_km'].mean():.2f}")

        st.subheader("Distribution: Delivery Time")
        if COL_DELIVERY_TIME in df_proc.columns:
            fig, ax = plt.subplots()
            sns.histplot(df_proc[COL_DELIVERY_TIME].dropna(), kde=True, ax=ax)
            ax.set_xlabel("Delivery Time (minutes)")
            st.pyplot(fig)

        st.subheader("Delivery Time by Traffic Density")
        if COL_TRAFFIC in df_proc.columns:
            fig, ax = plt.subplots()
            sns.boxplot(x=COL_TRAFFIC, y=COL_DELIVERY_TIME, data=df_proc[df_proc[COL_DELIVERY_TIME].notna()], ax=ax)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
            st.pyplot(fig)

        st.subheader("Delivery Time by Weather Conditions")
        if COL_WEATHER in df_proc.columns:
            fig, ax = plt.subplots()
            sns.boxplot(x=COL_WEATHER, y=COL_DELIVERY_TIME, data=df_proc[df_proc[COL_DELIVERY_TIME].notna()], ax=ax)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
            st.pyplot(fig)

        st.subheader("Correlation Heatmap (numeric features)")
        numeric = df_proc.select_dtypes(include=[np.number]).dropna(axis=1, how='all')
        if numeric.shape[1] > 1:
            corr = numeric.corr()
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
            st.pyplot(fig)

        st.subheader("Delivery Time by Vehicle Type")
        if COL_VEHICLE_TYPE in df_proc.columns:
            vehicle_stats = df_proc.groupby(COL_VEHICLE_TYPE)[COL_DELIVERY_TIME].agg(['mean', 'count']).sort_values('mean')
            st.dataframe(vehicle_stats)

    elif task == "Train Models":
        st.header("Train & Compare Models")
        st.markdown("Select which target(s) to train and pick features.")

        can_train_time = COL_DELIVERY_TIME in df_proc.columns and df_proc[COL_DELIVERY_TIME].notna().any()
        can_train_sat = "satisfied" in df_proc.columns and df_proc["satisfied"].notna().any()

        st.write("Detected targets:")
        st.write(f"- Delivery time (regression): {'✅' if can_train_time else '❌'}")
        st.write(f"- Customer satisfaction (classification): {'✅' if can_train_sat else '❌'}")

        # Feature selection
        suggested_features = []
        for f in ["distance_km", COL_PERSON_AGE, COL_PERSON_RATING, COL_VEHICLE_CONDITION,
                  "order_hour", "order_weekday", "is_weekend", "is_peak_hour",
                  COL_TRAFFIC, COL_WEATHER, COL_ORDER_TYPE, COL_VEHICLE_TYPE,
                  COL_MULTIPLE_DELIVERIES, COL_FESTIVAL, COL_CITY, "age_bucket"]:
            if f in df_proc.columns:
                suggested_features.append(f)

        st.write("Suggested features (auto-detected):")
        st.write(suggested_features)
        features = st.multiselect(
            "Choose features for modelling",
            options=df_proc.columns.tolist(),
            default=suggested_features
        )

        do_reg = st.checkbox("Train delivery time regression", value=can_train_time)
        do_clf = st.checkbox("Train satisfaction classification", value=can_train_sat)

        run_train = st.button("Start training (this may take time)")

        if run_train:
            if do_reg and can_train_time:
                st.subheader("Training regression models...")
                df_reg = preprocess_and_engineer(df, for_model="time", dropna=True)
                df_reg = df_reg[features + [COL_DELIVERY_TIME]].dropna()
                
                if len(df_reg) < 10:
                    st.error("Not enough data after preprocessing for regression.")
                else:
                    models_reg, results_reg, X_test_reg, y_test_reg = train_regression_models(
                        df_reg, features, target=COL_DELIVERY_TIME
                    )
                    
                    st.write("Regression results:")
                    for name, r in results_reg.items():
                        st.markdown(f"**{name}** — MAE: {r['MAE']:.3f}, RMSE: {r['RMSE']:.3f}, R²: {r['R2']:.3f}")
                    
                    best_name = min(results_reg.items(), key=lambda kv: kv[1]['MAE'])[0]
                    st.success(f"Best regression model by MAE: {best_name}")
                    
                    joblib.dump(results_reg[best_name]['model'], os.path.join(MODEL_DIR, "best_time_model.joblib"))
                    st.info("Saved best_time_model.joblib")

                    # Plot actual vs predicted
                    best_model = results_reg[best_name]['model']
                    y_pred = best_model.predict(X_test_reg)
                    fig, ax = plt.subplots()
                    ax.scatter(y_test_reg, y_pred, alpha=0.4)
                    ax.plot([y_test_reg.min(), y_test_reg.max()],
                           [y_test_reg.min(), y_test_reg.max()], 'r--')
                    ax.set_xlabel("Actual delivery time (min)")
                    ax.set_ylabel("Predicted delivery time (min)")
                    st.pyplot(fig)

            if do_clf and can_train_sat:
                st.subheader("Training classification models...")
                df_clf = preprocess_and_engineer(df, for_model="satisfaction", dropna=True)
                df_clf = df_clf[features + ["satisfied"]].dropna()
                
                if len(df_clf) < 10:
                    st.error("Not enough data after preprocessing for classification.")
                else:
                    models_clf, results_clf, X_test_clf, y_test_clf = train_classification_models(
                        df_clf, features, target_col="satisfied"
                    )
                    
                    st.write("Classification results:")
                    for name, r in results_clf.items():
                        st.markdown(f"**{name}** — Accuracy: {r['accuracy']:.3f}, Precision: {r['precision']:.3f}, Recall: {r['recall']:.3f}, F1: {r['f1']:.3f}")
                    
                    best_name = max(results_clf.items(), key=lambda kv: kv[1]['f1'])[0]
                    st.success(f"Best classification model by F1: {best_name}")
                    
                    joblib.dump(results_clf[best_name]['model'], os.path.join(MODEL_DIR, "best_satisfaction_model.joblib"))
                    st.info("Saved best_satisfaction_model.joblib")

                    # Confusion matrix
                    cm = results_clf[best_name]['confusion']
                    fig, ax = plt.subplots()
                    sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues")
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    st.pyplot(fig)

    elif task == "Predict Single Order":
        st.header("Predict for a single order (use saved models or train first)")
        
        TIME_MODEL_PATH = os.path.join(MODEL_DIR, "best_time_model.joblib")
        SAT_MODEL_PATH = os.path.join(MODEL_DIR, "best_satisfaction_model.joblib")
        time_loaded = os.path.exists(TIME_MODEL_PATH)
        sat_loaded = os.path.exists(SAT_MODEL_PATH)
        
        st.write("Saved models found:", {"time_model": time_loaded, "satisfaction_model": sat_loaded})

        st.subheader("Enter order details")
        with st.form("single_order_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                distance = st.number_input("Distance (km)", value=5.0, min_value=0.0, step=0.1)
                person_age = st.number_input("Delivery Person Age", value=25, min_value=18, max_value=60)
                person_rating = st.slider("Delivery Person Rating", 1.0, 5.0, 4.5, 0.1)
                vehicle_condition = st.slider("Vehicle Condition (0-3)", 0, 3, 2)
                order_hour = st.slider("Order Hour (0-23)", 0, 23, 19)
                multiple_del = st.number_input("Multiple Deliveries", value=0, min_value=0, max_value=5)
            
            with col2:
                traffic = st.selectbox("Traffic Density", ["Low", "Medium", "High", "Jam"])
                weather = st.selectbox("Weather", ["Sunny", "Cloudy", "Rainy", "Stormy", "Fog", "Sandstorms"])
                order_type = st.selectbox("Order Type", ["Snack", "Meal", "Drinks", "Buffet"])
                vehicle_type = st.selectbox("Vehicle Type", ["motorcycle", "scooter", "electric_scooter", "bicycle"])
                festival = st.selectbox("Festival", ["No", "Yes"])
                city = st.selectbox("City", ["Urban", "Semi-Urban", "Metropolitian"])
            
            submit = st.form_submit_button("Predict")

        if submit:
            is_peak = 1 if order_hour in list(range(11, 15)) + list(range(19, 23)) else 0
            weekday = datetime.now().weekday()
            
            sample = pd.DataFrame([{
                "distance_km": distance,
                COL_PERSON_AGE: person_age,
                COL_PERSON_RATING: person_rating,
                COL_VEHICLE_CONDITION: vehicle_condition,
                "order_hour": order_hour,
                "order_weekday": weekday,
                "is_weekend": 1 if weekday >= 5 else 0,
                "is_peak_hour": is_peak,
                COL_TRAFFIC: traffic,
                COL_WEATHER: weather,
                COL_ORDER_TYPE: order_type,
                COL_VEHICLE_TYPE: vehicle_type,
                COL_MULTIPLE_DELIVERIES: multiple_del,
                COL_FESTIVAL: festival,
                COL_CITY: city,
                "age_bucket": pd.cut([person_age], bins=[0, 20, 25, 30, 35, 100], labels=["<20", "20-25", "25-30", "30-35", "35+"])[0]
            }])
            
            st.write("Sample features:", sample.T)

            if time_loaded:
                model_time = joblib.load(TIME_MODEL_PATH)
                pred_time = model_time.predict(sample)[0]
                st.success(f"🕐 Predicted delivery time: **{pred_time:.2f} minutes**")
            else:
                st.warning("No saved time model found. Train models first in 'Train Models' tab.")

            if sat_loaded:
                model_sat = joblib.load(SAT_MODEL_PATH)
                pred_sat = model_sat.predict(sample)[0]
                st.success(f"😊 Predicted satisfaction: **{'Satisfied' if pred_sat == 1 else 'Unsatisfied'}**")
            else:
                st.warning("No saved satisfaction model found. Train models first in 'Train Models' tab.")

    elif task == "Saved Model Predictions":
        st.header("Use saved models on a batch of orders")
        
        TIME_MODEL_PATH = os.path.join(MODEL_DIR, "best_time_model.joblib")
        SAT_MODEL_PATH = os.path.join(MODEL_DIR, "best_satisfaction_model.joblib")
        
        if not os.path.exists(TIME_MODEL_PATH) and not os.path.exists(SAT_MODEL_PATH):
            st.warning("No saved models in models/. Train and save models first.")
        else:
            uploaded = st.file_uploader("Upload CSV of orders (matching features)", type=["csv"])
            if uploaded:
                batch = pd.read_csv(uploaded)
                batch_proc = preprocess_and_engineer(batch, for_model="both", dropna=False)
                
                if os.path.exists(TIME_MODEL_PATH):
                    try:
                        mt = joblib.load(TIME_MODEL_PATH)
                        preds = mt.predict(batch_proc)
                        batch_proc["predicted_delivery_time"] = preds
                        st.success("✅ Delivery time predictions added!")
                    except Exception as e:
                        st.error(f"Error predicting delivery time: {str(e)}")
                
                if os.path.exists(SAT_MODEL_PATH):
                    try:
                        ms = joblib.load(SAT_MODEL_PATH)
                        preds2 = ms.predict(batch_proc)
                        batch_proc["predicted_satisfaction"] = preds2
                        st.success("✅ Satisfaction predictions added!")
                    except Exception as e:
                        st.error(f"Error predicting satisfaction: {str(e)}")
                
                st.dataframe(batch_proc.head(200))
                st.download_button(
                    "Download predictions CSV",
                    data=batch_proc.to_csv(index=False).encode('utf-8'),
                    file_name="predictions.csv",
                    mime="text/csv"
                )

    # Footer notes
    st.markdown("---")
    st.caption("This Streamlit app demonstrates Data Mining and Business Intelligence techniques: ETL, Feature Engineering, Predictive Modelling, Model Validation, and Dashboarding for business insights.")

if __name__ == "__main__":
    main()