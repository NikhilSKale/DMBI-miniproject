🍽️ Food Delivery Time & Customer Satisfaction Prediction

An end-to-end Data Mining & Business Intelligence (DMBI) project predicting food delivery times and customer satisfaction using machine learning.
Built with Streamlit for interactive EDA, model training, and real-time predictions.

🎯 Overview

This project applies machine learning for two predictive tasks:
Delivery Time (Regression): Estimate how long a delivery will take.
Customer Satisfaction (Classification): Predict if a customer will be satisfied.
The Streamlit app provides:
Interactive EDA dashboard
Model training & evaluation
Single & batch predictions

✨ Features
📊 Exploratory Data Analysis
Visualize delivery trends, correlations, and KPIs
Analyze traffic, weather, and vehicle impacts

🤖 Machine Learning Models

Regression (Delivery Time):

Linear Regression
Random Forest
XGBoost (optional)

Classification (Satisfaction):

Logistic Regression
Random Forest
XGBoost (optional)

🔮 Prediction

Real-time single-order predictions
Batch predictions via CSV upload
Save/load trained models

🛠️ Tech Stack
Category	Tools
Frontend	Streamlit
Data Processing	Pandas, NumPy
Visualization	Matplotlib, Seaborn
ML Models	Scikit-learn, XGBoost
Model Storage	Joblib

📥 Installation
Prerequisites

Python 3.8+
pip package manager

Setup
git clone https://github.com/NikhilSKale/DMBI-miniproject.git
cd DMBI-miniproject
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
mkdir data models

Add your dataset (zomato_delivery.csv) to the data/ folder.

🚀 Usage

Run the Streamlit app:

streamlit run app.py

Workflow:

Explore data in the EDA section
Train models & compare performance
Make single or batch predictions

📊 Dataset

Key Columns:
Delivery_person_Age, Delivery_person_Ratings, Weather_conditions,
Road_traffic_density, Vehicle_condition, Festival, Time_taken(min) (target)

Replace or adjust column names in app.py if needed.

Source: [https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset]


📁 Project Structure
DMBI-miniproject/
├── app.py
├── requirements.txt
├── data/
│   └── zomato_delivery.csv
├── models/
│   ├── best_time_model.joblib
│   └── best_satisfaction_model.joblib

🤝 Contributing

Contributions are welcome!

Fork the repo
Create a branch (feature/new-feature)
Commit and push your changes
Open a Pull Request

📝 Future Enhancements

 Feature importance & SHAP explainability
 Cross-validation
 API endpoint for predictions
 Docker deployment
 Unit tests & model versioning

📄 License

This project is licensed under the MIT License — see the LICENSE
 file.

⭐ If you found this helpful, please give it a star!
Made with ❤️ for DMBI Project
