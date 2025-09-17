# 🏠 House Price Prediction Project

A comprehensive machine learning project for predicting house prices based on various property features. This project includes data preprocessing, model training, and a user-friendly web application built with Streamlit.

## 📊 Project Overview

This project uses supervised learning algorithms to predict house prices based on features like location, carpet area, status, floor number, transaction type, furnishing, number of bathrooms, and balconies. The model achieves **70.49% accuracy** (R² score) using a Random Forest regressor.

## 🚀 Features

- **Data Preprocessing**: Comprehensive cleaning and feature engineering
- **Multiple ML Models**: Linear Regression and Random Forest comparison
- **Interactive Web App**: Beautiful Streamlit interface for predictions
- **Data Visualization**: Interactive charts and analysis
- **Model Persistence**: Saved models for easy deployment

## 📁 Project Structure

```
project-001/
├── house_prices.csv              # Original dataset
├── house_price_ml.py             # Main ML pipeline script
├── house_price_prediction.ipynb  # Complete Jupyter notebook
├── app.py                        # Streamlit web application
├── setup.py                      # Setup script for easy installation
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

**Generated Files (after running setup):**
- `best_house_price_model.pkl` - Trained model
- `label_encoders.pkl` - Categorical encoders
- `feature_columns.pkl` - Feature column names
- `cleaned_house_prices.csv` - Preprocessed dataset

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.7+
- pip package manager

### Quick Setup (Recommended)

1. **Clone or download the project**
   ```bash
   cd project-001
   ```

2. **Run the setup script** (installs packages and trains model)
   ```bash
   python setup.py
   ```

3. **Run the web application**
   ```bash
   streamlit run app.py
   ```

### Manual Setup

1. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model**
   ```bash
   python house_price_ml.py
   ```

3. **Run the web application**
   ```bash
   streamlit run app.py
   ```

## 📈 Model Performance

| Model | R² Score | RMSE | Cross-Validation R² |
|-------|----------|------|-------------------|
| Linear Regression | 0.1360 | ₹4,707 | 0.1389 ± 0.0091 |
| **Random Forest** | **0.7049** | **₹2,751** | **0.6792 ± 0.0360** |

**Best Model**: Random Forest Regressor with 70.49% accuracy

## 🎯 Usage

### Web Application
1. Run `streamlit run app.py`
2. Open your browser to `http://localhost:8501`
3. Fill in the property details in the sidebar
4. Click "Predict Price" to get the estimated house price
5. View data analysis and model performance metrics

### Programmatic Usage
```python
import joblib
import numpy as np

# Load the trained model
model = joblib.load('best_house_price_model.pkl')
encoders = joblib.load('label_encoders.pkl')
feature_columns = joblib.load('feature_columns.pkl')

# Prepare input data
input_data = {
    'location_encoded': encoders['location_encoder'].transform(['thane'])[0],
    'Carpet_Area_Numeric': 1000.0,
    'status_encoded': encoders['status_encoder'].transform(['Ready to Move'])[0],
    'Floor_Number': 5.0,
    'transaction_encoded': encoders['transaction_encoder'].transform(['Resale'])[0],
    'furnishing_encoded': encoders['furnishing_encoder'].transform(['Semi-Furnished'])[0],
    'Bathroom_Numeric': 2.0,
    'Balcony_Numeric': 1.0
}

# Create feature array
X = np.array([input_data[col] for col in feature_columns]).reshape(1, -1)

# Make prediction
prediction = model.predict(X)[0]
print(f"Predicted price: ₹{prediction:,.0f}")
```

## 📊 Dataset Information

- **Total Properties**: 169,769 (after cleaning)
- **Original Dataset**: 187,531 properties
- **Features**: 8 key features
- **Target Variable**: Price (in rupees)
- **Data Quality**: Cleaned and preprocessed

### Key Features
1. **Location**: Geographic location of the property
2. **Carpet Area**: Size of the property in square feet
3. **Status**: Property status (Ready to Move, Under Construction, etc.)
4. **Floor Number**: Floor level of the property
5. **Transaction Type**: Resale or New Property
6. **Furnishing**: Furnished, Semi-Furnished, or Unfurnished
7. **Bathrooms**: Number of bathrooms
8. **Balconies**: Number of balconies

## 🔧 Technical Details

### Data Preprocessing
- Missing value imputation using median for numeric and mode for categorical features
- Outlier removal (prices beyond 3 standard deviations)
- Label encoding for categorical variables
- Feature scaling for linear models

### Model Training
- **Train-Test Split**: 80-20 split with random state 42
- **Cross-Validation**: 5-fold cross-validation for model evaluation
- **Hyperparameter Tuning**: Grid search for optimal parameters
- **Feature Importance**: Analysis of feature contributions

### Model Selection
Random Forest was selected as the best model due to:
- Higher R² score (0.7049 vs 0.1360)
- Lower RMSE (₹2,751 vs ₹4,707)
- Better generalization (cross-validation performance)
- Ability to handle non-linear relationships

## 🌐 Deployment

### Local Deployment
```bash
streamlit run app.py
```

### Cloud Deployment
The application can be deployed on platforms like:
- **Streamlit Cloud**: Direct deployment from GitHub
- **Heroku**: With Procfile and requirements.txt
- **AWS/GCP/Azure**: Using containerization

### Docker Deployment (Optional)
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

## 📝 Future Improvements

1. **Feature Engineering**: Add more sophisticated features
2. **Model Enhancement**: Try XGBoost, Neural Networks
3. **Data Augmentation**: Collect more diverse data
4. **Real-time Updates**: Integrate with real estate APIs
5. **Advanced Visualization**: Add more interactive charts
6. **Model Explainability**: SHAP values for feature importance

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

**Kavindu** - House Price Prediction Project
- Built with ❤️ using Python, Scikit-learn, and Streamlit

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section
2. Review the code documentation
3. Create an issue in the repository

---

**Note**: This model is for educational and demonstration purposes. For real estate decisions, consult with professional real estate agents and consider additional factors not included in this model.

