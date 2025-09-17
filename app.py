#!/usr/bin/env python3
"""
House Price Prediction - Streamlit Web Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .metric-box {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_model_and_encoders():
    """Load the trained model and encoders."""
    try:
        model = joblib.load('best_house_price_model.pkl')
        encoders = joblib.load('label_encoders.pkl')
        feature_columns = joblib.load('feature_columns.pkl')
        
        # Try to load scaler (might not exist for Random Forest)
        try:
            scaler = joblib.load('feature_scaler.pkl')
        except FileNotFoundError:
            scaler = None
            
        return model, encoders, feature_columns, scaler
    except FileNotFoundError as e:
        st.error(f"Model files not found: {e}")
        st.error("Please run the training script first to generate the model files.")
        return None, None, None, None

@st.cache_data
def load_sample_data():
    """Load sample data for visualization."""
    try:
        df = pd.read_csv('cleaned_house_prices.csv')
        return df
    except FileNotFoundError:
        return None

def predict_price(location, carpet_area, status, floor, transaction, furnishing, bathroom, balcony):
    """Make price prediction using the trained model."""
    model, encoders, feature_columns, scaler = load_model_and_encoders()
    
    if model is None:
        return None
    
    try:
        # Prepare input data
        input_data = {
            'location_encoded': encoders['location_encoder'].transform([location])[0],
            'Carpet_Area_Numeric': float(carpet_area),
            'status_encoded': encoders['status_encoded'].transform([status])[0],
            'Floor_Number': float(floor),
            'transaction_encoded': encoders['transaction_encoder'].transform([transaction])[0],
            'furnishing_encoded': encoders['furnishing_encoder'].transform([furnishing])[0],
            'Bathroom_Numeric': float(bathroom),
            'Balcony_Numeric': float(balcony)
        }
        
        # Create feature array
        X = np.array([input_data[col] for col in feature_columns]).reshape(1, -1)
        
        # Scale if scaler exists
        if scaler is not None:
            X = scaler.transform(X)
        
        # Make prediction
        prediction = model.predict(X)[0]
        
        return prediction
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 House Price Prediction</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model and data
    model, encoders, feature_columns, scaler = load_model_and_encoders()
    df = load_sample_data()
    
    if model is None:
        st.stop()
    
    # Sidebar for input
    st.sidebar.header("🏠 Property Details")
    
    # Get unique values for dropdowns
    if df is not None:
        locations = sorted(df['location'].unique())
        statuses = sorted(df['Status'].unique())
        transactions = sorted(df['Transaction'].unique())
        furnishings = sorted(df['Furnishing'].unique())
    else:
        locations = ['thane', 'mumbai', 'pune', 'bangalore', 'delhi']
        statuses = ['Ready to Move', 'Under Construction', 'New Property']
        transactions = ['Resale', 'New Property']
        furnishings = ['Furnished', 'Semi-Furnished', 'Unfurnished']
    
    # Input fields
    location = st.sidebar.selectbox("Location", locations)
    carpet_area = st.sidebar.number_input("Carpet Area (sq ft)", min_value=100, max_value=5000, value=1000)
    status = st.sidebar.selectbox("Status", statuses)
    floor = st.sidebar.number_input("Floor Number", min_value=0, max_value=50, value=5)
    transaction = st.sidebar.selectbox("Transaction Type", transactions)
    furnishing = st.sidebar.selectbox("Furnishing", furnishings)
    bathroom = st.sidebar.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)
    balcony = st.sidebar.number_input("Number of Balconies", min_value=0, max_value=10, value=1)
    
    # Prediction button
    if st.sidebar.button("🔮 Predict Price", type="primary"):
        with st.spinner("Making prediction..."):
            prediction = predict_price(location, carpet_area, status, floor, transaction, furnishing, bathroom, balcony)
            
            if prediction is not None:
                # Display prediction
                st.markdown("### 🎯 Prediction Result")
                col1, col2, col3 = st.columns([1, 2, 1])
                
                with col2:
                    st.markdown(f"""
                    <div class="prediction-box">
                        <h2 style="text-align: center; color: #1f77b4;">
                            ₹{prediction:,.0f}
                        </h2>
                        <p style="text-align: center; font-size: 1.1rem;">
                            Estimated House Price
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Price per sq ft
                price_per_sqft = prediction / carpet_area
                st.info(f"Price per square foot: ₹{price_per_sqft:,.0f}")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📊 Data Analysis")
        
        if df is not None:
            # Price distribution
            st.subheader("Price Distribution")
            fig = px.histogram(df, x='Price (in rupees)', nbins=50, 
                             title="Distribution of House Prices",
                             labels={'Price (in rupees)': 'Price (₹)', 'count': 'Number of Properties'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Price by location
            st.subheader("Average Price by Location (Top 10)")
            location_prices = df.groupby('location')['Price (in rupees)'].mean().sort_values(ascending=False).head(10)
            
            fig = px.bar(x=location_prices.index, y=location_prices.values,
                        title="Average House Price by Location",
                        labels={'x': 'Location', 'y': 'Average Price (₹)'})
            fig.update_layout(height=400, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
            
            # Price vs Carpet Area
            st.subheader("Price vs Carpet Area")
            sample_df = df.sample(n=min(1000, len(df)))  # Sample for performance
            fig = px.scatter(sample_df, x='Carpet_Area_Numeric', y='Price (in rupees)',
                           title="Price vs Carpet Area",
                           labels={'Carpet_Area_Numeric': 'Carpet Area (sq ft)', 'Price (in rupees)': 'Price (₹)'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.header("📈 Model Performance")
        
        # Model metrics
        st.markdown("""
        <div class="metric-box">
            <h4>🎯 Model Accuracy</h4>
            <p><strong>R² Score:</strong> 0.7049</p>
            <p><strong>RMSE:</strong> ₹2,751</p>
            <p><strong>Model:</strong> Random Forest</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-box">
            <h4>📊 Dataset Info</h4>
            <p><strong>Total Properties:</strong> 169,769</p>
            <p><strong>Features:</strong> 8</p>
            <p><strong>Locations:</strong> Multiple</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature importance (if available)
        if hasattr(model, 'feature_importances_'):
            st.subheader("🔍 Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': ['Location', 'Carpet Area', 'Status', 'Floor', 'Transaction', 'Furnishing', 'Bathroom', 'Balcony'],
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                        title="Feature Importance")
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>🏠 House Price Prediction Model | Built with Streamlit & Scikit-learn</p>
        <p>Model trained on real estate data with 70.49% accuracy</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()