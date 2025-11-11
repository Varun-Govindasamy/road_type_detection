"""
Streamlit web application for Highway vs Service Road Classification.
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import folium_static
import joblib
import os
from preprocessing import load_data, preprocess_for_prediction


# Page configuration
st.set_page_config(
    page_title="Highway vs Service Road Classifier",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_model_artifacts():
    """Load trained model, scaler, and feature names."""
    try:
        model = joblib.load('models/xgboost_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        feature_names = joblib.load('models/feature_names.pkl')
        return model, scaler, feature_names
    except FileNotFoundError:
        st.error("⚠️ Model files not found! Please train the model first by running: python train_model.py")
        st.stop()


def create_map(df, predictions):
    """
    Create an interactive map with color-coded vehicle paths.
    
    Args:
        df: DataFrame with vehicle data
        predictions: Array of predictions (0=service road, 1=highway)
        
    Returns:
        Folium map object
    """
    # Calculate map center
    center_lat = df['latitude'].mean()
    center_lon = df['longitude'].mean()
    
    # Create map
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        tiles='OpenStreetMap'
    )
    
    # Add color-coded path
    df_with_pred = df.copy()
    df_with_pred['prediction'] = predictions
    df_with_pred['color'] = df_with_pred['prediction'].map({0: 'blue', 1: 'green'})
    
    # Group consecutive points with same prediction
    for i in range(len(df_with_pred) - 1):
        folium.PolyLine(
            locations=[
                [df_with_pred.iloc[i]['latitude'], df_with_pred.iloc[i]['longitude']],
                [df_with_pred.iloc[i+1]['latitude'], df_with_pred.iloc[i+1]['longitude']]
            ],
            color=df_with_pred.iloc[i]['color'],
            weight=5,
            opacity=0.7
        ).add_to(m)
    
    # Add markers for start and end points
    folium.Marker(
        [df.iloc[0]['latitude'], df.iloc[0]['longitude']],
        popup='Start',
        icon=folium.Icon(color='red', icon='play')
    ).add_to(m)
    
    folium.Marker(
        [df.iloc[-1]['latitude'], df.iloc[-1]['longitude']],
        popup='End',
        icon=folium.Icon(color='black', icon='stop')
    ).add_to(m)
    
    # Add legend
    legend_html = '''
    <div style="position: fixed; 
                bottom: 50px; right: 50px; width: 180px; height: 110px; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:14px; padding: 10px">
    <p style="margin: 0;"><strong>Road Type</strong></p>
    <p style="margin: 5px 0;"><span style="color: green;">━━━</span> Highway</p>
    <p style="margin: 5px 0;"><span style="color: blue;">━━━</span> Service Road</p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    return m


def main():
    """Main Streamlit application."""
    
    # Header
    st.title("🚗 Highway vs Service Road Classification")
    st.markdown("""
    This application uses **XGBoost machine learning** to classify whether a vehicle is traveling on a 
    **highway** (green) or **service road** (blue), even when GPS data is weak or inaccurate.
    """)
    
    # Sidebar
    st.sidebar.header("📊 About")
    st.sidebar.markdown("""
    **Features Used:**
    - GPS coordinates (latitude, longitude)
    - Vehicle speed patterns
    - GNSS accuracy metrics
    - Temporal features
    - Statistical aggregations
    
    **Model:** XGBoost Classifier
    
    **Use Case:** GNSS-based toll collection, traffic management, navigation systems
    """)
    
    # Load model
    model, scaler, feature_names = load_model_artifacts()
    st.sidebar.success("✅ Model loaded successfully!")
    
    # File upload section
    st.header("📁 Upload GNSS Data")
    uploaded_file = st.file_uploader(
        "Upload a CSV file with vehicle movement data",
        type=['csv'],
        help="CSV should contain: timestamp, latitude, longitude, speed_kmph, gnss_accuracy_m"
    )
    
    # Sample data option
    use_sample = st.checkbox("Or use sample dataset", value=False)
    
    if use_sample:
        uploaded_file = 'dataset/Vehicle_Movement_Dataset.csv'
        st.info("Using sample dataset: Vehicle_Movement_Dataset.csv")
    
    if uploaded_file:
        try:
            # Load data
            if isinstance(uploaded_file, str):
                df = load_data(uploaded_file)
            else:
                df = pd.read_csv(uploaded_file)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Display data preview
            st.subheader("📋 Data Preview")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Records", len(df))
            with col2:
                st.metric("Avg Speed", f"{df['speed_kmph'].mean():.1f} km/h")
            with col3:
                st.metric("Avg GPS Accuracy", f"{df['gnss_accuracy_m'].mean():.1f} m")
            
            st.dataframe(df.head(10), use_container_width=True)
            
            # Preprocess and predict
            st.subheader("🔮 Making Predictions...")
            
            with st.spinner("Processing data and running model..."):
                # Preprocess
                X = preprocess_for_prediction(df, scaler, feature_names)
                
                # Predict
                predictions = model.predict(X)
                probabilities = model.predict_proba(X)
                
                # Add predictions to dataframe
                df['predicted_road_type'] = predictions
                df['predicted_label'] = df['predicted_road_type'].map({0: 'Service Road', 1: 'Highway'})
                df['confidence'] = np.max(probabilities, axis=1) * 100
            
            st.success("✅ Predictions completed!")
            
            # Results summary
            st.subheader("📊 Classification Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            highway_count = (predictions == 1).sum()
            service_count = (predictions == 0).sum()
            highway_pct = (highway_count / len(predictions)) * 100
            service_pct = (service_count / len(predictions)) * 100
            avg_confidence = df['confidence'].mean()
            
            with col1:
                st.metric("Highway Points", highway_count, f"{highway_pct:.1f}%")
            with col2:
                st.metric("Service Road Points", service_count, f"{service_pct:.1f}%")
            with col3:
                st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
            with col4:
                high_conf = (df['confidence'] > 90).sum()
                st.metric("High Confidence (>90%)", high_conf, f"{high_conf/len(df)*100:.1f}%")
            
            # Interactive Map
            st.subheader("🗺️ Vehicle Route Visualization")
            st.markdown("**Green** = Highway | **Blue** = Service Road")
            
            route_map = create_map(df, predictions)
            folium_static(route_map, width=1200, height=600)
            
            # Detailed results table
            st.subheader("📈 Detailed Predictions")
            
            result_df = df[['timestamp', 'latitude', 'longitude', 'speed_kmph', 
                           'gnss_accuracy_m', 'predicted_label', 'confidence']].copy()
            result_df['timestamp'] = result_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
            result_df = result_df.rename(columns={
                'timestamp': 'Timestamp',
                'latitude': 'Latitude',
                'longitude': 'Longitude',
                'speed_kmph': 'Speed (km/h)',
                'gnss_accuracy_m': 'GPS Accuracy (m)',
                'predicted_label': 'Predicted Road Type',
                'confidence': 'Confidence (%)'
            })
            
            # Format confidence
            result_df['Confidence (%)'] = result_df['Confidence (%)'].round(1)
            
            st.dataframe(result_df, use_container_width=True)
            
            # Download results
            csv = result_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="road_classification_results.csv",
                mime="text/csv"
            )
            
            # Statistics
            st.subheader("📉 Prediction Statistics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Speed Analysis**")
                highway_speeds = df[df['predicted_road_type'] == 1]['speed_kmph']
                service_speeds = df[df['predicted_road_type'] == 0]['speed_kmph']
                
                if len(highway_speeds) > 0:
                    st.write(f"- Highway avg speed: {highway_speeds.mean():.1f} km/h")
                if len(service_speeds) > 0:
                    st.write(f"- Service road avg speed: {service_speeds.mean():.1f} km/h")
            
            with col2:
                st.markdown("**GPS Accuracy Analysis**")
                if len(highway_speeds) > 0:
                    highway_acc = df[df['predicted_road_type'] == 1]['gnss_accuracy_m']
                    st.write(f"- Highway avg accuracy: {highway_acc.mean():.1f} m")
                if len(service_speeds) > 0:
                    service_acc = df[df['predicted_road_type'] == 0]['gnss_accuracy_m']
                    st.write(f"- Service road avg accuracy: {service_acc.mean():.1f} m")
            
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.exception(e)
    
    else:
        st.info("👆 Please upload a CSV file or use the sample dataset to get started.")
        
        st.markdown("""
        ### Expected CSV Format:
        
        | timestamp | latitude | longitude | speed_kmph | gnss_accuracy_m |
        |-----------|----------|-----------|------------|-----------------|
        | 2025-11-10 08:00:00 | 12.971602 | 77.594607 | 49.87 | 41.12 |
        | 2025-11-10 08:00:01 | 12.971602 | 77.594612 | 57.83 | 49.19 |
        | ... | ... | ... | ... | ... |
        """)


if __name__ == "__main__":
    main()
