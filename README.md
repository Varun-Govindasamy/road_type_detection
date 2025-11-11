# 🚗 Highway vs Service Road Classification

An AI/ML-based system that classifies whether a vehicle is traveling on a highway or service road using GNSS (GPS) data, even when the signal is weak or inaccurate.

## 📋 Project Overview

This project addresses a critical challenge in location-based systems: distinguishing between highways and parallel service roads when GPS accuracy is compromised. Using **XGBoost machine learning**, the system analyzes vehicle movement patterns, speed profiles, and GPS signal characteristics to make accurate predictions.

### Key Applications
- 🚦 GNSS-based toll collection systems
- 📍 Traffic management and monitoring
- 🗺️ Enhanced navigation systems
- 📊 Vehicle tracking and fleet management

## 🎯 Problem Statement

- GPS signals can be weak, missing, or inaccurate due to tall buildings, tunnels, or weather conditions
- Highways and service roads often run very close to each other
- Small GPS errors can lead to incorrect road identification
- Traditional map-matching alone may not be sufficient

## 💡 Solution Approach

Our system combines:
1. **Feature Engineering**: Extracts meaningful patterns from raw GPS data
   - Speed patterns and acceleration
   - GPS accuracy metrics
   - Temporal features (time of day, day of week)
   - Statistical aggregations over time windows

2. **XGBoost Classification**: Machine learning model that learns to distinguish road types
   - Handles imperfect GPS data
   - Adapts to various driving patterns
   - High accuracy with interpretable results

3. **Interactive Visualization**: Streamlit web interface
   - Upload GPS data (CSV format)
   - Real-time predictions
   - Interactive map with color-coded routes
   - Performance metrics and confidence scores

## 📊 Dataset

The project uses vehicle movement data with the following features:
- `timestamp`: Date and time of GPS reading
- `latitude`: Geographic latitude
- `longitude`: Geographic longitude
- `speed_kmph`: Vehicle speed in km/h
- `gnss_accuracy_m`: GPS accuracy in meters
- `road_type`: Target label (0 = Service Road, 1 = Highway)

## 🛠️ Installation

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory**
   ```bash
   cd aiml_project
   ```

2. **Install dependencies**
   ```bash
   pip install -e .
   ```

   Or install packages individually:
   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn streamlit folium streamlit-folium joblib
   ```

## 🚀 Usage

### Step 1: Train the Model

Run the training script to build the XGBoost model:

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Engineer features from raw GPS data
- Train the XGBoost classifier
- Evaluate model performance
- Save the trained model and artifacts to `models/` directory
- Generate evaluation plots in `results/` directory

**Expected Output:**
- Training and testing accuracy metrics
- Classification report
- Confusion matrix
- ROC curve
- Feature importance analysis

### Step 2: Run the Web Application

Launch the Streamlit interface:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### Step 3: Use the Application

1. **Upload Data**: Click "Browse files" to upload your CSV file, or check "Use sample dataset"
2. **View Predictions**: The model automatically processes and classifies each GPS point
3. **Explore Results**:
   - Interactive map showing the vehicle route (green = highway, blue = service road)
   - Summary statistics and metrics
   - Detailed prediction table with confidence scores
   - Download results as CSV

## 📁 Project Structure

```
aiml_project/
├── dataset/
│   └── Vehicle_Movement_Dataset.csv    # Training data
├── models/                               # Saved model artifacts (generated)
│   ├── xgboost_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
├── results/                              # Evaluation results (generated)
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   └── feature_importance.csv
├── preprocessing.py                      # Data preprocessing and feature engineering
├── train_model.py                        # Model training script
├── app.py                                # Streamlit web application
├── pyproject.toml                        # Project dependencies
├── prd.txt                               # Product requirements document
└── README.md                             # This file
```

## 🎨 Features

### Engineered Features
- **Speed Features**: Rolling averages, standard deviation, acceleration
- **GPS Accuracy Features**: Rolling statistics, accuracy patterns
- **Temporal Features**: Hour, minute, day of week
- **Movement Features**: Position changes, distance traveled
- **Interaction Features**: Speed-accuracy ratios and products
- **Binary Indicators**: High speed flags, low accuracy flags

### Model Configuration
- **Algorithm**: XGBoost Classifier
- **Key Parameters**:
  - 200 estimators
  - Max depth: 6
  - Learning rate: 0.1
  - Early stopping enabled
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC

### Web Interface Features
- 📤 File upload (CSV)
- 🗺️ Interactive map with color-coded routes
- 📊 Real-time performance metrics
- 📈 Confidence scores for each prediction
- 💾 Download results as CSV
- 📉 Statistical analysis of predictions

## 📈 Model Performance

After training, you'll see detailed metrics including:
- **Accuracy**: Overall classification accuracy
- **Precision**: Reliability of highway predictions
- **Recall**: Coverage of actual highway segments
- **F1-Score**: Balanced performance metric
- **ROC-AUC**: Model's discrimination ability

Example outputs are saved in the `results/` directory.

## 🔧 Customization

### Using Your Own Data

Your CSV file should have the following columns:
```csv
timestamp,latitude,longitude,speed_kmph,gnss_accuracy_m
2025-11-10 08:00:00,12.971602,77.594607,49.87,41.12
2025-11-10 08:00:01,12.971602,77.594612,57.83,49.19
```

### Modifying Model Parameters

Edit `train_model.py` to adjust XGBoost hyperparameters:
```python
model = xgb.XGBClassifier(
    n_estimators=200,      # Number of trees
    max_depth=6,           # Tree depth
    learning_rate=0.1,     # Learning rate
    # ... other parameters
)
```

## 📝 Requirements

See `pyproject.toml` for complete dependencies:
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0
- xgboost >= 2.0.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- streamlit >= 1.28.0
- folium >= 0.15.0
- streamlit-folium >= 0.15.0
- joblib >= 1.3.0

## 🤝 Contributing

Feel free to:
- Report issues
- Suggest improvements
- Add new features
- Enhance documentation

## 📄 License

This project is available for educational and research purposes.

## 🙏 Acknowledgments

- XGBoost library for powerful gradient boosting
- Streamlit for easy-to-use web interface
- Folium for interactive mapping
- OpenStreetMap for map tiles

## 📞 Support

For questions or issues:
1. Check the documentation in this README
2. Review the PRD (prd.txt) for detailed requirements
3. Examine the code comments for implementation details

---

**Built with ❤️ using Python, XGBoost, and Streamlit**
