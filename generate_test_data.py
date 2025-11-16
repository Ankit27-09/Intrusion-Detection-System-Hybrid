"""
Generate test data for UI testing
Creates a CSV file with the correct number of features
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path


def generate_test_data():
    """Generate test data matching the trained model's features"""
    
    print("Generating test data...")
    
    # Load scaler to get correct number of features
    try:
        scaler = joblib.load('data/scaler.pkl')
        n_features = scaler.n_features_in_
        print(f"Model expects {n_features} features")
    except FileNotFoundError:
        print("Error: Scaler not found. Please train models first.")
        print("Run: python run_pipeline_lite.py")
        return
    
    # Load test data if available
    try:
        X_test = np.load('data/X_test.npy')
        print(f"Loaded {len(X_test)} test samples")
        
        # Take first 100 samples
        test_samples = X_test[:100]
        
    except FileNotFoundError:
        print("Test data not found. Generating random samples...")
        test_samples = np.random.randn(100, n_features)
    
    # Create DataFrame
    feature_names = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(test_samples, columns=feature_names)
    
    # Save to CSV
    output_file = 'test_traffic_data.csv'
    df.to_csv(output_file, index=False)
    
    print(f"\n✓ Test data saved to: {output_file}")
    print(f"  - Samples: {len(df)}")
    print(f"  - Features: {df.shape[1]}")
    print("\nYou can now upload this file in the Streamlit UI for batch prediction!")


if __name__ == '__main__':
    generate_test_data()
