"""
Hybrid Prediction Module
Real-time prediction using trained hybrid model
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path


class HybridPredictor:
    """Real-time hybrid prediction"""
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.rf_model = joblib.load(self.model_dir / 'rf_model.pkl')
        self.if_model = joblib.load(self.model_dir / 'if_model.pkl')
        self.scaler = joblib.load(Path('data') / 'scaler.pkl')
        self.label_encoder = joblib.load(Path('data') / 'label_encoder.pkl')
    
    def predict_single(self, features):
        """
        Predict single network traffic sample
        
        Args:
            features: dict or array of network traffic features
        
        Returns:
            dict with prediction results
        """
        # Convert to array if dict
        if isinstance(features, dict):
            features = np.array(list(features.values())).reshape(1, -1)
        elif isinstance(features, (list, np.ndarray)):
            features = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # RF prediction
        rf_pred = self.rf_model.predict(features_scaled)[0]
        rf_label = self.label_encoder.inverse_transform([rf_pred])[0]
        rf_proba = self.rf_model.predict_proba(features_scaled)[0]
        
        # IF prediction
        if_pred = self.if_model.predict(features_scaled)[0]
        if_score = self.if_model.score_samples(features_scaled)[0]
        
        # Hybrid logic
        if rf_label == 'BENIGN' and if_pred == -1:
            final_prediction = 'Unknown Attack'
            confidence = abs(if_score)
        else:
            final_prediction = rf_label
            confidence = rf_proba.max()
        
        return {
            'final_prediction': final_prediction,
            'confidence': float(confidence),
            'rf_prediction': rf_label,
            'rf_probabilities': {cls: float(prob) for cls, prob in zip(self.label_encoder.classes_, rf_proba)},
            'if_prediction': 'Normal' if if_pred == 1 else 'Anomaly',
            'if_anomaly_score': float(if_score)
        }
    
    def predict_batch(self, features_df):
        """
        Predict batch of network traffic samples
        
        Args:
            features_df: DataFrame with network traffic features
        
        Returns:
            DataFrame with predictions
        """
        # Scale features
        features_scaled = self.scaler.transform(features_df)
        
        # RF predictions
        rf_pred = self.rf_model.predict(features_scaled)
        rf_labels = self.label_encoder.inverse_transform(rf_pred)
        
        # IF predictions
        if_pred = self.if_model.predict(features_scaled)
        if_scores = self.if_model.score_samples(features_scaled)
        
        # Hybrid logic
        hybrid_pred = []
        for rf_label, if_label in zip(rf_labels, if_pred):
            if rf_label == 'BENIGN' and if_label == -1:
                hybrid_pred.append('Unknown Attack')
            else:
                hybrid_pred.append(rf_label)
        
        # Create results DataFrame
        results = pd.DataFrame({
            'hybrid_prediction': hybrid_pred,
            'rf_prediction': rf_labels,
            'if_prediction': ['Normal' if p == 1 else 'Anomaly' for p in if_pred],
            'if_anomaly_score': if_scores
        })
        
        return results


if __name__ == '__main__':
    # Example usage
    predictor = HybridPredictor()
    
    # Load test data
    X_test = np.load('data/X_test.npy')
    
    # Predict first sample
    result = predictor.predict_single(X_test[0])
    
    print("Single Prediction Result:")
    print(f"Final Prediction: {result['final_prediction']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"RF Prediction: {result['rf_prediction']}")
    print(f"IF Prediction: {result['if_prediction']}")
    print(f"IF Anomaly Score: {result['if_anomaly_score']:.4f}")
