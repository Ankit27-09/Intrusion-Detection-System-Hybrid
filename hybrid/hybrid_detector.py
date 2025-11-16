"""
Hybrid Detection System
Combines Random Forest and Isolation Forest for comprehensive threat detection
"""

import numpy as np
import joblib
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class HybridDetector:
    """Hybrid IDS combining RF and IF"""
    
    def __init__(self, model_dir='models', eval_dir='evaluation'):
        self.model_dir = Path(model_dir)
        self.eval_dir = Path(eval_dir)
        self.rf_model = None
        self.if_model = None
        self.label_encoder = None
        self.scaler = None
        
    def load_models(self):
        """Load trained models"""
        print("Loading models...")
        
        self.rf_model = joblib.load(self.model_dir / 'rf_model.pkl')
        self.if_model = joblib.load(self.model_dir / 'if_model.pkl')
        self.label_encoder = joblib.load(Path('data') / 'label_encoder.pkl')
        self.scaler = joblib.load(Path('data') / 'scaler.pkl')
        
        print("Models loaded successfully")
    
    def predict_hybrid(self, X):
        """
        Hybrid prediction logic:
        - RF predicts attack type
        - IF detects anomalies
        - If RF says Normal but IF says Anomaly → Unknown Attack
        """
        # RF prediction
        rf_pred = self.rf_model.predict(X)
        rf_pred_labels = self.label_encoder.inverse_transform(rf_pred)
        
        # IF prediction (1 = normal, -1 = anomaly)
        if_pred = self.if_model.predict(X)
        
        # Hybrid logic
        hybrid_pred = []
        for rf_label, if_label in zip(rf_pred_labels, if_pred):
            if rf_label == 'BENIGN' and if_label == -1:
                hybrid_pred.append('Unknown Attack')
            else:
                hybrid_pred.append(rf_label)
        
        return np.array(hybrid_pred), rf_pred_labels, if_pred
    
    def evaluate_hybrid(self):
        """Evaluate hybrid system"""
        print("\n" + "=" * 60)
        print("Evaluating Hybrid Detection System")
        print("=" * 60)
        
        # Load test data
        data_dir = Path('data')
        X_test = np.load(data_dir / 'X_test.npy')
        y_test = np.load(data_dir / 'y_test.npy')
        
        # Get predictions
        hybrid_pred, rf_pred, if_pred = self.predict_hybrid(X_test)
        
        # Convert y_test to labels
        y_test_labels = self.label_encoder.inverse_transform(y_test)
        
        # For hybrid evaluation, treat "Unknown Attack" as attack
        hybrid_pred_eval = np.where(hybrid_pred == 'Unknown Attack', 'Attack', hybrid_pred)
        y_test_eval = np.where(y_test_labels == 'BENIGN', 'BENIGN', 'Attack')
        
        # Calculate metrics
        accuracy = accuracy_score(y_test_eval, hybrid_pred_eval)
        precision = precision_score(y_test_eval, hybrid_pred_eval, average='weighted', zero_division=0)
        recall = recall_score(y_test_eval, hybrid_pred_eval, average='weighted', zero_division=0)
        f1 = f1_score(y_test_eval, hybrid_pred_eval, average='weighted', zero_division=0)
        
        # Calculate FPR
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test_eval, hybrid_pred_eval)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        else:
            fpr = 0.0
        
        metrics = {
            'model': 'Hybrid (RF + IF)',
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'false_positive_rate': float(fpr)
        }
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"False Positive Rate: {fpr:.4f}")
        
        # Count unknown attacks detected
        unknown_count = np.sum(hybrid_pred == 'Unknown Attack')
        print(f"\nUnknown attacks detected: {unknown_count}")
        
        # Save metrics
        with open(self.eval_dir / 'hybrid_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        return metrics
    
    def compare_models(self):
        """Generate comparison table and plots"""
        print("\n" + "=" * 60)
        print("Model Comparison")
        print("=" * 60)
        
        # Load all metrics
        with open(self.eval_dir / 'rf_metrics.json', 'r') as f:
            rf_metrics = json.load(f)
        
        with open(self.eval_dir / 'if_metrics.json', 'r') as f:
            if_metrics = json.load(f)
        
        with open(self.eval_dir / 'hybrid_metrics.json', 'r') as f:
            hybrid_metrics = json.load(f)
        
        # Create comparison table
        import pandas as pd
        
        comparison_df = pd.DataFrame([rf_metrics, if_metrics, hybrid_metrics])
        comparison_df = comparison_df[['model', 'accuracy', 'precision', 'recall', 'f1_score', 'false_positive_rate']]
        
        print("\n" + comparison_df.to_string(index=False))
        
        # Save to CSV
        comparison_df.to_csv(self.eval_dir / 'model_comparison.csv', index=False)
        
        # Plot comparison
        self.plot_comparison(comparison_df)
        
        return comparison_df
    
    def plot_comparison(self, df):
        """Plot model comparison"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            values = df[metric].values
            models = df['model'].values
            
            bars = ax.bar(models, values, color=['#2E86AB', '#A23B72', '#F18F01'])
            ax.set_title(metric.replace('_', ' ').title(), fontsize=14, fontweight='bold')
            ax.set_ylabel('Score', fontsize=11)
            ax.set_ylim([0, 1.1])
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontweight='bold')
            
            ax.tick_params(axis='x', rotation=15)
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig(self.eval_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\nComparison plot saved to: {self.eval_dir / 'model_comparison.png'}")


if __name__ == '__main__':
    detector = HybridDetector()
    
    # Load models
    detector.load_models()
    
    # Evaluate hybrid system
    detector.evaluate_hybrid()
    
    # Compare all models
    detector.compare_models()
    
    print("\n" + "=" * 60)
    print("Hybrid Detection System Evaluation Complete!")
    print("=" * 60)
