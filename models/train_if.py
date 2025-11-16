"""
Isolation Forest Training
Unsupervised learning for unknown attack detection
"""

import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import time


class IsolationForestTrainer:
    """Train and evaluate Isolation Forest for anomaly detection"""
    
    def __init__(self, model_dir='models', eval_dir='evaluation'):
        self.model_dir = Path(model_dir)
        self.eval_dir = Path(eval_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.eval_dir.mkdir(exist_ok=True)
        self.model = None
        
    def load_data(self):
        """Load preprocessed data"""
        print("Loading preprocessed data...")
        
        data_dir = Path('data')
        X_train = np.load(data_dir / 'X_train.npy')
        X_test = np.load(data_dir / 'X_test.npy')
        y_train = np.load(data_dir / 'y_train.npy')
        y_test = np.load(data_dir / 'y_test.npy')
        
        # For Isolation Forest, train only on normal traffic (label 0 typically)
        label_encoder = joblib.load(data_dir / 'label_encoder.pkl')
        
        # Find normal traffic index
        try:
            normal_idx = list(label_encoder.classes_).index('BENIGN')
        except ValueError:
            normal_idx = 0  # Fallback
        
        # Filter normal traffic for training
        normal_mask = y_train == normal_idx
        X_train_normal = X_train[normal_mask]
        
        print(f"Normal traffic samples for training: {X_train_normal.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")
        
        return X_train_normal, X_test, y_test, normal_idx
    
    def train(self, X_train_normal):
        """Train Isolation Forest model"""
        print("\n" + "=" * 60)
        print("Training Isolation Forest")
        print("=" * 60)
        
        start_time = time.time()
        
        self.model = IsolationForest(
            n_estimators=100,
            contamination=0.1,
            max_samples='auto',
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        
        self.model.fit(X_train_normal)
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time:.2f} seconds")
        
        # Save model
        model_path = self.model_dir / 'if_model.pkl'
        joblib.dump(self.model, model_path)
        print(f"Model saved to: {model_path}")
        
        return training_time
    
    def evaluate(self, X_test, y_test, normal_idx):
        """Evaluate model performance"""
        print("\n" + "=" * 60)
        print("Evaluating Isolation Forest Model")
        print("=" * 60)
        
        # Predictions: 1 = normal, -1 = anomaly
        y_pred_if = self.model.predict(X_test)
        
        # Get anomaly scores
        anomaly_scores = self.model.score_samples(X_test)
        
        # Convert to binary: 0 = normal, 1 = anomaly
        y_pred_binary = (y_pred_if == -1).astype(int)
        y_true_binary = (y_test != normal_idx).astype(int)
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        accuracy = accuracy_score(y_true_binary, y_pred_binary)
        precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        
        # Calculate False Positive Rate
        cm = confusion_matrix(y_true_binary, y_pred_binary)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        metrics = {
            'model': 'Isolation Forest',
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
        
        # Save metrics
        with open(self.eval_dir / 'if_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        # Save anomaly scores
        np.save(self.eval_dir / 'anomaly_scores.npy', anomaly_scores)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_true_binary, y_pred_binary)
        
        # Plot anomaly score distribution
        self.plot_anomaly_scores(anomaly_scores, y_true_binary)
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                   xticklabels=['Normal', 'Anomaly'],
                   yticklabels=['Normal', 'Anomaly'],
                   cbar_kws={'label': 'Count'})
        
        plt.title('Isolation Forest - Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(self.eval_dir / 'if_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrix saved to: {self.eval_dir / 'if_confusion_matrix.png'}")
    
    def plot_anomaly_scores(self, scores, y_true):
        """Plot anomaly score distribution"""
        plt.figure(figsize=(12, 6))
        
        # Separate scores by class
        normal_scores = scores[y_true == 0]
        anomaly_scores = scores[y_true == 1]
        
        plt.hist(normal_scores, bins=50, alpha=0.6, label='Normal', color='green')
        plt.hist(anomaly_scores, bins=50, alpha=0.6, label='Anomaly', color='red')
        
        plt.title('Anomaly Score Distribution', fontsize=16, fontweight='bold')
        plt.xlabel('Anomaly Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.legend()
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.eval_dir / 'anomaly_score_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Anomaly score distribution saved to: {self.eval_dir / 'anomaly_score_distribution.png'}")


if __name__ == '__main__':
    trainer = IsolationForestTrainer()
    
    # Load data
    X_train_normal, X_test, y_test, normal_idx = trainer.load_data()
    
    # Train model
    trainer.train(X_train_normal)
    
    # Evaluate model
    metrics = trainer.evaluate(X_test, y_test, normal_idx)
    
    print("\n" + "=" * 60)
    print("Isolation Forest Training Complete!")
    print("=" * 60)
