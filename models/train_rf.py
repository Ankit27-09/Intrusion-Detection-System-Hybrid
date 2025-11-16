"""
Random Forest Classifier Training
Supervised learning for known attack detection
"""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import time


class RandomForestTrainer:
    """Train and evaluate Random Forest classifier"""
    
    def __init__(self, model_dir='models', eval_dir='evaluation'):
        self.model_dir = Path(model_dir)
        self.eval_dir = Path(eval_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.eval_dir.mkdir(exist_ok=True)
        self.model = None
        self.label_encoder = None
        
    def load_data(self):
        """Load preprocessed data"""
        print("Loading preprocessed data...")
        
        data_dir = Path('data')
        X_train = np.load(data_dir / 'X_train.npy')
        X_test = np.load(data_dir / 'X_test.npy')
        y_train = np.load(data_dir / 'y_train.npy')
        y_test = np.load(data_dir / 'y_test.npy')
        self.label_encoder = joblib.load(data_dir / 'label_encoder.pkl')
        
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Test samples: {X_test.shape[0]}")
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train):
        """Train Random Forest model"""
        print("\n" + "=" * 60)
        print("Training Random Forest Classifier")
        print("=" * 60)
        
        start_time = time.time()
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        
        self.model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time:.2f} seconds")
        
        # Save model
        model_path = self.model_dir / 'rf_model.pkl'
        joblib.dump(self.model, model_path)
        print(f"Model saved to: {model_path}")
        
        return training_time
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        print("\n" + "=" * 60)
        print("Evaluating Random Forest Model")
        print("=" * 60)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Calculate False Positive Rate
        cm = confusion_matrix(y_test, y_pred)
        fp = cm.sum(axis=0) - np.diag(cm)
        tn = cm.sum() - (cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm))
        fpr = fp.sum() / (fp.sum() + tn.sum())
        
        metrics = {
            'model': 'Random Forest',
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
        
        # Classification report
        print("\n" + "=" * 60)
        print("Classification Report")
        print("=" * 60)
        target_names = self.label_encoder.classes_
        report = classification_report(y_test, y_pred, target_names=target_names)
        print(report)
        
        # Save metrics
        with open(self.eval_dir / 'rf_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=4)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(y_test, y_pred, target_names)
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names,
                   cbar_kws={'label': 'Count'})
        
        plt.title('Random Forest - Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(self.eval_dir / 'rf_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrix saved to: {self.eval_dir / 'rf_confusion_matrix.png'}")


if __name__ == '__main__':
    trainer = RandomForestTrainer()
    
    # Load data
    X_train, X_test, y_train, y_test = trainer.load_data()
    
    # Train model
    trainer.train(X_train, y_train)
    
    # Evaluate model
    metrics = trainer.evaluate(X_test, y_test)
    
    print("\n" + "=" * 60)
    print("Random Forest Training Complete!")
    print("=" * 60)
