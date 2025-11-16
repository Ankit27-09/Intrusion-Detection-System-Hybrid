"""
Lightweight Pipeline Runner
For systems with limited memory (< 8GB RAM)
"""

import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).parent))

from preprocessing.data_loader import CICIDS2017Loader
from models.train_rf import RandomForestTrainer
from models.train_if import IsolationForestTrainer
from hybrid.hybrid_detector import HybridDetector
from evaluation.generate_report import ReportGenerator


def print_banner(text):
    """Print formatted banner"""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def main():
    """Run lightweight pipeline"""
    start_time = time.time()
    
    print_banner("HYBRID IDS PIPELINE - LITE VERSION")
    print("Optimized for systems with limited memory")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        # Step 1: Data Loading and Preprocessing (WITHOUT SMOTE)
        print_banner("STEP 1: DATA LOADING AND PREPROCESSING")
        loader = CICIDS2017Loader()
        
        # Load data
        df = loader.load_csv_files()
        
        # Clean data
        df_clean = loader.clean_data(df)
        
        # Limit dataset size for memory efficiency
        if len(df_clean) > 10000:
            print(f"Dataset too large ({len(df_clean)} samples). Sampling 10000 records...")
            df_clean = df_clean.sample(n=10000, random_state=42)
        
        # Preprocess WITHOUT SMOTE to save memory
        print("Note: Running without SMOTE to conserve memory")
        X_train, X_test, y_train, y_test = loader.preprocess(df_clean, apply_smote=False)
        
        print("✓ Data preprocessing complete")
        
        # Step 2: Train Random Forest (with reduced parameters)
        print_banner("STEP 2: TRAINING RANDOM FOREST CLASSIFIER")
        rf_trainer = RandomForestTrainer()
        X_train_rf, X_test_rf, y_train_rf, y_test_rf = rf_trainer.load_data()
        
        # Reduce model complexity for memory
        print("Using reduced model complexity for memory efficiency...")
        from sklearn.ensemble import RandomForestClassifier
        import joblib
        
        rf_model = RandomForestClassifier(
            n_estimators=50,  # Reduced from 100
            max_depth=15,     # Reduced from 20
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=2,  # Limit parallel jobs
            verbose=1
        )
        
        rf_model.fit(X_train_rf, y_train_rf)
        joblib.dump(rf_model, Path('models') / 'rf_model.pkl')
        
        # Quick evaluation
        from sklearn.metrics import accuracy_score
        y_pred = rf_model.predict(X_test_rf)
        accuracy = accuracy_score(y_test_rf, y_pred)
        print(f"RF Accuracy: {accuracy:.4f}")
        
        print("✓ Random Forest training complete")
        
        # Step 3: Train Isolation Forest
        print_banner("STEP 3: TRAINING ISOLATION FOREST")
        if_trainer = IsolationForestTrainer()
        X_train_normal, X_test_if, y_test_if, normal_idx = if_trainer.load_data()
        
        # Reduce model complexity
        from sklearn.ensemble import IsolationForest
        
        if_model = IsolationForest(
            n_estimators=50,  # Reduced from 100
            contamination=0.1,
            max_samples='auto',
            random_state=42,
            n_jobs=2,
            verbose=1
        )
        
        if_model.fit(X_train_normal)
        joblib.dump(if_model, Path('models') / 'if_model.pkl')
        
        print("✓ Isolation Forest training complete")
        
        # Step 4: Quick Evaluation
        print_banner("STEP 4: EVALUATION")
        print("Generating basic metrics...")
        
        # Create basic metrics
        import json
        
        rf_metrics = {
            'model': 'Random Forest',
            'accuracy': float(accuracy),
            'note': 'Lite version - reduced complexity'
        }
        
        eval_dir = Path('evaluation')
        eval_dir.mkdir(exist_ok=True)
        
        with open(eval_dir / 'rf_metrics.json', 'w') as f:
            json.dump(rf_metrics, f, indent=4)
        
        print("✓ Basic evaluation complete")
        
        # Summary
        print_banner("PIPELINE COMPLETE")
        
        elapsed_time = time.time() - start_time
        
        print("📊 RESULTS SUMMARY")
        print("-" * 80)
        print(f"Random Forest Accuracy: {accuracy:.4f}")
        print(f"Models saved in: models/")
        print(f"Total execution time: {elapsed_time:.2f} seconds")
        
        print("\n🚀 NEXT STEPS:")
        print("  1. Launch UI: streamlit run ui/app.py")
        print("  2. For full evaluation, run: python run_pipeline.py (requires more RAM)")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
