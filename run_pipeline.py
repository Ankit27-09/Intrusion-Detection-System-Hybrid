"""
Complete Pipeline Runner
Executes the entire IDS training and evaluation pipeline
"""

import sys
from pathlib import Path
import time

# Add modules to path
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
    """Run complete pipeline"""
    start_time = time.time()
    
    print_banner("HYBRID IDS PIPELINE - CICIDS2017")
    print("Starting complete training and evaluation pipeline...")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    try:
        # Step 1: Data Loading and Preprocessing
        print_banner("STEP 1: DATA LOADING AND PREPROCESSING")
        loader = CICIDS2017Loader()
        
        # Show download instructions
        loader.download_dataset()
        
        # Load data
        df = loader.load_csv_files()
        
        # Clean data
        df_clean = loader.clean_data(df)
        
        # Preprocess with SMOTE
        X_train, X_test, y_train, y_test = loader.preprocess(df_clean, apply_smote=True)
        
        print("✓ Data preprocessing complete")
        
        # Step 2: Train Random Forest
        print_banner("STEP 2: TRAINING RANDOM FOREST CLASSIFIER")
        rf_trainer = RandomForestTrainer()
        X_train_rf, X_test_rf, y_train_rf, y_test_rf = rf_trainer.load_data()
        rf_trainer.train(X_train_rf, y_train_rf)
        rf_metrics = rf_trainer.evaluate(X_test_rf, y_test_rf)
        
        print("✓ Random Forest training complete")
        
        # Step 3: Train Isolation Forest
        print_banner("STEP 3: TRAINING ISOLATION FOREST")
        if_trainer = IsolationForestTrainer()
        X_train_normal, X_test_if, y_test_if, normal_idx = if_trainer.load_data()
        if_trainer.train(X_train_normal)
        if_metrics = if_trainer.evaluate(X_test_if, y_test_if, normal_idx)
        
        print("✓ Isolation Forest training complete")
        
        # Step 4: Hybrid Evaluation
        print_banner("STEP 4: HYBRID SYSTEM EVALUATION")
        detector = HybridDetector()
        detector.load_models()
        hybrid_metrics = detector.evaluate_hybrid()
        comparison_df = detector.compare_models()
        
        print("✓ Hybrid evaluation complete")
        
        # Step 5: Generate Report
        print_banner("STEP 5: GENERATING FINAL REPORT")
        report_gen = ReportGenerator()
        report_gen.generate_report()
        
        print("✓ Report generation complete")
        
        # Summary
        print_banner("PIPELINE COMPLETE")
        
        elapsed_time = time.time() - start_time
        
        print("📊 FINAL RESULTS SUMMARY")
        print("-" * 80)
        print(f"\n{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 80)
        print(f"{'Random Forest':<20} {rf_metrics['accuracy']:<12.4f} {rf_metrics['precision']:<12.4f} "
              f"{rf_metrics['recall']:<12.4f} {rf_metrics['f1_score']:<12.4f}")
        print(f"{'Isolation Forest':<20} {if_metrics['accuracy']:<12.4f} {if_metrics['precision']:<12.4f} "
              f"{if_metrics['recall']:<12.4f} {if_metrics['f1_score']:<12.4f}")
        print(f"{'Hybrid (RF+IF)':<20} {hybrid_metrics['accuracy']:<12.4f} {hybrid_metrics['precision']:<12.4f} "
              f"{hybrid_metrics['recall']:<12.4f} {hybrid_metrics['f1_score']:<12.4f}")
        print("-" * 80)
        
        print("\n📁 GENERATED ARTIFACTS:")
        print("  ✓ models/rf_model.pkl")
        print("  ✓ models/if_model.pkl")
        print("  ✓ evaluation/rf_confusion_matrix.png")
        print("  ✓ evaluation/if_confusion_matrix.png")
        print("  ✓ evaluation/model_comparison.png")
        print("  ✓ evaluation/model_comparison.csv")
        print("  ✓ evaluation/final_combined_report.pdf")
        print("  ✓ evaluation/*_metrics.json")
        
        print(f"\n⏱️  Total execution time: {elapsed_time:.2f} seconds")
        print(f"🎉 Pipeline completed successfully!")
        
        print("\n🚀 NEXT STEPS:")
        print("  1. Review the report: evaluation/final_combined_report.pdf")
        print("  2. Launch UI: streamlit run ui/app.py")
        print("  3. Test predictions: python hybrid/hybrid_prediction.py")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
