"""
System Test Script
Quick test to verify installation and functionality
"""

import sys
from pathlib import Path
import numpy as np

def test_imports():
    """Test if all required packages are installed"""
    print("Testing package imports...")
    
    try:
        import numpy
        print("✓ numpy")
    except ImportError:
        print("✗ numpy - FAILED")
        return False
    
    try:
        import pandas
        print("✓ pandas")
    except ImportError:
        print("✗ pandas - FAILED")
        return False
    
    try:
        import sklearn
        print("✓ scikit-learn")
    except ImportError:
        print("✗ scikit-learn - FAILED")
        return False
    
    try:
        import imblearn
        print("✓ imbalanced-learn")
    except ImportError:
        print("✗ imbalanced-learn - FAILED")
        return False
    
    try:
        import matplotlib
        print("✓ matplotlib")
    except ImportError:
        print("✗ matplotlib - FAILED")
        return False
    
    try:
        import seaborn
        print("✓ seaborn")
    except ImportError:
        print("✗ seaborn - FAILED")
        return False
    
    try:
        import streamlit
        print("✓ streamlit")
    except ImportError:
        print("✗ streamlit - FAILED")
        return False
    
    try:
        import joblib
        print("✓ joblib")
    except ImportError:
        print("✗ joblib - FAILED")
        return False
    
    print("\n✓ All packages imported successfully!\n")
    return True


def test_modules():
    """Test if project modules can be imported"""
    print("Testing project modules...")
    
    try:
        from preprocessing.data_loader import CICIDS2017Loader
        print("✓ preprocessing.data_loader")
    except ImportError as e:
        print(f"✗ preprocessing.data_loader - FAILED: {e}")
        return False
    
    try:
        from models.train_rf import RandomForestTrainer
        print("✓ models.train_rf")
    except ImportError as e:
        print(f"✗ models.train_rf - FAILED: {e}")
        return False
    
    try:
        from models.train_if import IsolationForestTrainer
        print("✓ models.train_if")
    except ImportError as e:
        print(f"✗ models.train_if - FAILED: {e}")
        return False
    
    try:
        from hybrid.hybrid_detector import HybridDetector
        print("✓ hybrid.hybrid_detector")
    except ImportError as e:
        print(f"✗ hybrid.hybrid_detector - FAILED: {e}")
        return False
    
    print("\n✓ All project modules imported successfully!\n")
    return True


def test_directories():
    """Test if required directories exist"""
    print("Testing directory structure...")
    
    required_dirs = [
        'data',
        'preprocessing',
        'models',
        'hybrid',
        'evaluation',
        'ui'
    ]
    
    all_exist = True
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists():
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ {dir_name}/ - MISSING")
            all_exist = False
    
    if all_exist:
        print("\n✓ All directories exist!\n")
    else:
        print("\n✗ Some directories are missing\n")
    
    return all_exist


def test_sample_data():
    """Test sample data generation"""
    print("Testing sample data generation...")
    
    try:
        from preprocessing.data_loader import CICIDS2017Loader
        
        loader = CICIDS2017Loader()
        df = loader._create_sample_dataset()
        
        print(f"✓ Generated {len(df)} sample records")
        print(f"✓ Features: {df.shape[1] - 1}")  # -1 for label column
        print(f"✓ Classes: {df['Label'].nunique()}")
        
        print("\n✓ Sample data generation successful!\n")
        return True
        
    except Exception as e:
        print(f"✗ Sample data generation failed: {e}\n")
        return False


def test_model_training():
    """Test if models can be trained on sample data"""
    print("Testing model training (this may take a minute)...")
    
    try:
        from preprocessing.data_loader import CICIDS2017Loader
        from sklearn.ensemble import RandomForestClassifier, IsolationForest
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        
        # Generate sample data
        loader = CICIDS2017Loader()
        df = loader._create_sample_dataset()
        
        # Prepare data
        X = df.drop('Label', axis=1)
        y = df['Label']
        
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Test Random Forest
        print("  Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        rf.fit(X_train_scaled, y_train)
        rf_score = rf.score(X_test_scaled, y_test)
        print(f"  ✓ RF Accuracy: {rf_score:.2%}")
        
        # Test Isolation Forest
        print("  Training Isolation Forest...")
        normal_mask = y_train == 0
        X_train_normal = X_train_scaled[normal_mask]
        
        iso = IsolationForest(n_estimators=10, random_state=42)
        iso.fit(X_train_normal)
        iso_pred = iso.predict(X_test_scaled)
        print(f"  ✓ IF Predictions: {len(iso_pred)}")
        
        print("\n✓ Model training successful!\n")
        return True
        
    except Exception as e:
        print(f"✗ Model training failed: {e}\n")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("HYBRID IDS - SYSTEM TEST")
    print("=" * 60)
    print()
    
    results = []
    
    # Test 1: Package imports
    results.append(("Package Imports", test_imports()))
    
    # Test 2: Module imports
    results.append(("Module Imports", test_modules()))
    
    # Test 3: Directory structure
    results.append(("Directory Structure", test_directories()))
    
    # Test 4: Sample data generation
    results.append(("Sample Data Generation", test_sample_data()))
    
    # Test 5: Model training
    results.append(("Model Training", test_model_training()))
    
    # Summary
    print("=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:<30} {status}")
    
    print("=" * 60)
    
    all_passed = all(result[1] for result in results)
    
    if all_passed:
        print("\n🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("  1. Run: python run_pipeline.py")
        print("  2. Launch UI: streamlit run ui/app.py")
        return 0
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
        print("\nTroubleshooting:")
        print("  1. Ensure all dependencies are installed: pip install -r requirements.txt")
        print("  2. Check Python version: python --version (should be 3.8+)")
        print("  3. Verify directory structure")
        return 1


if __name__ == '__main__':
    sys.exit(main())
