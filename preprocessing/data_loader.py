"""
Data Loader and Preprocessor for CICIDS2017 Dataset
Handles downloading, loading, cleaning, and preprocessing
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

class CICIDS2017Loader:
    """Load and preprocess CICIDS2017 dataset"""
    
    def __init__(self, data_dir='data'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def download_dataset(self):
        """
        Download CICIDS2017 dataset
        Note: Due to size, users should manually download from:
        https://www.unb.ca/cic/datasets/ids-2017.html
        or use Kaggle API
        """
        print("=" * 60)
        print("CICIDS2017 Dataset Download Instructions")
        print("=" * 60)
        print("\nOption 1: Manual Download")
        print("Visit: https://www.unb.ca/cic/datasets/ids-2017.html")
        print(f"Extract CSV files to: {self.data_dir.absolute()}/")
        print("\nOption 2: Kaggle")
        print("kaggle datasets download -d cicdataset/cicids2017")
        print(f"Extract to: {self.data_dir.absolute()}/")
        print("=" * 60)
        
    def load_csv_files(self):
        """Load all CSV files from data directory"""
        try:
            csv_files = list(self.data_dir.glob('*.csv'))
            
            if not csv_files:
                print(f"No CSV files found in {self.data_dir}")
                print("Creating sample dataset for demonstration...")
                return self._create_sample_dataset()
            
            print(f"Found {len(csv_files)} CSV files")
            dfs = []
            
            for file in csv_files:
                print(f"Loading {file.name}...")
                df = pd.read_csv(file, encoding='utf-8', low_memory=False)
                dfs.append(df)
            
            # Concatenate all dataframes
            combined_df = pd.concat(dfs, ignore_index=True)
            print(f"\nTotal records loaded: {len(combined_df)}")
            
            return combined_df
            
        except Exception as e:
            print(f"Error loading CSV files: {e}")
            print("Creating sample dataset for demonstration...")
            return self._create_sample_dataset()
    
    def _create_sample_dataset(self):
        """Create sample dataset for demonstration purposes"""
        np.random.seed(42)
        n_samples = 5000  # Reduced for memory efficiency
        
        # Create synthetic network traffic features
        data = {
            'Flow Duration': np.random.randint(0, 1000000, n_samples),
            'Total Fwd Packets': np.random.randint(0, 100, n_samples),
            'Total Backward Packets': np.random.randint(0, 100, n_samples),
            'Total Length of Fwd Packets': np.random.randint(0, 50000, n_samples),
            'Total Length of Bwd Packets': np.random.randint(0, 50000, n_samples),
            'Fwd Packet Length Max': np.random.randint(0, 1500, n_samples),
            'Fwd Packet Length Min': np.random.randint(0, 100, n_samples),
            'Fwd Packet Length Mean': np.random.uniform(0, 500, n_samples),
            'Fwd Packet Length Std': np.random.uniform(0, 200, n_samples),
            'Bwd Packet Length Max': np.random.randint(0, 1500, n_samples),
            'Bwd Packet Length Min': np.random.randint(0, 100, n_samples),
            'Bwd Packet Length Mean': np.random.uniform(0, 500, n_samples),
            'Bwd Packet Length Std': np.random.uniform(0, 200, n_samples),
            'Flow Bytes/s': np.random.uniform(0, 100000, n_samples),
            'Flow Packets/s': np.random.uniform(0, 1000, n_samples),
            'Flow IAT Mean': np.random.uniform(0, 10000, n_samples),
            'Flow IAT Std': np.random.uniform(0, 5000, n_samples),
            'Flow IAT Max': np.random.randint(0, 50000, n_samples),
            'Flow IAT Min': np.random.randint(0, 1000, n_samples),
            'Fwd IAT Total': np.random.randint(0, 100000, n_samples),
            'Fwd IAT Mean': np.random.uniform(0, 10000, n_samples),
            'Fwd IAT Std': np.random.uniform(0, 5000, n_samples),
            'Fwd IAT Max': np.random.randint(0, 50000, n_samples),
            'Fwd IAT Min': np.random.randint(0, 1000, n_samples),
            'Bwd IAT Total': np.random.randint(0, 100000, n_samples),
            'Bwd IAT Mean': np.random.uniform(0, 10000, n_samples),
            'Bwd IAT Std': np.random.uniform(0, 5000, n_samples),
            'Bwd IAT Max': np.random.randint(0, 50000, n_samples),
            'Bwd IAT Min': np.random.randint(0, 1000, n_samples),
        }
        
        # Create labels with class imbalance
        labels = np.random.choice(
            ['BENIGN', 'DoS', 'DDoS', 'PortScan', 'Bot', 'Web Attack', 'Brute Force'],
            size=n_samples,
            p=[0.7, 0.1, 0.08, 0.05, 0.03, 0.02, 0.02]
        )
        
        df = pd.DataFrame(data)
        df['Label'] = labels
        
        print(f"Created sample dataset with {n_samples} records")
        return df
    
    def clean_data(self, df):
        """Clean and prepare dataset"""
        print("\n" + "=" * 60)
        print("Data Cleaning")
        print("=" * 60)
        
        # Store original shape
        original_shape = df.shape
        print(f"Original shape: {original_shape}")
        
        # Standardize column names
        df.columns = df.columns.str.strip()
        
        # Handle infinite values
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # Drop columns with all NaN
        df.dropna(axis=1, how='all', inplace=True)
        
        # Fill remaining NaN with 0 (common for network traffic)
        df.fillna(0, inplace=True)
        
        # Remove duplicate rows
        df.drop_duplicates(inplace=True)
        
        print(f"After cleaning: {df.shape}")
        print(f"Removed {original_shape[0] - df.shape[0]} rows")
        print(f"Removed {original_shape[1] - df.shape[1]} columns")
        
        return df
    
    def visualize_class_distribution(self, y, title, save_path):
        """Visualize class distribution"""
        plt.figure(figsize=(12, 6))
        
        # Count plot
        class_counts = pd.Series(y).value_counts()
        sns.barplot(x=class_counts.index, y=class_counts.values, palette='viridis')
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Attack Type', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        
        # Add count labels on bars
        for i, v in enumerate(class_counts.values):
            plt.text(i, v + max(class_counts.values) * 0.01, str(v), 
                    ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved visualization: {save_path}")
        print(f"\nClass distribution:\n{class_counts}")
    
    def preprocess(self, df, apply_smote=False):
        """Complete preprocessing pipeline"""
        print("\n" + "=" * 60)
        print("Preprocessing Pipeline")
        print("=" * 60)
        
        # Separate features and labels
        if 'Label' not in df.columns:
            raise ValueError("'Label' column not found in dataset")
        
        X = df.drop('Label', axis=1)
        y = df['Label']
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Save label encoder
        joblib.dump(self.label_encoder, self.data_dir / 'label_encoder.pkl')
        print(f"Label classes: {self.label_encoder.classes_}")
        
        # Select only numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols]
        
        print(f"Features: {X_numeric.shape[1]}")
        print(f"Samples: {X_numeric.shape[0]}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_numeric, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # Visualize before SMOTE
        eval_dir = Path('evaluation')
        eval_dir.mkdir(exist_ok=True)
        
        y_train_labels_before = self.label_encoder.inverse_transform(y_train)
        self.visualize_class_distribution(
            y_train_labels_before,
            'Class Distribution Before SMOTE',
            eval_dir / 'class_distribution_before_smote.png'
        )
        
        # Apply SMOTE if requested
        if apply_smote:
            from imblearn.over_sampling import SMOTE
            print("\nApplying SMOTE...")
            
            # Check if dataset is too large for SMOTE
            if X_train.shape[0] > 50000:
                print(f"Warning: Dataset too large ({X_train.shape[0]} samples). Using sampling strategy to limit memory usage.")
                # Use sampling_strategy to limit oversampling
                smote = SMOTE(random_state=42, k_neighbors=3, sampling_strategy='not majority')
            else:
                smote = SMOTE(random_state=42, k_neighbors=min(5, X_train.shape[0] // 10))
            
            try:
                X_train, y_train = smote.fit_resample(X_train, y_train)
            except MemoryError:
                print("Warning: Not enough memory for SMOTE. Proceeding without SMOTE.")
                print("Consider reducing dataset size or increasing system RAM.")
                apply_smote = False
            
            if apply_smote:  # Only visualize if SMOTE was actually applied
                y_train_labels_after = self.label_encoder.inverse_transform(y_train)
                self.visualize_class_distribution(
                    y_train_labels_after,
                    'Class Distribution After SMOTE',
                    eval_dir / 'class_distribution_after_smote.png'
                )
        
        # Normalize features
        print("\nNormalizing features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Save scaler
        joblib.dump(self.scaler, self.data_dir / 'scaler.pkl')
        
        # Save processed data
        np.save(self.data_dir / 'X_train.npy', X_train_scaled)
        np.save(self.data_dir / 'X_test.npy', X_test_scaled)
        np.save(self.data_dir / 'y_train.npy', y_train)
        np.save(self.data_dir / 'y_test.npy', y_test)
        
        print(f"\nFinal training set: {X_train_scaled.shape}")
        print(f"Final test set: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == '__main__':
    # Initialize loader
    loader = CICIDS2017Loader()
    
    # Show download instructions
    loader.download_dataset()
    
    # Load data
    df = loader.load_csv_files()
    
    # Clean data
    df_clean = loader.clean_data(df)
    
    # Preprocess with SMOTE
    X_train, X_test, y_train, y_test = loader.preprocess(df_clean, apply_smote=True)
    
    print("\n" + "=" * 60)
    print("Preprocessing Complete!")
    print("=" * 60)
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Features: {X_train.shape[1]}")
