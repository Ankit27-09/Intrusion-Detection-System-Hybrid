"""
Streamlit UI for Hybrid IDS
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from hybrid.hybrid_prediction import HybridPredictor
import plotly.graph_objects as go
import plotly.express as px


st.set_page_config(
    page_title="Hybrid IDS",
    page_icon="🛡️",
    layout="wide"
)

# Title
st.title(" Hybrid Intrusion Detection System")
st.markdown("**Random Forest + Isolation Forest | CICIDS2017**")
st.markdown("---")

# Initialize predictor
@st.cache_resource
def load_predictor():
    try:
        return HybridPredictor()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None

predictor = load_predictor()

if predictor is None:
    st.warning(" Models not found. Please train the models first.")
    st.code("python preprocessing/data_loader.py\npython models/train_rf.py\npython models/train_if.py")
    st.stop()

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Select Page", ["Single Prediction", "Batch Prediction", "Model Performance"])

if page == "Single Prediction":
    st.header("Single Traffic Analysis")
    
    # Check if models exist
    if not Path('models/rf_model.pkl').exists() or not Path('models/if_model.pkl').exists():
        st.error("⚠️ Models not found! Please train the models first.")
        st.code("python run_pipeline_lite.py")
        st.stop()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Features")
        
        # Load the actual number of features from training
        try:
            import joblib
            scaler = joblib.load('data/scaler.pkl')
            n_features = scaler.n_features_in_
        except:
            n_features = 30  # Fallback
        
        st.info(f"Model expects {n_features} features. Using random sample for demo.")
        
        # Sample feature inputs (for display only)
        flow_duration = st.number_input("Flow Duration", value=1000, step=100)
        total_fwd_packets = st.number_input("Total Fwd Packets", value=10, step=1)
        total_bwd_packets = st.number_input("Total Bwd Packets", value=5, step=1)
        flow_bytes_s = st.number_input("Flow Bytes/s", value=5000.0, step=100.0)
        flow_packets_s = st.number_input("Flow Packets/s", value=100.0, step=10.0)
        
        # Create feature vector with correct number of features
        features = np.random.randn(1, n_features)
        
        if st.button("🔍 Analyze Traffic", type="primary"):
            with st.spinner("Analyzing..."):
                try:
                    result = predictor.predict_single(features)
                except Exception as e:
                    st.error(f"Prediction error: {e}")
                    st.info("💡 Tip: Make sure models are trained with the same feature set")
                    st.stop()
                    result = None
                
                st.success("Analysis Complete!")
                
                # Display results
                st.subheader("Detection Results")
                
                # Final prediction
                pred_color = "🔴" if result['final_prediction'] != 'BENIGN' else "🟢"
                st.markdown(f"### {pred_color} **{result['final_prediction']}**")
                st.metric("Confidence", f"{result['confidence']:.2%}")
                
                # Model predictions
                col_a, col_b = st.columns(2)
                with col_a:
                    st.info(f"**RF Prediction:** {result['rf_prediction']}")
                with col_b:
                    st.info(f"**IF Prediction:** {result['if_prediction']}")
                
                # Anomaly score
                st.metric("Anomaly Score", f"{result['if_anomaly_score']:.4f}")
    
    with col2:
        st.subheader("Visualization")
        
        # Placeholder for visualization
        st.info("Upload CSV or use batch prediction for detailed visualizations")

elif page == "Batch Prediction":
    st.header("Batch Traffic Analysis")
    
    # Check if models exist
    if not Path('models/rf_model.pkl').exists() or not Path('models/if_model.pkl').exists():
        st.error("⚠️ Models not found! Please train the models first.")
        st.code("python run_pipeline_lite.py")
        st.stop()
    
    st.info("📝 Note: Your CSV must have the same features as the training data.")
    
    # Show expected features
    try:
        import joblib
        scaler = joblib.load('data/scaler.pkl')
        st.write(f"Expected number of features: {scaler.n_features_in_}")
    except:
        pass
    
    uploaded_file = st.file_uploader("Upload CSV file with network traffic", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df)} records")
        
        st.subheader("Data Preview")
        st.dataframe(df.head())
        
        if st.button("🚀 Run Batch Analysis", type="primary"):
            with st.spinner("Analyzing batch..."):
                try:
                    # Check if df has correct number of features
                    import joblib
                    scaler = joblib.load('data/scaler.pkl')
                    expected_features = scaler.n_features_in_
                    
                    if df.shape[1] != expected_features:
                        st.error(f"❌ Feature mismatch! Your CSV has {df.shape[1]} features, but model expects {expected_features}")
                        st.info("Please ensure your CSV has the same features as the training data.")
                        st.stop()
                    
                    results = predictor.predict_batch(df)
                    
                    st.success("Batch analysis complete!")
                    
                    # Display results
                    st.subheader("Results")
                    st.dataframe(results)
                    
                    # Statistics
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        benign_count = (results['hybrid_prediction'] == 'BENIGN').sum()
                        st.metric("Benign Traffic", benign_count)
                    
                    with col2:
                        attack_count = (results['hybrid_prediction'] != 'BENIGN').sum()
                        st.metric("Attacks Detected", attack_count)
                    
                    with col3:
                        unknown_count = (results['hybrid_prediction'] == 'Unknown Attack').sum()
                        st.metric("Unknown Attacks", unknown_count)
                    
                    # Visualization
                    st.subheader("Attack Distribution")
                    attack_dist = results['hybrid_prediction'].value_counts()
                    fig = px.pie(values=attack_dist.values, names=attack_dist.index, 
                               title="Traffic Classification")
                    st.plotly_chart(fig)
                    
                    # Download results
                    csv = results.to_csv(index=False)
                    st.download_button("📥 Download Results", csv, "predictions.csv", "text/csv")
                    
                except Exception as e:
                    st.error(f"Error during analysis: {e}")
    else:
        st.info("👆 Upload a CSV file to begin batch analysis")

else:  # Model Performance
    st.header("Model Performance Metrics")
    
    try:
        import json
        
        # Load metrics
        with open('evaluation/rf_metrics.json', 'r') as f:
            rf_metrics = json.load(f)
        with open('evaluation/if_metrics.json', 'r') as f:
            if_metrics = json.load(f)
        with open('evaluation/hybrid_metrics.json', 'r') as f:
            hybrid_metrics = json.load(f)
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Random Forest")
            st.metric("Accuracy", f"{rf_metrics['accuracy']:.2%}")
            st.metric("Precision", f"{rf_metrics['precision']:.2%}")
            st.metric("Recall", f"{rf_metrics['recall']:.2%}")
            st.metric("F1-Score", f"{rf_metrics['f1_score']:.2%}")
        
        with col2:
            st.subheader("Isolation Forest")
            st.metric("Accuracy", f"{if_metrics['accuracy']:.2%}")
            st.metric("Precision", f"{if_metrics['precision']:.2%}")
            st.metric("Recall", f"{if_metrics['recall']:.2%}")
            st.metric("F1-Score", f"{if_metrics['f1_score']:.2%}")
        
        with col3:
            st.subheader("Hybrid Model")
            st.metric("Accuracy", f"{hybrid_metrics['accuracy']:.2%}")
            st.metric("Precision", f"{hybrid_metrics['precision']:.2%}")
            st.metric("Recall", f"{hybrid_metrics['recall']:.2%}")
            st.metric("F1-Score", f"{hybrid_metrics['f1_score']:.2%}")
        
        # Comparison chart
        st.subheader("Model Comparison")
        
        metrics_df = pd.DataFrame([rf_metrics, if_metrics, hybrid_metrics])
        metrics_df = metrics_df[['model', 'accuracy', 'precision', 'recall', 'f1_score']]
        
        fig = go.Figure()
        for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
            fig.add_trace(go.Bar(
                name=metric.title(),
                x=metrics_df['model'],
                y=metrics_df[metric]
            ))
        
        fig.update_layout(barmode='group', title="Performance Metrics Comparison")
        st.plotly_chart(fig, use_container_width=True)
        
        # Confusion matrices
        st.subheader("Confusion Matrices")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.image('evaluation/rf_confusion_matrix.png', caption='Random Forest')
        
        with col_b:
            st.image('evaluation/if_confusion_matrix.png', caption='Isolation Forest')
        
    except Exception as e:
        st.error(f"Error loading metrics: {e}")
        st.info("Please run model training and evaluation first.")

# Footer
st.markdown("---")
st.markdown("**Hybrid IDS** | Built with Streamlit | 2024")
