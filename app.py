import streamlit as st
import pandas as pd
import torch
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from train import PayloadClassifier, CharCNN1D, CharVocabulary, CLASS_NAMES, CONFIG
st.set_page_config(
    page_title="SQLi/XSS Payload Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 0.75rem;
        padding: 1.5rem;
        text-align: center;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6b7280;
        margin-top: 0.5rem;
    }
    .prediction-benign { color: #10b981; font-weight: 700; }
    .prediction-sqli { color: #ef4444; font-weight: 700; }
    .prediction-xss { color: #f59e0b; font-weight: 700; }
    .stTextArea textarea {
        font-family: 'Monospace', monospace;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_classifier(model_path: str):
    try:
        classifier = PayloadClassifier(model_path)
        return classifier, None
    except Exception as e:
        return None, str(e)

with st.sidebar:
    st.markdown("### 🛡️ SQLi/XSS Classifier")
    st.markdown("---")
    
   
    model_files = list(Path(".").glob("*.pt"))
    if model_files:
        model_path = st.selectbox(
            "Model Checkpoint",
            options=[str(f) for f in model_files],
            index=0
        )
    else:
        model_path = st.text_input("Model Path", value="best_1dcnn_model.pt")
    

    if st.button(" Load Model", type="primary", use_container_width=True):
        with st.spinner("Loading model..."):
            classifier, error = load_classifier(model_path)
            if error:
                st.error(f"Failed to load: {error}")
                st.session_state.classifier = None
            else:
                st.session_state.classifier = classifier
                st.success("Model loaded successfully!")
    
    st.markdown("---")
    
  
    if 'classifier' in st.session_state and st.session_state.classifier:
        clf = st.session_state.classifier
        st.markdown("#### Model Info")
        st.markdown(f"**Vocab Size:** {len(clf.vocab):,}")
        st.markdown(f"**Max Seq Length:** {clf.config['max_seq_length']}")
        st.markdown(f"**Embedding Dim:** {clf.config['embedding_dim']}")
        st.markdown(f"**Num Filters:** {clf.config['num_filters']}")
        st.markdown(f"**Kernel Sizes:** {clf.config['kernel_sizes']}")
        st.markdown(f"**Classes:** {', '.join(CLASS_NAMES)}")
    
    st.markdown("---")
    st.markdown("""
    **About this Project**
    
    Character-level 1D-CNN for detecting:
    - **Benign**: Normal input
    - **SQLi**: SQL Injection attacks
    - **XSS**: Cross-Site Scripting attacks
    
    *BMS College of Engineering - Deep Learning Lab*
    """)

st.markdown('<div class="main-header">🛡️ SQLi/XSS Payload Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Character-level 1D-CNN for Web Attack Detection</div>', unsafe_allow_html=True)


if 'classifier' not in st.session_state or st.session_state.classifier is None:
    st.warning("Please load a model from the sidebar first.")
    st.stop()

classifier = st.session_state.classifier


tab1, tab2, tab3 = st.tabs(["🔍 Single Payload", "📦 Batch Analysis", "📊 Model Info"])


with tab1:
    st.markdown("### Enter a Payload for Classification")
    
   
    examples = {
        "Benign": "username=john&password=secret123",
        "SQLi (Tautology)": "' OR '1'='1",
        "SQLi (Union)": "' UNION SELECT username,password FROM users--",
        "SQLi (Comment)": "admin'--",
        "XSS (Script)": "<script>alert('XSS')</script>",
        "XSS (Event Handler)": "<img src=x onerror=alert(1)>",
        "XSS (SVG)": "<svg onload=alert(1)>",
        "XSS (Encoded)": "%3Cscript%3Ealert(1)%3C%2Fscript%3E",
    }
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.markdown("**Quick Examples:**")
        selected_example = st.selectbox("Choose example", list(examples.keys()))
        if st.button("Use Example", use_container_width=True):
            st.session_state.payload_input = examples[selected_example]
            st.rerun()
    
    with col1:
        payload = st.text_area(
            "Payload Input",
            value=st.session_state.get('payload_input', ''),
            height=120,
            placeholder="Enter payload here... (e.g., ' OR 1=1 --)",
            help="Paste a URL parameter, form input, or any string to classify"
        )
    
    if st.button("Classify Payload", type="primary", use_container_width=True):
        if not payload.strip():
            st.error("Please enter a payload.")
        else:
            with st.spinner("Analyzing..."):
                result = classifier.predict(payload)
            
            pred_class = result['predicted_class']
            confidence = result['confidence']
            probs = result['probabilities']
            
            class_css = {
                'Benign': 'prediction-benign',
                'SQLi': 'prediction-sqli',
                'XSS': 'prediction-xss'
            }
            
            st.markdown("---")
            st.markdown("### Prediction Result")
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value {class_css[pred_class]}">{pred_class}</div>
                    <div class="metric-label">Confidence: {confidence:.2%}</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("#### Class Probabilities")
            
            fig = go.Figure()
            colors = {'Benign': '#10b981', 'SQLi': '#ef4444', 'XSS': '#f59e0b'}
            
            for cls in CLASS_NAMES:
                fig.add_trace(go.Bar(
                    y=[cls],
                    x=[probs[cls]],
                    orientation='h',
                    name=cls,
                    marker_color=colors[cls],
                    text=[f"{probs[cls]:.2%}"],
                    textposition='auto',
                    textfont=dict(color='white', size=14),
                    hovertemplate=f"{cls}: %{{x:.2%}}<extra></extra>"
                ))
            
            fig.update_layout(
                height=200,
                showlegend=False,
                xaxis=dict(range=[0, 1], tickformat='.0%'),
                yaxis=dict(showgrid=False),
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=80, r=20, t=20, b=20)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            prob_df = pd.DataFrame([
                {'Class': cls, 'Probability': f"{probs[cls]:.4f}", 'Percentage': f"{probs[cls]:.2%}"}
                for cls in CLASS_NAMES
            ])
            st.dataframe(prob_df, use_container_width=True, hide_index=True)


with tab2:
    st.markdown("### Batch Payload Classification")
    
    input_method = st.radio("Input Method", ["Text Area (one per line)", "CSV Upload"])
    
    payloads = []
    
    if input_method == "Text Area (one per line)":
        batch_text = st.text_area(
            "Enter payloads (one per line)",
            height=200,
            placeholder="' OR 1=1 --\n<script>alert(1)</script>\nnormal input\nadmin'--"
        )
        if batch_text:
            payloads = [line.strip() for line in batch_text.split('\n') if line.strip()]
    
    else:
        uploaded_file = st.file_uploader("Upload CSV with 'payload' column", type=['csv'])
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            if 'payload' in df.columns:
                payloads = df['payload'].astype(str).tolist()
                st.success(f"Loaded {len(payloads)} payloads from CSV")
            else:
                st.error("CSV must contain a 'payload' column")
    
    if payloads and st.button(" Classify All", type="primary"):
        with st.spinner(f"Classifying {len(payloads)} payloads..."):
            results = classifier.predict_batch(payloads)
        
        results_df = pd.DataFrame([
            {
                'Payload': p[:80] + ('...' if len(p) > 80 else ''),
                'Full Payload': p,
                'Predicted': r['predicted_class'],
                'Confidence': f"{r['confidence']:.2%}",
                'Benign': f"{r['probabilities']['Benign']:.2%}",
                'SQLi': f"{r['probabilities']['SQLi']:.2%}",
                'XSS': f"{r['probabilities']['XSS']:.2%}",
            }
            for p, r in zip(payloads, results)
        ])
        
        col1, col2, col3, col4 = st.columns(4)
        pred_counts = results_df['Predicted'].value_counts()
        with col1:
            st.metric("Total", len(results_df))
        with col2:
            st.metric("Benign", int(pred_counts.get('Benign', 0)))
        with col3:
            st.metric("SQLi", int(pred_counts.get('SQLi', 0)))
        with col4:
            st.metric("XSS", int(pred_counts.get('XSS', 0)))
        
        st.dataframe(
            results_df[['Payload', 'Predicted', 'Confidence', 'Benign', 'SQLi', 'XSS']],
            use_container_width=True,
            hide_index=True,
            column_config={
                'Payload': st.column_config.TextColumn('Payload', width='medium'),
                'Predicted': st.column_config.TextColumn('Predicted', width='small'),
                'Confidence': st.column_config.TextColumn('Confidence', width='small'),
            }
        )
        
        csv = results_df.to_csv(index=False)
        st.download_button(
            "Download Results as CSV",
            csv,
            "classification_results.csv",
            "text/csv",
            use_container_width=True
        )

with tab3:
    st.markdown("### Model Architecture & Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Architecture")
        st.markdown(f"""
        - **Input**: Character sequence (max length: {classifier.config['max_seq_length']})
        - **Vocabulary**: {len(classifier.vocab):,} tokens (chars + <PAD> + <UNK>)
        - **Embedding**: {classifier.config['embedding_dim']}-dimensional
        - **Conv1D Branches**: {len(classifier.config['kernel_sizes'])} kernels
          - Kernel sizes: {classifier.config['kernel_sizes']}
          - Filters per kernel: {classifier.config['num_filters']}
        - **Pooling**: Global Max Pooling per branch
        - **Dense**: {classifier.config['hidden_dim']} units + ReLU + Dropout({classifier.config['dropout_rate']})
        - **Output**: {classifier.config['num_classes']} classes (Softmax)
        """)
    
    with col2:
        st.markdown("#### Training Config")
        st.markdown(f"""
        - **Loss**: CrossEntropyLoss (weighted)
        - **Optimizer**: AdamW (lr={classifier.config['learning_rate']}, wd={classifier.config['weight_decay']})
        - **Batch Size**: {classifier.config['batch_size']}
        - **Epochs**: {classifier.config['epochs']} (early stopping)
        - **Scheduler**: ReduceLROnPlateau
        - **Gradient Clipping**: max_norm=1.0
        """)
    
    st.markdown("---")
    
    st.markdown("#### Character Vocabulary (Sample)")
    vocab_items = list(classifier.vocab.char2idx.items())[:50]
    vocab_df = pd.DataFrame(vocab_items, columns=['Character', 'Index'])
    vocab_df['Character'] = vocab_df['Character'].apply(
        lambda x: repr(x) if x not in ['<PAD>', '<UNK>'] else x
    )
    st.dataframe(vocab_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    st.markdown("#### Example Predictions")
    test_payloads = [
        "normal user input",
        "' OR 1=1 --",
        "<script>alert('xss')</script>",
        "admin'--",
        "SELECT * FROM users",
        "<img src=x onerror=alert(1)>",
        "legitimate search query",
        "' UNION SELECT NULL--",
    ]
    
    example_results = []
    for p in test_payloads:
        r = classifier.predict(p)
        example_results.append({
            'Payload': p,
            'Predicted': r['predicted_class'],
            'Confidence': f"{r['confidence']:.2%}"
        })
    
    st.dataframe(pd.DataFrame(example_results), use_container_width=True, hide_index=True)


st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; font-size: 0.85rem;'>
    BMS College of Engineering | Deep Learning Laboratory (24AM5PCDEL) | 
    Team: Prajwal C V, Mohammed Fahim, Monish M | A.Y. 2026-27
</div>
""", unsafe_allow_html=True)