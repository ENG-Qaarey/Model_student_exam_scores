import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Check for statsmodels
HAS_STATSMODELS = True
try:
    import statsmodels.api as sm
except ImportError:
    HAS_STATSMODELS = False

# Set page configuration
st.set_page_config(
    page_title="🎓 Student Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling
def local_css():
    st.markdown("""
    <style>
        :root {
            --primary: #4CAF50;
            --secondary: #2196F3;
            --accent: #FFC107;
            --dark: #1E1E1E;
            --light: #F5F5F5;
        }
        
        .main {
            background-color: #ffffff;
        }
        
        .stApp {
            max-width: 1400px;
            margin: 0 auto;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        
        .stButton>button {
            background-color: var(--primary);
            color: white;
            font-weight: 600;
            border-radius: 8px;
            padding: 0.75rem 1.5rem;
            transition: all 0.3s ease;
            border: none;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .stButton>button:hover {
            background-color: #388E3C;
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.15);
        }
        
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            padding: 0 25px;
            border-radius: 8px 8px 0 0;
            background-color: #f0f0f0;
            margin-right: 4px;
        }
        
        .stTabs [aria-selected="true"] {
            background-color: var(--primary);
            color: white;
        }
    </style>
    """, unsafe_allow_html=True)

# Load the model and label encoder
@st.cache_resource
def load_model():
    try:
        model = joblib.load('student_performance_model.pkl')
        le = joblib.load('label_encoder.pkl')
        return model, le, True
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, False

# Initialize session state
if 'model_loaded' not in st.session_state:
    model, le, st.session_state['model_loaded'] = load_model()
    st.session_state['show_prediction'] = False

# Load sample data for visualization
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('student_exam_scores.csv')
        return df, True
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, False

df, data_loaded = load_data()

def predict_score(hours_studied, sleep_hours, attendance, prev_scores, subject):
    """Make prediction using the trained model"""
    if not st.session_state.get('model_loaded', False):
        return None
    
    try:
        subject_encoded = le.transform([subject])[0]
        input_data = pd.DataFrame({
            'hours_studied': [hours_studied],
            'sleep_hours': [sleep_hours],
            'attendance_percent': [attendance],
            'previous_scores': [prev_scores],
            'subject_encoded': [subject_encoded]
        })
        return model.predict(input_data)[0]
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None

def create_score_gauge(score, title):
    """Create a beautiful gauge chart for score visualization"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"{title} Score", 'font': {'size': 20}},
        gauge={
            'axis': {'range': [0, 50], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#4CAF50"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 25], 'color': '#FF5252'},
                {'range': [25, 40], 'color': '#FFD740'},
                {'range': [40, 50], 'color': '#4CAF50'}],
        }
    ))
    fig.update_layout(
        height=300,
        margin=dict(l=50, r=50, t=80, b=10),
        font={'color': "darkblue", 'family': "Arial"}
    )
    return fig

def main():
    local_css()
    
    # Header with gradient
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #4CAF50 0%, #2196F3 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    ">
        <h1 style="color: white; margin: 0;">🎓 Student Performance Predictor</h1>
        <p style="margin: 0.5rem 0 0; opacity: 0.9;">
            Predict and analyze student exam scores based on study habits and subject performance
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Main content
    col1, col2 = st.columns([1, 1.2], gap="large")
    
    with col1:
        with st.container():
            st.markdown("### 📝 Student Information")
            with st.form("student_form"):
                # Subject selection with icons
                subject = st.selectbox(
                    "Select Subject",
                    ["Math", "Physics", "Chemistry", "Biology", "English"],
                    help="Select the subject for prediction",
                    index=0
                )
                
                # Form columns for better layout
                col1_1, col1_2 = st.columns(2)
                
                with col1_1:
                    hours = st.slider(
                        "📚 Hours Studied (per day)", 
                        1.0, 12.0, 6.0, 0.5,
                        help=f"Average number of hours studied per day for {subject}"
                    )
                    
                    sleep = st.slider(
                        "😴 Hours of Sleep", 
                        4.0, 10.0, 7.0, 0.5,
                        help="Average hours of sleep per night"
                    )
                
                with col1_2:
                    attendance = st.slider(
                        "✅ Attendance %", 
                        50.0, 100.0, 85.0, 0.5,
                        help=f"Student's attendance percentage for {subject}",
                        format="%.1f%%"
                    )
                    
                    prev_scores = st.slider(
                        "📊 Previous Scores", 
                        40, 95, 70,
                        help=f"Student's previous exam scores in {subject} (out of 100)"
                    )
                
                # Submit button with icon
                submitted = st.form_submit_button(
                    "🚀 Predict Score",
                    use_container_width=True
                )
                
                if submitted and st.session_state.get('model_loaded', False):
                    with st.spinner('🔮 Predicting...'):
                        prediction = predict_score(hours, sleep, attendance, prev_scores, subject)
                        if prediction is not None:
                            st.session_state['prediction'] = prediction
                            st.session_state['show_prediction'] = True
                            st.session_state['current_subject'] = subject
                            st.session_state['input_data'] = {
                                'hours': hours,
                                'sleep': sleep,
                                'attendance': attendance,
                                'prev_scores': prev_scores
                            }
                            st.rerun()
    
    with col2:
        st.markdown("### 📊 Prediction Results")
        
        if st.session_state.get('show_prediction', False):
            score = st.session_state['prediction']
            subject = st.session_state.get('current_subject', 'the subject')
            input_data = st.session_state.get('input_data', {})
            
            # Score Gauge
            st.plotly_chart(create_score_gauge(score, subject), use_container_width=True)
            
            # Performance metrics
            col2_1, col2_2, col2_3 = st.columns(3)
            
            with col2_1:
                st.metric("📈 Predicted Score", f"{score:.1f}/50.0")
            
            with col2_2:
                st.metric("🎯 Performance Level", 
                         "Excellent" if score >= 40 else "Good" if score >= 30 else "Needs Improvement")
            
            with col2_3:
                st.metric("📚 Subject", subject)
            
            # Feature importance visualization
            st.markdown("#### 📊 Impact of Each Factor")
            factors = {
                'Study Hours': input_data.get('hours', 0) * 0.3,
                'Sleep Quality': (input_data.get('sleep', 5) - 4) * 2.5,
                'Attendance': (input_data.get('attendance', 75) - 50) * 0.4,
                'Previous Performance': (input_data.get('prev_scores', 70) - 40) * 0.2,
                'Subject Difficulty': 1.8 if subject in ['Physics', 'Math'] else 1.5
            }
            
            fig = px.bar(
                x=list(factors.values()),
                y=list(factors.keys()),
                orientation='h',
                color=list(factors.values()),
                color_continuous_scale='Viridis',
                labels={'x': 'Impact Score', 'y': 'Factor'},
                title=f'Impact on {subject} Score'
            )
            fig.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                yaxis={'categoryorder': 'total ascending'},
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            # Placeholder when no prediction is made
            st.markdown("""
            <div style="
                background: #f8f9fa;
                border: 2px dashed #dee2e6;
                border-radius: 10px;
                padding: 2rem;
                text-align: center;
                color: #6c757d;
                margin-top: 2rem;
            ">
                <h3>👈 Enter student data</h3>
                <p>Fill out the form and click "Predict Score" to see the prediction</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Data Analysis Section
    st.markdown("---")
    st.markdown("## 📈 Data Analysis")
    
    if data_loaded and df is not None:
        # Tabs for different visualizations
        tab1, tab2, tab3 = st.tabs(["📊 Score Distribution", "📈 Subject Analysis", "🔍 Correlation Matrix"])
        
        with tab1:
            st.subheader("Score Distribution Analysis")
            
            # Create two columns for distribution plots
            dist_col1, dist_col2 = st.columns(2)
            
            with dist_col1:
                # Interactive histogram with Plotly
                fig = px.histogram(
                    df, 
                    x='exam_score',
                    nbins=20,
                    title='Distribution of Exam Scores',
                    labels={'exam_score': 'Exam Score'},
                    color_discrete_sequence=['#4CAF50']
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(gridcolor='#f0f0f0'),
                    yaxis=dict(gridcolor='#f0f0f0')
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with dist_col2:
                # Box plot or scatter plot
                if 'subject' in df.columns:
                    fig = px.box(
                        df,
                        x='subject',
                        y='exam_score',
                        title='Score Distribution by Subject',
                        color='subject',
                        color_discrete_sequence=px.colors.qualitative.Plotly
                    )
                    fig.update_layout(
                        xaxis_title="Subject",
                        yaxis_title="Exam Score",
                        plot_bgcolor='rgba(0,0,0,0)',
                        xaxis=dict(gridcolor='#f0f0f0'),
                        yaxis=dict(gridcolor='#f0f0f0'),
                        showlegend=False
                    )
                else:
                    # Basic scatter plot without trendline
                    fig = px.scatter(
                        df,
                        x='hours_studied',
                        y='exam_score',
                        title='Study Hours vs Exam Score',
                        color_discrete_sequence=['#4CAF50']
                    )
                    # Add trendline if statsmodels is available
                    if HAS_STATSMODELS:
                        fig = px.scatter(
                            df,
                            x='hours_studied',
                            y='exam_score',
                            title='Study Hours vs Exam Score',
                            trendline='lowess',
                            color_discrete_sequence=['#4CAF50']
                        )
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Density plot
            st.subheader("Score Density")
            fig = px.density_contour(
                df,
                x='exam_score',
                title='Density of Exam Scores',
                color_discrete_sequence=['#4CAF50']
            )
            fig.update_traces(contours_coloring="fill", contours_showlabels=True)
            fig.update_layout(
                xaxis_title="Exam Score",
                yaxis_title="Density",
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(gridcolor='#f0f0f0'),
                yaxis=dict(gridcolor='#f0f0f0')
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            if 'subject' in df.columns:
                st.subheader("Subject-wise Performance Analysis")
                
                # Subject performance metrics
                subject_stats = df.groupby('subject')['exam_score'].agg(['mean', 'median', 'count']).reset_index()
                subject_stats = subject_stats.rename(columns={
                    'mean': 'Average Score',
                    'median': 'Median Score',
                    'count': 'Number of Students'
                })
                
                # Top performing subjects
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = px.bar(
                        subject_stats.sort_values('Average Score', ascending=False).head(),
                        x='subject',
                        y='Average Score',
                        title='Top Performing Subjects',
                        color='Average Score',
                        color_continuous_scale='Viridis'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    fig = px.pie(
                        subject_stats,
                        names='subject',
                        values='Number of Students',
                        title='Student Distribution by Subject',
                        hole=0.4
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Subject comparison
                st.subheader("Subject Comparison")
                fig = px.box(
                    df,
                    x='subject',
                    y='exam_score',
                    color='subject',
                    points="all",
                    title='Score Distribution Across Subjects'
                )
                fig.update_layout(
                    xaxis_title="Subject",
                    yaxis_title="Exam Score",
                    plot_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(gridcolor='#f0f0f0'),
                    yaxis=dict(gridcolor='#f0f0f0'),
                    showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Subject data not available for analysis")
        
        with tab3:
            st.subheader("Feature Correlation Analysis")
            
            # Calculate correlation matrix
            numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
            corr = df[numeric_cols].corr()
            
            # Create correlation heatmap
            fig = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale='RdBu',
                zmin=-1,
                zmax=1,
                title='Correlation Matrix'
            )
            fig.update_layout(
                xaxis=dict(tickangle=-45),
                height=600
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Scatter matrix
            if len(numeric_cols) <= 6:  # Only show if not too many columns
                st.subheader("Scatter Matrix")
                fig = px.scatter_matrix(
                    df[numeric_cols],
                    dimensions=numeric_cols,
                    color=numeric_cols[0],
                    title="Scatter Matrix of Numerical Features"
                )
                st.plotly_chart(fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #6c757d; padding: 1rem;">
        <p>🎓 Student Performance Predictor | Built with Streamlit</p>
        <p style="font-size: 0.8rem;">© 2023 Educational Analytics Tool</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()