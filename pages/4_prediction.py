import streamlit as st
import pandas as pd
import numpy as np
import base64
import os
from fpdf import FPDF
from utils.data_loader import load_data
from utils.preprocessing import preprocess_data
from utils.modeling import load_trained_model
from utils.ui_components import load_css, kpi_card

st.set_page_config(page_title="Prediction | HR Analytics", layout="wide")
load_css()

# We need the scaler and column order from preprocessing
@st.cache_data
def get_preprocessing_assets():
    df = load_data()
    X_scaled, y, scaler, cols = preprocess_data(df)
    return scaler, cols, df

def create_pdf_report(employee_data, prob, risk, model_name):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="HR Analytics: Employee Attrition Prediction Report", ln=True, align='C')
    
    pdf.set_font("Arial", size=12)
    pdf.ln(10)
    pdf.cell(200, 10, txt=f"Prediction Model: {model_name}", ln=True)
    pdf.cell(200, 10, txt=f"Attrition Risk Level: {risk}", ln=True)
    pdf.cell(200, 10, txt=f"Probability of Leaving: {prob*100:.1f}%", ln=True)
    
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="Employee Profile Summary:", ln=True)
    
    pdf.set_font("Arial", size=12)
    for key, value in employee_data.items():
        pdf.cell(200, 8, txt=f"{key}: {value}", ln=True)
        
    pdf.ln(10)
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="HR Recommendations:", ln=True)
    pdf.set_font("Arial", size=12)
    
    if risk == "High":
        pdf.cell(200, 8, txt="- Schedule an immediate 1-on-1 retention interview.", ln=True)
        pdf.cell(200, 8, txt="- Review compensation and benefits package.", ln=True)
        pdf.cell(200, 8, txt="- Assess work-life balance and workload.", ln=True)
    elif risk == "Medium":
        pdf.cell(200, 8, txt="- Monitor engagement levels.", ln=True)
        pdf.cell(200, 8, txt="- Offer professional development opportunities.", ln=True)
    else:
        pdf.cell(200, 8, txt="- Continue current engagement strategies.", ln=True)
        
    # Save temporarily and read
    temp_path = "temp_report.pdf"
    pdf.output(temp_path)
    with open(temp_path, "rb") as f:
        bytes = f.read()
    os.remove(temp_path)
    return bytes

def main():
    st.markdown('<div class="animated-section"><h1>🔮 Employee Attrition Predictor</h1></div>', unsafe_allow_html=True)
    
    try:
        scaler, feature_cols, original_df = get_preprocessing_assets()
    except Exception as e:
        st.error("Failed to load preprocessing assets. Ensure data is available and models are trained.")
        return

    tab1, tab2 = st.tabs(["Single Employee Prediction", "Batch Prediction"])
    
    with tab1:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Employee Profile Input")
        
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", min_value=18, max_value=65, value=30)
                department = st.selectbox("Department", original_df['Department'].unique())
                job_role = st.selectbox("Job Role", original_df['JobRole'].unique())
                business_travel = st.selectbox("Business Travel", original_df['BusinessTravel'].unique())
            with col2:
                monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=20000, value=5000)
                years_at_company = st.number_input("Years at Company", min_value=0, max_value=40, value=5)
                overtime = st.selectbox("Overtime", ["Yes", "No"])
                distance_from_home = st.number_input("Distance From Home", min_value=1, max_value=30, value=5)
            with col3:
                job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
                work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 3)
                environment_satisfaction = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
                model_choice = st.selectbox("Predictive Model", ["Logistic Regression", "Linear Discriminant Analysis", "Quadratic Discriminant Analysis"])
            
            submit = st.form_submit_button("Predict Attrition Risk", use_container_width=True)
            
        if submit:
            # We need to construct a single row dataframe matching original_df columns (except Attrition)
            # For simplicity, we take mode/mean for other features not in the form
            input_dict = original_df.drop(columns=['Attrition']).mode().iloc[0].to_dict()
            
            # Update with form values
            input_dict.update({
                'Age': age, 'Department': department, 'JobRole': job_role,
                'BusinessTravel': business_travel, 'MonthlyIncome': monthly_income,
                'YearsAtCompany': years_at_company, 'OverTime': overtime,
                'DistanceFromHome': distance_from_home, 'JobSatisfaction': job_satisfaction,
                'WorkLifeBalance': work_life_balance, 'EnvironmentSatisfaction': environment_satisfaction
            })
            
            # Convert to DataFrame
            input_df = pd.DataFrame([input_dict])
            
            # Preprocess to match training features
            categorical_cols = input_df.select_dtypes(include=['object', 'category']).columns.tolist()
            input_encoded = pd.get_dummies(input_df, columns=categorical_cols)
            
            # Ensure all columns exist
            for col in feature_cols:
                if col not in input_encoded.columns:
                    input_encoded[col] = 0
            input_encoded = input_encoded[feature_cols] # Reorder
            
            # Scale
            input_scaled = scaler.transform(input_encoded)
            
            # Load Model
            model = load_trained_model(model_choice)
            if model:
                prob = model.predict_proba(input_scaled)[0][1]
                
                if prob > 0.7: risk, color = "High", "red"
                elif prob > 0.3: risk, color = "Medium", "orange"
                else: risk, color = "Low", "green"
                
                st.markdown("---")
                col_res1, col_res2 = st.columns(2)
                with col_res1:
                    st.markdown(f"### Attrition Risk: <span style='color:{color}'>{risk}</span>", unsafe_allow_html=True)
                    st.progress(float(prob))
                    st.markdown(f"Probability of leaving: **{prob*100:.1f}%**")
                    
                with col_res2:
                    st.markdown("### HR Recommendation")
                    if risk == "High":
                        st.error("Immediate action required. Schedule a 1-on-1 retention interview.")
                    elif risk == "Medium":
                        st.warning("Monitor employee engagement. Consider offering growth opportunities.")
                    else:
                        st.success("Employee is stable. Maintain current positive environment.")
                        
                # PDF Generation
                pdf_bytes = create_pdf_report(
                    {"Age": age, "Role": job_role, "Income": monthly_income, "Satisfaction": job_satisfaction},
                    prob, risk, model_choice
                )
                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name="attrition_prediction_report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
            else:
                st.error("Model not found. Please go to Model Training to generate models.")
                
        st.markdown('</div>', unsafe_allow_html=True)
        
    with tab2:
        st.markdown('<div class="glass-card animated-section">', unsafe_allow_html=True)
        st.subheader("Batch Prediction via CSV Upload")
        uploaded_file = st.file_uploader("Upload CSV file (Must match IBM HR Dataset format without Attrition column)", type=["csv"])
        
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(batch_df.head())
            
            model_choice_batch = st.selectbox("Predictive Model (Batch)", ["Logistic Regression", "Linear Discriminant Analysis", "Quadratic Discriminant Analysis"], key="batch_model")
            
            if st.button("Run Batch Prediction", use_container_width=True):
                with st.spinner("Processing batch predictions..."):
                    # Basic preprocessing alignment (simplified for robustness)
                    try:
                        # Find missing cols and add them
                        batch_encoded = pd.get_dummies(batch_df)
                        for col in feature_cols:
                            if col not in batch_encoded.columns:
                                batch_encoded[col] = 0
                        batch_encoded = batch_encoded[feature_cols]
                        batch_scaled = scaler.transform(batch_encoded)
                        
                        model = load_trained_model(model_choice_batch)
                        if model:
                            preds = model.predict(batch_scaled)
                            probs = model.predict_proba(batch_scaled)[:, 1]
                            
                            batch_df['Predicted_Attrition'] = ['Yes' if p == 1 else 'No' for p in preds]
                            batch_df['Attrition_Probability'] = np.round(probs, 4)
                            
                            st.success("Batch prediction completed successfully!")
                            st.dataframe(batch_df[['EmployeeNumber', 'Predicted_Attrition', 'Attrition_Probability']] if 'EmployeeNumber' in batch_df.columns else batch_df)
                            
                            csv = batch_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="Download Predictions as CSV",
                                data=csv,
                                file_name='batch_predictions.csv',
                                mime='text/csv',
                                use_container_width=True
                            )
                        else:
                            st.error("Model not found.")
                    except Exception as e:
                        st.error(f"Error processing batch: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
