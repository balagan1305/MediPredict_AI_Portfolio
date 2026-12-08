import streamlit as st
from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from src.models.predict import load_models, predict_disease
from src.models.model_info import (
    PROJECT_NAME,
    PROJECT_VERSION,
    PROJECT_DESCRIPTION,
    DISCLAIMER,
    DISEASE_MODELS,
    MODEL_PERFORMANCE,
    DATASET_LIMITATIONS,
)
def generate_pdf_report(disease, prediction_result, input_data):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#123B5D"),
        fontSize=20,
        spaceAfter=12,
    )

    elements = []

    elements.append(Paragraph("MediPredict AI", title_style))
    elements.append(Paragraph(
        "Multi-Disease Screening Report",
        styles["Heading2"]
    ))

    elements.append(Spacer(1, 12))

    elements.append(Paragraph(
        f"<b>Report Date:</b> {datetime.now().strftime('%d-%m-%Y %H:%M')}",
        styles["Normal"]
    ))

    elements.append(Paragraph(
        f"<b>Disease Module:</b> {disease}",
        styles["Normal"]
    ))

    elements.append(Spacer(1, 18))

    elements.append(Paragraph(
        "Prediction Summary",
        styles["Heading2"]
    ))

    summary_data = [
        ["Field", "Result"],
        ["Model Classification", str(prediction_result["result"])],
        [
            "Positive-Class Model Score",
            f"{prediction_result['positive_probability']:.2%}"
        ],
        [
            "Algorithm",
            MODEL_PERFORMANCE[
                prediction_result["disease"]
            ]["model"]
        ],
    ]

    summary_table = Table(
        summary_data,
        colWidths=[65 * mm, 95 * mm]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123B5D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    elements.append(summary_table)

    elements.append(Spacer(1, 20))

    elements.append(Paragraph(
        "Input Parameters",
        styles["Heading2"]
    ))

    input_table_data = [["Feature", "Entered Value"]]

    for feature, value in input_data.items():
        input_table_data.append([str(feature), str(value)])

    input_table = Table(
        input_table_data,
        colWidths=[65 * mm, 95 * mm],
        repeatRows=1,
    )

    input_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123B5D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    elements.append(input_table)

    elements.append(Spacer(1, 20))

    elements.append(Paragraph(
        "Important Disclaimer",
        styles["Heading2"]
    ))

    elements.append(Paragraph(
        DISCLAIMER,
        styles["Normal"]
    ))

    elements.append(Spacer(1, 12))

    elements.append(Paragraph(
        "This report documents a machine-learning demonstration. "
        "The model score is not a calibrated medical probability "
        "and must not be interpreted as a diagnosis or clinical risk.",
        styles["Italic"]
    ))

    doc.build(elements)

    buffer.seek(0)

    return buffer.getvalue()

st.set_page_config(
    page_title="MediPredict AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar Navigation
st.sidebar.title("🩺 MediPredict AI")
st.sidebar.caption("Multi-Disease ML Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Diabetes Screening",
        "Heart Disease Screening",
        "Kidney Disease Screening",
        "Model Performance",
        "About & Limitations",
    ],
)

st.sidebar.divider()
st.sidebar.caption(f"Version {PROJECT_VERSION}")

# Home Page

if page == "Home":
    st.title("🩺 MediPredict AI")
    st.subheader("Intelligent Multi-Disease Screening Platform")

    st.markdown(
        """
        An explainable machine-learning platform demonstrating
        predictive modelling across three healthcare datasets.
        """
    )

    st.info(DISCLAIMER)

    st.divider()

    st.subheader("Platform Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Screening Modules", "03")
        st.caption("Three disease-specific ML models")

    with col2:
        st.metric("ML Algorithms", "XGBoost & Random Forest")
        st.caption("Trained machine-learning pipelines")

    with col3:
        st.metric("Model Evaluation", "Completed")
        st.caption("Held-out test dataset evaluation")

    st.divider()

    st.subheader("Available Screening Modules")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🩸 Diabetes")
        st.write("XGBoost")
        st.caption("CDC Diabetes Health Indicators dataset")

    with col2:
        st.markdown("### ❤️ Heart Disease")
        st.write("Random Forest")
        st.caption("UCI Cleveland Heart Disease dataset")

    with col3:
        st.markdown("### 🫘 Kidney Disease")
        st.write("Random Forest")
        st.caption("UCI Chronic Kidney Disease dataset")

        st.divider()
    st.subheader("Project Workflow")

    workflow = [
        ("01", "Data Collection", "UCI and CDC healthcare datasets"),
        ("02", "Data Preprocessing", "Cleaning, encoding, imputation and scaling"),
        ("03", "Model Development", "Training and comparing ML algorithms"),
        ("04", "Explainable AI", "SHAP-based feature importance"),
        ("05", "Prediction", "Interactive screening interfaces"),
        ("06", "Model Evaluation", "Accuracy, Precision, Recall, F1, ROC-AUC and PR-AUC"),
    ]

    for start in range(0, len(workflow), 3):
        cols = st.columns(3)

        for col, item in zip(cols, workflow[start:start + 3]):
            with col:
                with st.container(border=True):
                    st.caption(f"STEP {item[0]}")
                    st.markdown(f"**{item[1]}**")
                    st.write(item[2])

    st.divider()

    st.caption(
        "MediPredict AI | Version 1.0.0 | "
        "Educational & Research Demonstration"
    )

# Other pages – placeholders for the next development steps

elif page == "Diabetes Screening":
    st.title("🩸 Diabetes Screening")
    st.write("Enter the survey information below to generate a model screening result.")

    st.warning(
        "Educational demonstration only. This model is not a medical diagnostic tool."
    )

    with st.form("diabetes_form"):

        st.subheader("1. General Information")

        col1, col2 = st.columns(2)

        with col1:
            bmi = st.number_input(
                "BMI",
                min_value=10.0,
                max_value=100.0,
                value=25.0,
                step=0.1,
            )

            
            age_labels = {
                1: "18–24 years",
                2: "25–29 years",
                3: "30–34 years",
                4: "35–39 years",
                5: "40–44 years",
                6: "45–49 years",
                7: "50–54 years",
                8: "55–59 years",
                9: "60–64 years",
                10: "65–69 years",
                11: "70–74 years",
                12: "75–79 years",
                13: "80 years or older",
            }

            education_labels = {
                1: "Never attended / Kindergarten",
                2: "Grades 1–8",
                3: "Grades 9–11",
                4: "High school graduate / GED",
                5: "Some college / Technical school",
                6: "College graduate",
            }

            income_labels = {
                1: "Less than $10,000",
                2: "$10,000–$14,999",
                3: "$15,000–$19,999",
                4: "$20,000–$24,999",
                5: "$25,000–$34,999",
                6: "$35,000–$49,999",
                7: "$50,000–$74,999",
                8: "$75,000 or more",
            }

            age = st.selectbox(
                "Age Group",
                options=list(age_labels.keys()),
                index=7,
                format_func=lambda x: age_labels[x],
            )

            sex = st.selectbox(
                "Sex",
                options=[0, 1],
                format_func=lambda x: "Female" if x == 0 else "Male",
            )

        with col2:
            education = st.selectbox(
                "Education Level",
                options=list(education_labels.keys()),
                index=3,
                format_func=lambda x: education_labels[x],
            )

            income = st.selectbox(
                "Income Level",
                options=list(income_labels.keys()),
                index=4,
                format_func=lambda x: income_labels[x],
            )
            
            st.subheader("2. Health Indicators")

        col1, col2 = st.columns(2)

        with col1:
            high_bp = st.selectbox(
                "High Blood Pressure",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            high_chol = st.selectbox(
                "High Cholesterol",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            chol_check = st.selectbox(
                "Cholesterol Check in Last 5 Years",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            smoker = st.selectbox(
                "Smoked at Least 100 Cigarettes",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            stroke = st.selectbox(
                "History of Stroke",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            heart_disease = st.selectbox(
                "Heart Disease or Heart Attack",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            diff_walk = st.selectbox(
                "Difficulty Walking or Climbing Stairs",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )

        with col2:
            phys_activity = st.selectbox(
                "Physical Activity",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            fruits = st.selectbox(
                "Consume Fruit Daily",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            veggies = st.selectbox(
                "Consume Vegetables Daily",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            alcohol = st.selectbox(
                "Heavy Alcohol Consumption",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            healthcare = st.selectbox(
                "Have Healthcare Coverage",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            no_doc = st.selectbox(
                "Could Not See Doctor Due to Cost",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )

        st.subheader("3. General Health Assessment")

        col1, col2, col3 = st.columns(3)

        with col1:
            gen_health = st.select_slider(
                "General Health",
                options=[1, 2, 3, 4, 5],
                value=3,
                format_func=lambda x: {
                    1: "Excellent",
                    2: "Very Good",
                    3: "Good",
                    4: "Fair",
                    5: "Poor",
                }[x],
            )

        with col2:
            ment_health = st.number_input(
                "Days of Poor Mental Health (last 30 days)",
                min_value=0,
                max_value=30,
                value=0,
            )

        with col3:
            phys_health = st.number_input(
                "Days of Poor Physical Health (last 30 days)",
                min_value=0,
                max_value=30,
                value=0,
            )

        submitted = st.form_submit_button(
            "Generate Diabetes Screening Result",
            use_container_width=True,
        )

    if submitted:
        diabetes_input = {
            "HighBP": high_bp,
            "HighChol": high_chol,
            "CholCheck": chol_check,
            "BMI": bmi,
            "Smoker": smoker,
            "Stroke": stroke,
            "HeartDiseaseorAttack": heart_disease,
            "PhysActivity": phys_activity,
            "Fruits": fruits,
            "Veggies": veggies,
            "HvyAlcoholConsump": alcohol,
            "AnyHealthcare": healthcare,
            "NoDocbcCost": no_doc,
            "GenHlth": gen_health,
            "MentHlth": ment_health,
            "PhysHlth": phys_health,
            "DiffWalk": diff_walk,
            "Sex": sex,
            "Age": age,
            "Education": education,
            "Income": income,
        }

        try:
            with st.spinner("Running diabetes screening model..."):
                models = load_models()
                result = predict_disease(models, "diabetes", diabetes_input)

            st.subheader("Model Output")

            st.metric(
                "Positive-Class Model Score",
                f"{result['positive_probability']:.2%}",
            )

            if result["prediction"] == 1:
                st.warning(f"Model classification: {result['result']}")
            else:
                st.success(f"Model classification: {result['result']}")

            st.caption(
                "The positive class represents prediabetes or diabetes in the "
                "underlying dataset. This output is not a diagnosis or an "
                "individual's clinically validated probability."
            )
            pdf_report = generate_pdf_report(
                "Diabetes Screening",
                result,
                diabetes_input
            )

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_report,
                file_name="MediPredict_Diabetes_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


elif page == "Heart Disease Screening":
    st.title("❤️ Heart Disease Screening")
    st.write("Enter the required dataset features to generate a model screening result.")

    st.warning(
        "Educational demonstration only. This model is not a medical diagnostic tool."
    )

    with st.form("heart_form"):

        st.subheader("1. Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=45
            )

        with col2:
            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x: "Female" if x == 0 else "Male",
            )

        st.subheader("2. Clinical Measurements")

        col1, col2 = st.columns(2)

        with col1:
            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=50, max_value=250, value=120,
            )

            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                min_value=50, max_value=700, value=200,
            )

            thalach = st.number_input(
                "Maximum Heart Rate Achieved",
                min_value=50, max_value=250, value=150,
            )

        with col2:
            oldpeak = st.number_input(
                "ST Depression (Oldpeak)",
                min_value=0.0, max_value=10.0,
                value=1.0, step=0.1,
            )

            fbs = st.selectbox(
                "Fasting Blood Sugar Above 120 mg/dl",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )

            exang = st.selectbox(
                "Exercise-Induced Angina",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )

        st.subheader("3. ECG and Heart-Related Categories")

        cp = st.selectbox(
            "Chest Pain Type",
            [0, 1, 2, 3],
            format_func=lambda x: {
                0: "Typical angina",
                1: "Atypical angina",
                2: "Non-anginal pain",
                3: "Asymptomatic",
            }[x],
        )

        restecg = st.selectbox(
            "Resting ECG Result",
            [0, 1, 2],
            format_func=lambda x: {
                0: "Normal",
                1: "ST-T wave abnormality",
                2: "Left ventricular hypertrophy",
            }[x],
        )

        slope = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            [0, 1, 2],
            format_func=lambda x: {
                0: "Upsloping",
                1: "Flat",
                2: "Downsloping",
            }[x],
        )

        ca = st.selectbox(
            "Number of Major Vessels (0–3)",
            [0, 1, 2, 3],
        )

        thal = st.selectbox(
            "Thalassemia Category",
            [1, 2, 3],
            format_func=lambda x: {
                1: "Normal",
                2: "Fixed defect",
                3: "Reversible defect",
            }[x],
        )

        submitted = st.form_submit_button(
            "Generate Heart Disease Screening Result",
            use_container_width=True,
        )

    if submitted:
        heart_input = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }

        try:
            with st.spinner("Running heart disease screening model..."):
                models = load_models()
                result = predict_disease(models, "heart", heart_input)

            st.subheader("Model Output")

            st.metric(
                "Positive-Class Model Score",
                f"{result['positive_probability']:.2%}",
            )

            if result["prediction"] == 1:
                st.warning(f"Model classification: {result['result']}")
            else:
                st.success(f"Model classification: {result['result']}")

            st.caption(
                "This output is generated from the UCI Cleveland Heart Disease "
                "dataset. It is not a diagnosis or a clinically validated "
                "individual probability."
            )
            pdf_report = generate_pdf_report(
                "Heart Disease Screening",
                result,
                heart_input
            )

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_report,
                file_name="MediPredict_Heart_Disease_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")



elif page == "Kidney Disease Screening":
    st.title("🫘 Chronic Kidney Disease Screening")
    st.write("Enter the required dataset features to generate a model screening result.")

    st.warning(
        "Educational demonstration only. This model is not a medical diagnostic tool."
    )

    with st.form("kidney_form"):

        st.subheader("1. Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=45
            )

        with col2:
            bp = st.number_input(
                "Blood Pressure (mm Hg)",
                min_value=40.0, max_value=250.0, value=80.0,
            )

        st.subheader("2. Urine Test Indicators")

        col1, col2 = st.columns(2)

        with col1:
            sg = st.selectbox(
                "Specific Gravity",
                [1.005, 1.010, 1.015, 1.020, 1.025],
                index=2,
            )

            al = st.selectbox("Albumin Level", [0, 1, 2, 3, 4, 5])
            su = st.selectbox("Sugar Level", [0, 1, 2, 3, 4, 5])

            rbc = st.selectbox(
                "Red Blood Cells",
                ["normal", "abnormal"],
            )

            pc = st.selectbox(
                "Pus Cells",
                ["normal", "abnormal"],
            )

        with col2:
            pcc = st.selectbox(
                "Pus Cell Clumps",
                ["notpresent", "present"],
            )

            ba = st.selectbox(
                "Bacteria",
                ["notpresent", "present"],
            )

        st.subheader("3. Blood Test Indicators")

        col1, col2 = st.columns(2)

        with col1:
            bgr = st.number_input(
                "Blood Glucose Random",
                min_value=0.0, max_value=500.0, value=121.0,
            )

            bu = st.number_input(
                "Blood Urea",
                min_value=0.0, max_value=400.0, value=40.0,
            )

            sc = st.number_input(
                "Serum Creatinine",
                min_value=0.0, max_value=80.0, value=1.2,
            )

            sod = st.number_input(
                "Sodium",
                min_value=0.0, max_value=200.0, value=138.0,
            )

            pot = st.number_input(
                "Potassium",
                min_value=0.0, max_value=20.0, value=4.5,
            )

        with col2:
            hemo = st.number_input(
                "Hemoglobin",
                min_value=0.0, max_value=30.0, value=13.0,
            )

            pcv = st.number_input(
                "Packed Cell Volume",
                min_value=0.0, max_value=80.0, value=40.0,
            )

            wbcc = st.number_input(
                "White Blood Cell Count",
                min_value=0.0, max_value=50000.0, value=8000.0,
            )

            rbcc = st.number_input(
                "Red Blood Cell Count",
                min_value=0.0, max_value=10.0, value=4.5,
            )

        st.subheader("4. Medical History and Symptoms")

        col1, col2 = st.columns(2)

        with col1:
            htn = st.selectbox(
                "Hypertension",
                ["no", "yes"],
            )

            dm = st.selectbox(
                "Diabetes Mellitus",
                ["no", "yes"],
            )

            cad = st.selectbox(
                "Coronary Artery Disease",
                ["no", "yes"],
            )

        with col2:
            appet = st.selectbox(
                "Appetite",
                ["good", "poor"],
            )

            pe = st.selectbox(
                "Pedal Edema",
                ["no", "yes"],
            )

            ane = st.selectbox(
                "Anemia",
                ["no", "yes"],
            )

        submitted = st.form_submit_button(
            "Generate Kidney Disease Screening Result",
            use_container_width=True,
        )

    if submitted:
        kidney_input = {
            "age": age,
            "bp": bp,
            "sg": sg,
            "al": al,
            "su": su,
            "rbc": rbc,
            "pc": pc,
            "pcc": pcc,
            "ba": ba,
            "bgr": bgr,
            "bu": bu,
            "sc": sc,
            "sod": sod,
            "pot": pot,
            "hemo": hemo,
            "pcv": pcv,
            "wbcc": wbcc,
            "rbcc": rbcc,
            "htn": htn,
            "dm": dm,
            "cad": cad,
            "appet": appet,
            "pe": pe,
            "ane": ane,
        }

        try:
            with st.spinner("Running kidney disease screening model..."):
                models = load_models()
                result = predict_disease(models, "kidney", kidney_input)

            st.subheader("Model Output")

            st.metric(
                "Positive-Class Model Score",
                f"{result['positive_probability']:.2%}",
            )

            if result["prediction"] == 1:
                st.warning(f"Model classification: {result['result']}")
            else:
                st.success(f"Model classification: {result['result']}")

            st.caption(
                "This output is generated from the UCI Chronic Kidney Disease "
                "dataset. It is not a diagnosis or a clinically validated "
                "individual probability."
            )
            pdf_report = generate_pdf_report(
                "Kidney Disease Screening",
                result,
                kidney_input
            )

            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_report,
                file_name="MediPredict_Kidney_Disease_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Prediction error: {e}")



elif page == "Model Performance":
    st.title("📊 Model Performance")
    st.write("Evaluation results from the held-out test datasets.")

    st.info(
        "These metrics describe model performance on historical datasets. "
        "They do not establish clinical reliability."
    )

    performance_data = {
        "Diabetes": MODEL_PERFORMANCE["diabetes"],
        "Heart Disease": MODEL_PERFORMANCE["heart"],
        "Kidney Disease": MODEL_PERFORMANCE["kidney"],
    }

    st.subheader("Model Comparison")

    for disease, metrics in performance_data.items():
        st.markdown(f"### {disease}")
        st.caption(f"Algorithm: {metrics['model']}")

        col1, col2, col3 = st.columns(3)

        col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        col2.metric("Precision", f"{metrics['precision']:.2%}")
        col3.metric("Recall", f"{metrics['recall']:.2%}")

        col1, col2, col3 = st.columns(3)

        col1.metric("F1 Score", f"{metrics['f1_score']:.4f}")
        col2.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        col3.metric("PR-AUC", f"{metrics['pr_auc']:.4f}")

        st.divider()

    st.subheader("Accuracy Comparison")

    accuracy_chart = {
        "Disease": list(performance_data.keys()),
        "Accuracy": [
            metrics["accuracy"] * 100
            for metrics in performance_data.values()
        ],
    }

    st.bar_chart(
        accuracy_chart,
        x="Disease",
        y="Accuracy",
        y_label="Accuracy (%)",
    )

elif page == "About & Limitations":

    st.title("ℹ️ About MediPredict AI")

    st.markdown("""
    MediPredict AI is an educational machine-learning project
    that demonstrates predictive modelling across three
    healthcare datasets.
    """)

    st.info(DISCLAIMER)

    st.divider()

    st.subheader("Dataset Information")

    dataset_details = {
        "Diabetes": {
            "Dataset": "CDC Diabetes Health Indicators",
            "Source": "UCI Machine Learning Repository",
            "Records": "253,680",
            "Features": "21",
            "Algorithm": "XGBoost"
        },
        "Heart Disease": {
            "Dataset": "Cleveland Heart Disease",
            "Source": "UCI Machine Learning Repository",
            "Records": "303",
            "Features": "13",
            "Algorithm": "Random Forest"
        },
        "Kidney Disease": {
            "Dataset": "Chronic Kidney Disease",
            "Source": "UCI Machine Learning Repository",
            "Records": "400",
            "Features": "24",
            "Algorithm": "Random Forest"
        }
    }

    for disease, details in dataset_details.items():
        st.markdown(f"### {disease}")
        col1, col2 = st.columns(2)

        with col1:
            st.write("**Dataset:**", details["Dataset"])
            st.write("**Source:**", details["Source"])

        with col2:
            st.write("**Records:**", details["Records"])
            st.write("**Features:**", details["Features"])
            st.write("**Algorithm:**", details["Algorithm"])

        st.divider()

    st.subheader("Model Limitations")

    st.markdown("""
    **1. Diabetes**
    - The model has relatively low precision.
    - False-positive predictions are possible.
    - The dataset represents historical US survey responses.

    **2. Heart Disease**
    - The Cleveland dataset contains only 303 records.
    - The model requires validation on larger and more diverse datasets.

    **3. Chronic Kidney Disease**
    - The dataset contains only 400 records.
    - It has substantial missing data.
    - High test performance does not establish clinical reliability.

    """)

    st.subheader("Responsible Use")

    st.markdown("""
    - This application is intended for educational and research purposes.
    - Model outputs must not be used for medical diagnosis.
    - Predictions are not substitutes for professional medical evaluation.
    - The models have not been established as clinically validated tools.
    """)

    st.divider()

    st.subheader("Technology Stack")

    st.markdown("""
    - **Programming:** Python
    - **Data Analysis:** Pandas, NumPy
    - **Machine Learning:** Scikit-learn, XGBoost
    - **Explainable AI:** SHAP
    - **Application:** Streamlit
    - **Model Storage:** Joblib
    """)

    st.divider()

    st.caption(
        "MediPredict AI | Version 1.0.0 | "
        "Educational & Research Demonstration"
    )