import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import anthropic
from data_generator import generate_steel_plant_data

st.set_page_config(page_title="ManufactureAI", page_icon="🏭", layout="wide")
st.markdown("""
<style>
.alert-red{background:#2d0f0f;border-left:4px solid #ff4b4b;padding:15px;border-radius:8px;margin:8px 0}
.alert-yellow{background:#2d250f;border-left:4px solid #ffa500;padding:15px;border-radius:8px;margin:8px 0}
.alert-green{background:#0f2d0f;border-left:4px solid #00cc88;padding:15px;border-radius:8px;margin:8px 0}
.card{background:#1e2130;border-radius:12px;padding:20px;margin:8px 0}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return generate_steel_plant_data(2000)

@st.cache_resource
def train_model(df):
    le = LabelEncoder()
    df = df.copy()
    df["enc"] = le.fit_transform(df["Machine_Type"])
    features = ["Air_Temp_K","Process_Temp_K","Rotational_Speed","Torque_Nm","Tool_Wear_Min","enc"]
    X, y = df[features], df["Machine_Failure"]
    X_tr,X_te,y_tr,y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:,1]
    return model, le, {
        "accuracy"     : round((y_pred==y_te).mean()*100, 2),
        "roc_auc"      : round(roc_auc_score(y_te, y_proba)*100, 2),
        "report"       : classification_report(y_te, y_pred, output_dict=True),
        "cm"           : confusion_matrix(y_te, y_pred).tolist(),
        "feature_names": features
    }

df = load_data()
model, le, metrics = train_model(df)

with st.sidebar:
    st.title("🏭 ManufactureAI")
    st.caption("Steel Plant Predictive Maintenance")
    st.divider()
    page = st.radio("Navigate", [
        "🏠 Overview Dashboard",
        "📊 Exploratory Analysis",
        "🤖 ML Model Performance",
        "⚡ Live Prediction & Alert",
        "🧠 AI Explainer (Claude)"
    ])
    st.divider()
    st.caption("Built by **Alok Roy Karmakar**")
    st.caption("Agentic AI Developer | Ex-Tata Steel")

if page == "🏠 Overview Dashboard":
    st.title("🏭 Steel Plant Predictive Maintenance")
    st.markdown("**End-to-end ML pipeline for failure prediction across blast furnaces, rolling mills & casters**")
    st.divider()
    total, failures = len(df), int(df["Machine_Failure"].sum())
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Machines Monitored", f"{total:,}")
    c2.metric("Failure Events", f"{failures}", f"{round(failures/total*100,1)}% rate")
    c3.metric("Healthy Machines", f"{total-failures:,}")
    c4.metric("Model AUC Score", f"{metrics['roc_auc']}%")
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📍 Failure by Machine Type")
        fbt = df.groupby("Machine_Type")["Machine_Failure"].agg(["sum","count"]).reset_index()
        fbt.columns = ["Machine_Type","Failures","Total"]
        fbt["Rate%"] = (fbt["Failures"]/fbt["Total"]*100).round(1)
        fig = px.bar(fbt, x="Machine_Type", y="Failures", color="Rate%",
                     color_continuous_scale="RdYlGn_r", text="Failures", template="plotly_dark")
        fig.update_layout(plot_bgcolor="#1e2130", paper_bgcolor="#1e2130")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("🔥 Failure Type Breakdown")
        ft = {"Heat":int(df["Heat_Failure"].sum()),"Power":int(df["Power_Failure"].sum()),
              "Overstrain":int(df["Overstrain_Failure"].sum()),"Wear":int(df["Wear_Failure"].sum())}
        fig2 = px.pie(values=list(ft.values()), names=list(ft.keys()), hole=0.45, template="plotly_dark")
        fig2.update_layout(paper_bgcolor="#1e2130")
        st.plotly_chart(fig2, use_container_width=True)
    st.subheader("📈 Tool Wear vs Torque")
    s = df.sample(500, random_state=1)
    fig3 = px.scatter(s, x="Tool_Wear_Min", y="Torque_Nm", color="Machine_Failure",
                      color_discrete_map={0:"#00cc88",1:"#ff4b4b"}, template="plotly_dark", opacity=0.7)
    fig3.update_layout(plot_bgcolor="#1e2130", paper_bgcolor="#1e2130")
    st.plotly_chart(fig3, use_container_width=True)

elif page == "📊 Exploratory Analysis":
    st.title("📊 Exploratory Data Analysis")
    st.divider()
    st.subheader("Raw Data Preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🌡️ Temperature Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=df["Air_Temp_K"], name="Air Temp", opacity=0.7, marker_color="#00c9ff"))
        fig.add_trace(go.Histogram(x=df["Process_Temp_K"], name="Process Temp", opacity=0.7, marker_color="#ff6b6b"))
        fig.update_layout(barmode="overlay", template="plotly_dark", plot_bgcolor="#1e2130", paper_bgcolor="#1e2130")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("⚙️ RPM vs Torque")
        fig2 = px.scatter(df.sample(500, random_state=7), x="Rotational_Speed", y="Torque_Nm",
                          color="Machine_Failure", color_discrete_map={0:"#00cc88",1:"#ff4b4b"},
                          template="plotly_dark", opacity=0.6)
        fig2.update_layout(plot_bgcolor="#1e2130", paper_bgcolor="#1e2130")
        st.plotly_chart(fig2, use_container_width=True)
    st.subheader("📦 Correlation Heatmap")
    num_cols = ["Air_Temp_K","Process_Temp_K","Rotational_Speed","Torque_Nm","Tool_Wear_Min","Machine_Failure"]
    fig3 = px.imshow(df[num_cols].corr().round(2), text_auto=True,
                     color_continuous_scale="RdBu_r", template="plotly_dark")
    fig3.update_layout(paper_bgcolor="#1e2130")
    st.plotly_chart(fig3, use_container_width=True)
    st.subheader("📊 Tool Wear by Failure Status")
    fig4 = px.box(df, x="Machine_Failure", y="Tool_Wear_Min", color="Machine_Failure",
                  color_discrete_map={0:"#00cc88",1:"#ff4b4b"}, template="plotly_dark", points="outliers")
    fig4.update_layout(plot_bgcolor="#1e2130", paper_bgcolor="#1e2130")
    st.plotly_chart(fig4, use_container_width=True)

elif page == "🤖 ML Model Performance":
    st.title("🤖 Random Forest — Model Performance")
    st.divider()
    r = metrics["report"]
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Accuracy",  f"{metrics['accuracy']}%")
    c2.metric("ROC-AUC",   f"{metrics['roc_auc']}%")
    c3.metric("Precision", f"{round(r['1']['precision']*100,1)}%")
    c4.metric("Recall",    f"{round(r['1']['recall']*100,1)}%")
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🎯 Feature Importance")
        feat_df = pd.DataFrame({"Feature":metrics["feature_names"],"Importance":model.feature_importances_})
        feat_df = feat_df.sort_values("Importance", ascending=True)
        fig = px.bar(feat_df, x="Importance", y="Feature", orientation="h", color="Importance",
                     color_continuous_scale="Blues", template="plotly_dark",
                     text=feat_df["Importance"].round(3))
        fig.update_layout(plot_bgcolor="#1e2130", paper_bgcolor="#1e2130", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.info("💡 Tool Wear & Torque are strongest predictors — matches real steel plant domain knowledge.")
    with col2:
        st.subheader("📊 Confusion Matrix")
        cm = np.array(metrics["cm"])
        labs = ["No Failure","Failure"]
        fig2 = px.imshow(cm, text_auto=True, x=labs, y=labs,
                         color_continuous_scale="Blues", template="plotly_dark",
                         labels=dict(x="Predicted",y="Actual"))
        fig2.update_layout(paper_bgcolor="#1e2130")
        st.plotly_chart(fig2, use_container_width=True)
        tn,fp,fn,tp = cm.ravel()
        st.markdown(
            f"<div class='card'>✅ Failures Caught: <b>{tp}</b> | ⚠️ Missed: <b>{fn}</b><br>"
            f"🔇 False Alarms: <b>{fp}</b> | ✅ Healthy Confirmed: <b>{tn}</b></div>",
            unsafe_allow_html=True)
    st.divider()
    st.markdown("""
| Why Random Forest | Explanation |
|---|---|
| Handles rare failures | class_weight balanced corrects 4% failure rate imbalance |
| Feature importance | Shows which sensor matters most to plant manager |
| Noise resistant | Averages 150 trees — handles noisy sensor data |
| Interpretable | Every decision can be explained unlike neural networks |
""")

elif page == "⚡ Live Prediction & Alert":
    st.title("⚡ Live Machine Failure Prediction")
    st.divider()
    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.subheader("🎛️ Input Sensor Readings")
        m_type    = st.selectbox("Machine Type", ["Blast Furnace","Rolling Mill","Continuous Caster","Hot Strip Mill"])
        air_temp  = st.slider("Air Temperature (K)", 290.0, 315.0, 300.0, 0.1)
        proc_temp = st.slider("Process Temperature (K)", 300.0, 330.0, 310.0, 0.1)
        rpm       = st.slider("Rotational Speed (RPM)", 1000, 2000, 1500)
        torque    = st.slider("Torque (Nm)", 10.0, 80.0, 40.0, 0.5)
        tool_wear = st.slider("Tool Wear (min)", 0, 250, 100)
        btn       = st.button("🔍 Predict Failure Risk", type="primary", use_container_width=True)
    with col2:
        st.subheader("📡 Prediction Output")
        if btn:
            enc      = le.transform([m_type])[0]
            proba    = model.predict_proba(np.array([[air_temp,proc_temp,rpm,torque,tool_wear,enc]]))[0][1]
            risk_pct = round(proba*100, 1)
            color    = "#ff4b4b" if risk_pct>60 else "#ffa500" if risk_pct>30 else "#00cc88"
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=risk_pct,
                title={"text":"Failure Probability (%)","font":{"color":"white"}},
                gauge={"axis":{"range":[0,100]},"bar":{"color":color},"bgcolor":"#1e2130",
                       "steps":[{"range":[0,30],"color":"#0f2d0f"},
                                {"range":[30,60],"color":"#2d250f"},
                                {"range":[60,100],"color":"#2d0f0f"}]},
                number={"suffix":"%","font":{"color":"white","size":40}}
            ))
            fig.update_layout(paper_bgcolor="#1e2130", font_color="white", height=300)
            st.plotly_chart(fig, use_container_width=True)
            if risk_pct > 60:
                st.markdown(
                    f"<div class='alert-red'>🚨 <b>CRITICAL — {m_type}</b><br>"
                    f"Risk: <b>{risk_pct}%</b> | Schedule immediate maintenance.</div>",
                    unsafe_allow_html=True)
            elif risk_pct > 30:
                st.markdown(
                    f"<div class='alert-yellow'>⚠️ <b>WARNING — {m_type}</b><br>"
                    f"Risk: <b>{risk_pct}%</b> | Plan preventive maintenance within 48 hours.</div>",
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    f"<div class='alert-green'>✅ <b>HEALTHY — {m_type}</b><br>"
                    f"Risk: <b>{risk_pct}%</b> | Normal operation. Continue scheduled maintenance.</div>",
                    unsafe_allow_html=True)
            st.session_state["pred"] = {
                "machine_type":m_type,"air_temp":air_temp,"proc_temp":proc_temp,
                "rpm":rpm,"torque":torque,"tool_wear":tool_wear,"risk_pct":risk_pct
            }
            st.info("👉 Go to AI Explainer tab for plain-English explanation.")
        else:
            st.markdown(
                "<div class='card' style='text-align:center;padding:60px'>"
                "<h3>👈 Set sensor values and click Predict</h3></div>",
                unsafe_allow_html=True)

elif page == "🧠 AI Explainer (Claude)":
    st.title("🧠 AI Explainer — Powered by Claude")
    st.markdown("Translates ML predictions into plain English for plant managers and operations teams")
    st.divider()
    api_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...")
    if "pred" in st.session_state:
        p = st.session_state["pred"]
        st.markdown(
            "<div class='card'><b>Last Prediction:</b> " + p["machine_type"] +
            " | Risk: " + str(p["risk_pct"]) + "%" +
            " | Tool Wear: " + str(p["tool_wear"]) + " min" +
            " | Torque: " + str(p["torque"]) + " Nm</div>",
            unsafe_allow_html=True)
    else:
        st.info("💡 Run a prediction on the Live Prediction tab first.")
    st.divider()
    audience = st.selectbox("Explain to:", ["Plant Manager (Non-technical)","Data Science Team","Maintenance Engineer"])
    custom_q = st.text_area("Your Question", placeholder="e.g. What should I do about this machine today?")
    if st.button("🧠 Generate AI Explanation", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please enter your Anthropic API Key.")
        elif "pred" not in st.session_state:
            st.error("Please run a prediction first.")
        else:
            p = st.session_state["pred"]
            q = custom_q if custom_q else "Explain the failure risk and what action should be taken."
            prompt = (
                "You are an expert data scientist at a steel plant.\n"
                "Machine: " + p["machine_type"] + " | Failure Probability: " + str(p["risk_pct"]) + "%\n"
                "Sensors: Air Temp " + str(p["air_temp"]) + "K"
                " | Process Temp " + str(p["proc_temp"]) + "K"
                " | RPM " + str(p["rpm"])
                " | Torque " + str(p["torque"]) + "Nm"
                " | Tool Wear " + str(p["tool_wear"]) + " min\n"
                "Model: Random Forest on 2000 steel plant records. Top features: Tool Wear, Torque.\n"
                "Audience: " + audience + " | Question: " + q + "\n"
                "Give a clear actionable explanation under 200 words."
            )
            with st.spinner("Claude is analyzing..."):
                try:
                    client = anthropic.Anthropic(api_key=api_key)
                    resp = client.messages.create(
                        model="claude-sonnet-4-20250514", max_tokens=500,
                        messages=[{"role":"user","content":prompt}]
                    )
                    st.markdown(
                        "<div class='card'><h4>🧠 Claude Explanation</h4><p>" +
                        resp.content[0].text + "</p></div>",
                        unsafe_allow_html=True)
                    with st.expander("🔍 Prompt sent to Claude"):
                        st.code(prompt, language="text")
                except Exception as e:
                    st.error("Error: " + str(e))
    st.divider()
    st.markdown("> The model predicts failure. The AI Explainer bridges the gap — turning a probability score into a Monday morning action for plant managers.")
