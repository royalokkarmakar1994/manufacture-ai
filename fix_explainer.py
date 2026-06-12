import streamlit as st

def show_explainer(model_data):
    st.title("🧠 AI Explainer — Powered by Claude")
    st.markdown("Translates ML predictions into plain English for plant managers")
    st.divider()

    api_key = st.text_input("Anthropic API Key", type="password", placeholder="sk-ant-...")

    if "pred" in st.session_state:
        p = st.session_state["pred"]
        info = p["machine_type"] + " | Risk: " + str(p["risk_pct"]) + "% | Tool Wear: " + str(p["tool_wear"]) + " min"
        st.markdown("<div class='card'><b>Last Prediction:</b> " + info + "</div>", unsafe_allow_html=True)
    else:
        st.info("Run a prediction on the Live Prediction tab first.")
        return

    st.divider()
    audience = st.selectbox("Explain to:", ["Plant Manager (Non-technical)","Data Science Team","Maintenance Engineer"])
    custom_q = st.text_area("Your Question", placeholder="What should I do about this machine today?")

    if st.button("🧠 Generate AI Explanation", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please enter your Anthropic API Key.")
            return

        p = st.session_state["pred"]
        q = custom_q if custom_q else "Explain the failure risk and what action should be taken."

        lines = []
        lines.append("You are an expert data scientist at a steel plant.")
        lines.append("Machine: " + p["machine_type"] + " | Failure Probability: " + str(p["risk_pct"]) + "%")
        lines.append("Air Temp: " + str(p["air_temp"]) + "K | Process Temp: " + str(p["proc_temp"]) + "K")
        lines.append("RPM: " + str(p["rpm"]) + " | Torque: " + str(p["torque"]) + "Nm | Tool Wear: " + str(p["tool_wear"]) + " min")
        lines.append("Model: Random Forest. Top features: Tool Wear and Torque.")
        lines.append("Audience: " + audience)
        lines.append("Question: " + q)
        lines.append("Give a clear actionable explanation under 200 words.")
        prompt = "\n".join(lines)

        with st.spinner("Claude is analyzing..."):
            try:
                import anthropic
                client = anthropic.Anthropic(api_key=api_key)
                resp = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=500,
                    messages=[{"role": "user", "content": prompt}]
                )
                result = resp.content[0].text
                st.markdown("<div class='card'><h4>🧠 Claude Explanation</h4><p>" + result + "</p></div>", unsafe_allow_html=True)
                with st.expander("🔍 Prompt sent to Claude"):
                    st.code(prompt)
            except Exception as e:
                st.error("Error: " + str(e))

    st.divider()
    st.markdown("> The model predicts failure. The AI Explainer bridges the gap — turning a probability score into a Monday morning action.")
