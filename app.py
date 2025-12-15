import streamlit as st

st.title("IntelliGiant Real Estate Investment Advisor")

# --- Minimal form (3 mandatory inputs) ---
with st.form("advisor_form"):
    st.subheader("Core investment inputs")
    location = st.selectbox("📍 Location", ["Mumbai", "Pune", "Nashik", "Thane", "Nagpur", "Bengaluru", "Hyderabad"])
    budget = st.number_input("💰 Budget (₹)", min_value=100000.0, step=50000.0, format="%.0f")
    horizon_years = st.slider("🕰️ Investment horizon (years)", min_value=1, max_value=20, value=5)

    # --- Optional advanced inputs (only if user wants) ---
    show_advanced = st.checkbox("Add more details (optional)")

    if show_advanced:
        st.subheader("Advanced preferences")
        risk_tolerance = st.selectbox("⚖️ Risk tolerance", ["Low", "Medium", "High"])
        property_type = st.selectbox("🏠 Property type", ["Residential", "Commercial", "Plot"])
        use_loan = st.selectbox("🏦 Using loan?", ["No", "Yes"])
        expected_rent_yield = st.number_input("📈 Expected gross rent yield (%)", min_value=0.0, max_value=20.0, step=0.1)
        maintenance_rate = st.number_input("🧰 Maintenance rate (% of value per year)", min_value=0.0, max_value=5.0, step=0.1)
        vacancy_months = st.slider("🚪 Vacancy (months/year)", min_value=0, max_value=12, value=1)

    submit = st.form_submit_button("Get Investment Advice")

# --- Output (call your existing backend; pass defaults for missing advanced inputs) ---
if submit:
    # Safe defaults so your backend stays unchanged:
    risk_tolerance = locals().get("risk_tolerance", "Medium")
    property_type = locals().get("property_type", "Residential")
    use_loan = locals().get("use_loan", "No")
    expected_rent_yield = locals().get("expected_rent_yield", 3.5)
    maintenance_rate = locals().get("maintenance_rate", 1.0)
    vacancy_months = locals().get("vacancy_months", 1)

    # Example: call your advisor function (keep existing signature)
    # advice = advisor_predict(
    #     location=location,
    #     budget=budget,
    #     horizon_years=horizon_years,
    #     risk_tolerance=risk_tolerance,
    #     property_type=property_type,
    #     use_loan=use_loan,
    #     expected_rent_yield=expected_rent_yield,
    #     maintenance_rate=maintenance_rate,
    #     vacancy_months=vacancy_months,
    # )

    # --- UI: show recommendations (replace with your 'advice' object) ---
    st.success("Recommended strategy: Residential buy-to-let in prime micro-market")
    cols = st.columns(3)
    with cols[0]:
        st.metric("Estimated annual yield", "4.2%", "+0.7% vs city avg")
    with cols[1]:
        st.metric("Projected 5-year ROI", "31%", "Moderate risk")
    with cols[2]:
        st.metric("Cash flow (₹/mo)", "₹12,500", "After costs")

    st.subheader("Rationale")
    st.write(
        f"- Location: {location} with stable rental demand\n"
        f"- Budget fit: Properties within ₹{budget:,.0f}\n"
        f"- Horizon: {horizon_years} years favors balanced yield + appreciation"
    )

st.caption("Powered by MLflow, Streamlit, and Scikit-learn | Developed by Gayatri Khairnar")