"""
AI Credit Decision Assistant — Macro-Financial Repayment Burden Analysis
Research MVP for dissertation purposes.
NOT financial advice. NOT a credit score. NOT a bank decision.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Credit Decision Assistant",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# CUSTOM CSS  (blue palette matching HTML MVP)
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Segoe UI', system-ui, sans-serif;
}
.main > .block-container {
    padding: 1.6rem 2rem 3rem;
    max-width: 960px;
}

/* ── Header banner ── */
.header-banner {
    background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 60%, #3b82f6 100%);
    border-radius: 18px;
    padding: 28px 32px 24px;
    color: white;
    margin-bottom: 1.4rem;
}
.header-banner h1 {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    margin-bottom: 6px;
    color: white;
}
.header-banner p {
    font-size: 0.95rem;
    opacity: 0.85;
    margin: 0;
}

/* ── Section headings ── */
.section-label {
    font-size: 0.75rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #2563eb;
    margin-bottom: 0.4rem;
}
.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #0c1829;
    margin-bottom: 1rem;
}

/* ── Result cards ── */
.metric-card {
    background: #fff;
    border: 1.5px solid #dde5f4;
    border-radius: 16px;
    padding: 18px 20px;
    text-align: center;
}
.metric-card .val {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #1d4ed8;
}
.metric-card .lbl {
    font-size: 0.78rem;
    font-weight: 600;
    color: #536175;
    margin-top: 4px;
}

/* ── Burden pill ── */
.burden-low  { background:#f0fdfa; border:1.5px solid #6ee7b7; border-radius:999px; padding:6px 18px; color:#0d9488; font-weight:800; display:inline-block; }
.burden-mod  { background:#fffbeb; border:1.5px solid #fcd34d; border-radius:999px; padding:6px 18px; color:#b45309; font-weight:800; display:inline-block; }
.burden-high { background:#fff7ed; border:1.5px solid #fdba74; border-radius:999px; padding:6px 18px; color:#c2410c; font-weight:800; display:inline-block; }
.burden-crit { background:#fef2f2; border:1.5px solid #fca5a5; border-radius:999px; padding:6px 18px; color:#b91c1c; font-weight:800; display:inline-block; }

/* ── Recommendation box ── */
.rec-box {
    border-radius: 16px;
    padding: 20px 22px;
    margin-top: 1rem;
}
.rec-low  { background:#f0fdfa; border:1.5px solid #6ee7b7; }
.rec-mod  { background:#fffbeb; border:1.5px solid #fcd34d; }
.rec-high { background:#fff7ed; border:1.5px solid #fdba74; }
.rec-crit { background:#fef2f2; border:1.5px solid #fca5a5; }

/* ── Macro info box ── */
.macro-box {
    background: #eef4ff;
    border: 1.5px solid #c7d8ff;
    border-radius: 16px;
    padding: 18px 22px;
    margin-top: 1rem;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #f8faff;
    border: 1px solid #dde5f4;
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 0.78rem;
    color: #536175;
    margin-top: 1.5rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MACRO-FINANCIAL CONTEXT  (Uzbekistan, 2024 Q4)
# ─────────────────────────────────────────────
MACRO = {
    "country": "Uzbekistan",
    "inflation_yoy_pct": 7.2,
    "policy_rate_pct": 13.5,
    "nominal_wage_monthly_approx": 6_441_603.72,
    "real_wage_growth_pct": 9.66,
    "real_policy_rate_pct": 6.3,
    "debt_burden_indicator_pct": 35.57,
    "predicted_macro_pressure": "Medium",
}

MACRO_PRESSURE_WEIGHT = {"Low": 0.0, "Medium": 0.05, "High": 0.12}


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def annuity_payment(principal: float, annual_rate_pct: float, months: int) -> float:
    """Standard annuity (equal monthly payment) formula."""
    if annual_rate_pct <= 0:
        return principal / months if months > 0 else 0
    r = annual_rate_pct / 100 / 12
    return principal * r * (1 + r) ** months / ((1 + r) ** months - 1)


def fmt_uzs(val: float) -> str:
    """Format value as UZS with thousands separator."""
    return f"{val:,.0f} UZS"


def burden_label(ratio: float) -> tuple[str, str]:
    """Return (label, css_class) for a PTI/burden ratio."""
    if ratio < 0.30:
        return "Low", "low"
    elif ratio < 0.40:
        return "Moderate", "mod"
    elif ratio < 0.50:
        return "High", "high"
    else:
        return "Critical", "crit"


def timing_risk(salary_day: int, payment_day: int) -> str:
    """Evaluate payment-date vs salary-date timing."""
    diff = payment_day - salary_day
    if diff > 2:
        return "low"       # payment well after salary
    elif diff >= 0:
        return "moderate"  # same day or just after
    else:
        return "high"      # payment before salary


def build_monthly_forecast(
    monthly_payment: float,
    income: float,
    essential_expenses: float,
    existing_payments: float,
    loan_term_months: int,
    inflation_annual_pct: float,
    real_wage_growth_pct: float,
    macro_pressure: str,
) -> pd.DataFrame:
    """
    Simplified month-by-month forecast.
    - Income grows at (real_wage_growth_pct / 12) per month
    - Expenses inflate at (inflation_annual_pct / 12) per month
    - Macro pressure adds a small friction multiplier on the burden ratio
    """
    rows = []
    pressure_add = MACRO_PRESSURE_WEIGHT.get(macro_pressure, 0.05)
    inc = income
    exp = essential_expenses
    for m in range(1, loan_term_months + 1):
        total_obligations = monthly_payment + existing_payments + exp
        free_cash = inc - total_obligations
        pti = monthly_payment / inc if inc > 0 else 0
        tdb = (monthly_payment + existing_payments) / inc if inc > 0 else 0
        adj_tdb = min(tdb + pressure_add, 1.0)
        lbl, _ = burden_label(adj_tdb)
        rows.append({
            "Month": m,
            "Income (UZS)": round(inc),
            "Monthly Payment (UZS)": round(monthly_payment),
            "Expenses (UZS)": round(exp),
            "Free Cash (UZS)": round(free_cash),
            "PTI %": round(pti * 100, 1),
            "Total Debt Burden %": round(adj_tdb * 100, 1),
            "Burden Level": lbl,
        })
        # apply monthly growth
        inc  *= (1 + real_wage_growth_pct / 100 / 12)
        exp  *= (1 + inflation_annual_pct / 100 / 12)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
  <h1>💳 AI Credit Decision Assistant</h1>
  <p>Exploratory macro-financial repayment burden analysis for responsible borrowing recommendations — Uzbekistan context</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────
st.markdown("### 📋 Your Financial Information")

with st.form("credit_form"):

    # ── Section 1: Income & expenses ──
    st.markdown('<div class="section-label">Section 1 — Income & Expenses</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        monthly_income = st.number_input(
            "Monthly net income (UZS)",
            min_value=0.0, value=5_000_000.0, step=100_000.0,
            help="Your take-home salary or main income after taxes."
        )
    with c2:
        essential_expenses = st.number_input(
            "Essential monthly expenses (UZS)",
            min_value=0.0, value=1_500_000.0, step=50_000.0,
            help="Rent, utilities, food, transport — non-negotiable costs."
        )
    with c3:
        existing_loan_payments = st.number_input(
            "Existing loan payments / month (UZS)",
            min_value=0.0, value=0.0, step=50_000.0,
            help="Sum of all current monthly debt obligations."
        )

    st.markdown("---")

    # ── Section 2: Loan parameters ──
    st.markdown('<div class="section-label">Section 2 — Loan Parameters</div>', unsafe_allow_html=True)
    c4, c5, c6 = st.columns(3)
    with c4:
        loan_amount = st.number_input(
            "Loan amount requested (UZS)",
            min_value=0.0, value=10_000_000.0, step=500_000.0
        )
    with c5:
        loan_term_months = st.number_input(
            "Loan term (months)",
            min_value=1, max_value=360, value=12, step=1
        )
    with c6:
        annual_interest_rate = st.number_input(
            "Annual interest rate (%)",
            min_value=0.0, max_value=100.0, value=24.0, step=0.5,
            help="Nominal annual interest rate offered by the lender."
        )

    st.markdown("---")

    # ── Section 3: Timing ──
    st.markdown('<div class="section-label">Section 3 — Payment Timing</div>', unsafe_allow_html=True)
    c7, c8 = st.columns(2)
    with c7:
        salary_day = st.slider(
            "Salary arrival day of month",
            min_value=1, max_value=31, value=5,
            help="Which calendar day does your salary typically arrive?"
        )
    with c8:
        payment_due_day = st.slider(
            "Loan payment due day of month",
            min_value=1, max_value=31, value=10,
            help="Which calendar day is the loan repayment due?"
        )

    st.markdown("---")

    # ── Section 4: Context questions ──
    st.markdown('<div class="section-label">Section 4 — Additional Context</div>', unsafe_allow_html=True)
    c9, c10 = st.columns(2)
    with c9:
        credit_purpose = st.selectbox(
            "Purpose of the loan",
            ["Emergency / health", "Education", "Home repair / renovation",
             "Business / investment", "Consumer goods", "Travel / entertainment",
             "Refinancing existing debt", "Other"]
        )
        salary_stable = st.radio(
            "Is your income stable / regular?",
            ["Yes", "No — variable or irregular"], horizontal=True
        )
    with c10:
        knows_penalties = st.radio(
            "Do you know all fees and early-repayment penalties?",
            ["Yes", "Not fully"], horizontal=True
        )
        current_savings = st.number_input(
            "Current savings / buffer (UZS, optional)",
            min_value=0.0, value=0.0, step=100_000.0,
            help="Leave 0 if you prefer not to share."
        )

    submitted = st.form_submit_button("🔍 Analyse Repayment Burden", use_container_width=True)


# ─────────────────────────────────────────────
# CALCULATIONS & RESULTS
# ─────────────────────────────────────────────
if submitted:

    # ── Core calculations ──
    monthly_payment  = annuity_payment(loan_amount, annual_interest_rate, loan_term_months)
    total_repayable  = monthly_payment * loan_term_months
    total_interest   = total_repayable - loan_amount
    pti              = monthly_payment / monthly_income if monthly_income > 0 else 0
    total_debt_burden = (monthly_payment + existing_loan_payments) / monthly_income if monthly_income > 0 else 0
    free_cash        = monthly_income - essential_expenses - existing_loan_payments - monthly_payment
    income_vs_avg    = monthly_income / MACRO["nominal_wage_monthly_approx"]
    timing           = timing_risk(salary_day, payment_due_day)
    macro_pressure   = MACRO["predicted_macro_pressure"]
    pressure_add     = MACRO_PRESSURE_WEIGHT[macro_pressure]
    adj_tdb          = min(total_debt_burden + pressure_add, 1.0)

    lbl, cls = burden_label(adj_tdb)

    # ── Reasons list ──
    reasons = []
    if pti > 0.45:
        reasons.append(f"⚠️ Payment-to-income ratio is very high ({pti*100:.0f}% of income).")
    elif pti > 0.30:
        reasons.append(f"📊 Payment-to-income ratio is moderate ({pti*100:.0f}% of income).")
    if adj_tdb > 0.50:
        reasons.append(f"⚠️ Total debt burden exceeds 50% of income — critical threshold.")
    if timing == "high":
        reasons.append("📅 Payment is due before your salary arrives — liquidity risk.")
    elif timing == "moderate":
        reasons.append("📅 Payment due on or just after salary day — minor timing risk.")
    if free_cash < 0:
        reasons.append("🔴 Insufficient free cash after all obligations — budget deficit.")
    if salary_stable == "No — variable or irregular":
        reasons.append("📉 Variable income increases repayment risk under adverse conditions.")
    if knows_penalties == "Not fully":
        reasons.append("❓ Hidden fees or penalties may increase the real cost of the loan.")
    if credit_purpose in ["Travel / entertainment", "Consumer goods"]:
        reasons.append("💬 Non-essential credit purpose — consider whether this is urgent.")
    if macro_pressure == "Medium":
        reasons.append(f"🌐 Medium macro pressure: inflation {MACRO['inflation_yoy_pct']}% | policy rate {MACRO['policy_rate_pct']}%.")
    if income_vs_avg < 0.8:
        reasons.append(f"📊 Your income is below the national average salary ({income_vs_avg*100:.0f}% of avg).")

    if not reasons:
        reasons.append("✅ All key indicators are within acceptable thresholds.")

    # ── Recommendation text ──
    rec_map = {
        "Low":      ("✅ Repayment appears manageable",
                     "Based on your inputs and current macro context, the repayment burden is within a low-risk range. Ensure you maintain a savings buffer equal to 1–2 months of payments."),
        "Moderate": ("⚠️ Proceed with caution",
                     "The repayment burden is moderate. Consider whether you can reduce the loan amount or extend the term to lower monthly obligations. Build a financial buffer before committing."),
        "High":     ("🔶 High burden — reconsider the terms",
                     "The repayment burden is high relative to your income and macro conditions. We recommend reducing the loan amount, extending the term, or postponing until income is higher."),
        "Critical": ("🔴 Critical burden — loan likely unsustainable",
                     "The combined debt burden exceeds a safe threshold. Taking on this loan carries significant financial risk. Explore alternatives: smaller loan, longer term, or wait for better macro conditions."),
    }
    rec_title, rec_body = rec_map[lbl]

    # ─────────────────────────────────────────
    # RESULTS DISPLAY
    # ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Repayment Burden Analysis Results")

    # Key metrics row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="val">{fmt_uzs(monthly_payment)}</div>
          <div class="lbl">Monthly Payment</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="val">{pti*100:.1f}%</div>
          <div class="lbl">Payment-to-Income Ratio</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="val">{adj_tdb*100:.1f}%</div>
          <div class="lbl">Total Debt Burden (adj.)</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        color = "#0d9488" if free_cash >= 0 else "#b91c1c"
        st.markdown(f"""
        <div class="metric-card">
          <div class="val" style="color:{color}">{fmt_uzs(free_cash)}</div>
          <div class="lbl">Free Cash After Payments</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Secondary metrics row
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="val">{fmt_uzs(total_repayable)}</div>
          <div class="lbl">Total Repayable</div>
        </div>""", unsafe_allow_html=True)
    with s2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="val">{fmt_uzs(total_interest)}</div>
          <div class="lbl">Total Interest Cost</div>
        </div>""", unsafe_allow_html=True)
    with s3:
        timing_color = {"low": "#0d9488", "moderate": "#b45309", "high": "#b91c1c"}[timing]
        timing_txt   = {"low": "✅ Low Risk", "moderate": "⚠️ Moderate", "high": "🔴 High Risk"}[timing]
        st.markdown(f"""
        <div class="metric-card">
          <div class="val" style="color:{timing_color}; font-size:1.1rem">{timing_txt}</div>
          <div class="lbl">Payment Timing Risk</div>
        </div>""", unsafe_allow_html=True)
    with s4:
        st.markdown(f"""
        <div class="metric-card">
          <div class="val">{income_vs_avg*100:.0f}%</div>
          <div class="lbl">Income vs National Avg</div>
        </div>""", unsafe_allow_html=True)

    # ── Burden label ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f'<b>Overall Repayment Burden:</b>&nbsp;&nbsp;'
        f'<span class="burden-{cls}">{lbl}</span>',
        unsafe_allow_html=True
    )

    # ── Reasons ──
    st.markdown("<br>**Key Factors:**", unsafe_allow_html=True)
    for r in reasons:
        st.markdown(f"- {r}")

    # ── Recommendation box ──
    st.markdown(f"""
    <div class="rec-box rec-{cls}">
      <strong>{rec_title}</strong><br>
      <span style="font-size:0.92rem">{rec_body}</span>
    </div>""", unsafe_allow_html=True)

    # ─────────────────────────────────────────
    # MACRO-FINANCIAL CONTEXT SECTION
    # ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🌐 Macro-Financial Context Used in This Calculation")

    st.markdown(f"""
    <div class="macro-box">
      <table style="width:100%; border-collapse:collapse; font-size:0.9rem;">
        <tr><td style="padding:6px 10px; color:#536175; width:55%"><b>Country</b></td>
            <td style="padding:6px 10px; font-weight:700">{MACRO['country']}</td></tr>
        <tr style="background:#e8f0ff33"><td style="padding:6px 10px; color:#536175"><b>Inflation rate (YoY)</b></td>
            <td style="padding:6px 10px; font-weight:700">{MACRO['inflation_yoy_pct']}%</td></tr>
        <tr><td style="padding:6px 10px; color:#536175"><b>Policy / refinancing rate</b></td>
            <td style="padding:6px 10px; font-weight:700">{MACRO['policy_rate_pct']}%</td></tr>
        <tr style="background:#e8f0ff33"><td style="padding:6px 10px; color:#536175"><b>Real policy rate</b></td>
            <td style="padding:6px 10px; font-weight:700">{MACRO['real_policy_rate_pct']}%</td></tr>
        <tr><td style="padding:6px 10px; color:#536175"><b>Average monthly salary (nominal)</b></td>
            <td style="padding:6px 10px; font-weight:700">{fmt_uzs(MACRO['nominal_wage_monthly_approx'])}</td></tr>
        <tr style="background:#e8f0ff33"><td style="padding:6px 10px; color:#536175"><b>Real wage growth</b></td>
            <td style="padding:6px 10px; font-weight:700">{MACRO['real_wage_growth_pct']}%</td></tr>
        <tr><td style="padding:6px 10px; color:#536175"><b>Macro-level debt burden indicator</b></td>
            <td style="padding:6px 10px; font-weight:700">{MACRO['debt_burden_indicator_pct']}%</td></tr>
        <tr style="background:#e8f0ff33"><td style="padding:6px 10px; color:#536175"><b>Predicted macro repayment pressure</b></td>
            <td style="padding:6px 10px; font-weight:700">{MACRO['predicted_macro_pressure']}</td></tr>
        <tr><td style="padding:6px 10px; color:#536175"><b>Your income vs national average</b></td>
            <td style="padding:6px 10px; font-weight:700">{income_vs_avg*100:.1f}% of avg salary</td></tr>
      </table>
      <p style="font-size:0.78rem; color:#536175; margin-top:12px; margin-bottom:0">
        Macro data reflects Uzbekistan 2024 Q4 indicators embedded in the model. 
        Source: Central Bank of Uzbekistan, State Statistics Committee.
      </p>
    </div>""", unsafe_allow_html=True)

    # ─────────────────────────────────────────
    # FORECAST CHART
    # ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📈 Repayment Burden Forecast Over Loan Term")
    st.caption(
        "Simplified projection: income grows at real wage growth rate; expenses inflate at CPI rate; "
        "macro pressure friction is applied to the total debt burden ratio each month."
    )

    forecast_df = build_monthly_forecast(
        monthly_payment     = monthly_payment,
        income              = monthly_income,
        essential_expenses  = essential_expenses,
        existing_payments   = existing_loan_payments,
        loan_term_months    = loan_term_months,
        inflation_annual_pct= MACRO["inflation_yoy_pct"],
        real_wage_growth_pct= MACRO["real_wage_growth_pct"],
        macro_pressure      = macro_pressure,
    )

    # ── Matplotlib chart ──
    COLOR_MAP = {"Low": "#0d9488", "Moderate": "#b45309", "High": "#c2410c", "Critical": "#b91c1c"}

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), facecolor="#f6f9ff")
    fig.subplots_adjust(hspace=0.45)

    # subplot 1: PTI % over time
    ax1 = axes[0]
    ax1.set_facecolor("#ffffff")
    ax1.plot(forecast_df["Month"], forecast_df["PTI %"],
             color="#2563eb", linewidth=2.2, label="PTI %")
    ax1.axhline(30, color="#0d9488", linestyle="--", linewidth=1, alpha=0.7, label="30% threshold")
    ax1.axhline(40, color="#b45309", linestyle="--", linewidth=1, alpha=0.7, label="40% threshold")
    ax1.axhline(50, color="#b91c1c", linestyle="--", linewidth=1, alpha=0.7, label="50% threshold")
    ax1.set_title("Payment-to-Income Ratio (%) over Loan Term", fontsize=10, fontweight="bold", color="#0c1829")
    ax1.set_xlabel("Month", fontsize=8, color="#536175")
    ax1.set_ylabel("PTI %", fontsize=8, color="#536175")
    ax1.legend(fontsize=7, framealpha=0.7)
    ax1.tick_params(labelsize=7)
    ax1.spines[["top","right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.25)

    # subplot 2: Free cash over time
    ax2 = axes[1]
    ax2.set_facecolor("#ffffff")
    colors_bar = [COLOR_MAP.get(l, "#2563eb") for l in forecast_df["Burden Level"]]
    ax2.bar(forecast_df["Month"], forecast_df["Free Cash (UZS)"] / 1_000_000,
            color=colors_bar, alpha=0.85, width=0.8)
    ax2.axhline(0, color="#b91c1c", linewidth=1.2, linestyle="-")
    ax2.set_title("Projected Free Cash After All Obligations (million UZS)", fontsize=10, fontweight="bold", color="#0c1829")
    ax2.set_xlabel("Month", fontsize=8, color="#536175")
    ax2.set_ylabel("Free Cash (M UZS)", fontsize=8, color="#536175")
    ax2.tick_params(labelsize=7)
    ax2.spines[["top","right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.25)

    # legend for bar colours
    patches = [mpatches.Patch(color=v, label=k) for k, v in COLOR_MAP.items()]
    ax2.legend(handles=patches, fontsize=7, framealpha=0.7, title="Burden Level", title_fontsize=7)

    st.pyplot(fig)
    plt.close(fig)

    # ── Data table (expandable) ──
    with st.expander("📋 View full monthly forecast table"):
        st.dataframe(
            forecast_df.style.background_gradient(
                subset=["Total Debt Burden %"], cmap="RdYlGn_r"
            ).format({
                "Income (UZS)": "{:,.0f}",
                "Monthly Payment (UZS)": "{:,.0f}",
                "Expenses (UZS)": "{:,.0f}",
                "Free Cash (UZS)": "{:,.0f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    # ─────────────────────────────────────────
    # DISCLAIMER
    # ─────────────────────────────────────────
    st.markdown("""
    <div class="disclaimer">
      <strong>⚠️ Research Disclaimer</strong><br>
      This is a research MVP created for dissertation demonstration purposes only.
      It is <u>not financial advice</u>, <u>not a credit score</u>, <u>not a bank decision system</u>,
      and does <u>not approve or reject credit applications</u>.
      All results are indicative and exploratory.
      Macro-financial data is embedded from public sources (Central Bank of Uzbekistan, State Statistics Committee, 2024 Q4).
      Always consult a qualified financial advisor before making borrowing decisions.
    </div>
    """, unsafe_allow_html=True)

else:
    # ── Landing state ──
    st.info(
        "👆 Fill in your financial details above and click **Analyse Repayment Burden** "
        "to see your personalised macro-financial repayment assessment.",
        icon="💡"
    )

    st.markdown("""
    <div class="macro-box">
      <b>📌 What this tool does</b><br><br>
      This assistant combines your personal financial inputs with embedded macro-financial indicators
      for Uzbekistan to estimate your repayment burden — not to approve or reject credit, but to help you
      make a more informed and responsible borrowing decision.<br><br>
      <b>Inputs used:</b> income, loan parameters, expenses, existing debt, payment timing<br>
      <b>Macro context:</b> inflation, policy rate, wage growth, debt burden indicator (Uzbekistan 2024 Q4)<br>
      <b>Outputs:</b> monthly payment, PTI ratio, total debt burden, free cash, forecast chart
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer">
      <strong>⚠️ Research Disclaimer</strong><br>
      This is a research MVP for dissertation purposes only. Not financial advice. Not a credit score. Not a bank decision.
    </div>
    """, unsafe_allow_html=True)
