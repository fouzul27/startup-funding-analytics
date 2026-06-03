import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import re
from groq import Groq

st.set_page_config(
    page_title="Indian Startup Funding Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif !important; }

.stApp {
    background: #F4F6FB;
    color: #1a1a2e;
}
.block-container { padding: 1.5rem 2rem !important; }

#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"] { display: none; }

[data-testid="stSelectbox"] > div > div {
    background: #FFFFFF !important;
    border: 1px solid #DDE2F0 !important;
    border-radius: 8px !important;
    color: #1a1a2e !important;
}
[data-testid="stSelectbox"] label { color: #6B7280 !important; font-size: 11px !important; }
[data-testid="stSlider"] label    { color: #6B7280 !important; font-size: 11px !important; }

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E8EDF5;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 12px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 4px; height: 100%;
    border-radius: 16px 0 0 16px;
}
.kpi-card.purple::before { background: #6C63FF; }
.kpi-card.teal::before   { background: #00C49A; }
.kpi-card.coral::before  { background: #FF6B6B; }
.kpi-card.amber::before  { background: #F59E0B; }
.kpi-card.blue::before   { background: #3B82F6; }

.kpi-label {
    font-size: 11px; color: #9CA3AF; font-weight: 500;
    letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 8px;
}
.kpi-value { font-size: 28px; font-weight: 700; color: #111827; line-height: 1; margin-bottom: 6px; }
.kpi-sub   { color: #9CA3AF; font-size: 11px; }
.kpi-up    { color: #00C49A; font-size: 11px; font-weight: 600; }

.chart-wrap {
    background: #FFFFFF;
    border: 1px solid #E8EDF5;
    border-radius: 16px;
    padding: 18px 18px 8px 18px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.chart-wrap-title {
    font-size: 12px; font-weight: 600; color: #111827;
    margin-bottom: 2px; text-transform: uppercase; letter-spacing: 0.05em;
}
.chart-wrap-sub { font-size: 11px; color: #9CA3AF; margin-bottom: 10px; }

.insight-wrap {
    background: #FFFFFF;
    border: 1px solid #E8EDF5;
    border-left: 4px solid #6C63FF;
    border-radius: 16px;
    padding: 24px 28px;
    margin-top: 8px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

.chat-wrap {
    background: #FFFFFF;
    border: 1px solid #E8EDF5;
    border-radius: 16px;
    padding: 24px 28px;
    margin-top: 8px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.chat-msg-user {
    background: #6C63FF; color: #FFFFFF;
    border-radius: 12px 12px 2px 12px;
    padding: 10px 16px; margin: 8px 0 8px 20%;
    font-size: 13px; line-height: 1.6;
}
.chat-msg-ai {
    background: #F4F6FB; color: #111827;
    border-radius: 12px 12px 12px 2px;
    padding: 10px 16px; margin: 8px 20% 8px 0;
    font-size: 13px; line-height: 1.6;
    border: 1px solid #E8EDF5;
}
.chat-label-user { text-align:right; font-size:10px; color:#9CA3AF; margin-bottom:2px; margin-right:4px; }
.chat-label-ai   { font-size:10px; color:#9CA3AF; margin-bottom:2px; margin-left:4px; }

.dash-breadcrumb { font-size: 11px; color: #9CA3AF; margin-bottom: 4px; }
.dash-title      { font-size: 24px; font-weight: 700; color: #111827; margin-bottom: 20px; }

hr { border-color: #E8EDF5 !important; }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════
#  LOAD DATA
# ════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("data/startup_funding_cleaned.csv")
    city_map = {"Bengaluru":"Bangalore","Gurugram":"Gurgaon",
                "New Delhi":"Delhi","NCR":"Delhi"}
    sector_map = {"eCommerce":"E-Commerce","ECommerce":"E-Commerce",
                  "Ecommerce":"E-Commerce","FinTech":"Finance Technology",
                  "Fintech":"Finance Technology"}
    undisclosed = ["Undisclosed Investors","Undisclosed investors",
                   "Undisclosed Investor","undisclosed investors","Unknown"]
    df["City  Location"]    = df["City  Location"].replace(city_map)
    df["Industry Vertical"] = df["Industry Vertical"].replace(sector_map)
    df = df[~df["Investors Name"].isin(undisclosed)]
    df["Year"] = pd.to_datetime(
        df["Date dd/mm/yyyy"], dayfirst=True, errors="coerce"
    ).dt.year
    return df

df = load_data()

# ════════════════════════════════════════════
#  DATA SUMMARY FOR AI
# ════════════════════════════════════════════
@st.cache_data
def build_summary(df):
    total  = df["Amount in USD"].sum()
    top_s  = df.groupby("Industry Vertical")["Amount in USD"].sum().sort_values(ascending=False).head(5)
    top_c  = df.groupby("City  Location")["Amount in USD"].sum().sort_values(ascending=False).head(5)
    top_i  = df["Investors Name"].value_counts().head(5)
    yearly = df.groupby("Year")["Amount in USD"].sum()
    return f"""
Indian Startup Funding Dataset (2015-2020):
Total startups: {len(df):,}
Total funding: ${total/1e9:.1f}B
Average deal size: ${df['Amount in USD'].mean()/1e6:.1f}M

Top 5 funded sectors:
{top_s.to_string()}

Top 5 cities by funding:
{top_c.to_string()}

Top 5 investors by deal count:
{top_i.to_string()}

Year-wise funding trend:
{yearly.to_string()}
"""

DATA_SUMMARY = build_summary(df)

# ════════════════════════════════════════════
#  GROQ AI  ← paste your key here
# ════════════════════════════════════════════
GROQ_API_KEY = "gsk_PZM8GvXWmAGpPXQkV8ooWGdZ"

def ask_groq(messages):
    if not GROQ_API_KEY or GROQ_API_KEY == "gsk_paste_your_actual_key_here":
        return "⚠️ Please add your Groq API key in app.py (line with GROQ_API_KEY)."
    try:
        client = Groq(api_key=GROQ_API_KEY)
        system_prompt = f"""You are a senior startup investment analyst specializing in the Indian startup ecosystem.
You have access to this dataset:

{DATA_SUMMARY}

Answer questions based on this data. Be specific, use numbers, keep answers concise (3-5 sentences max).
Format responses in plain text without markdown symbols."""

        full_messages = [{"role": "system", "content": system_prompt}] + messages
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=full_messages,
            max_tokens=400,
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ Error: {str(e)}"

# ════════════════════════════════════════════
#  COLORS
# ════════════════════════════════════════════
PURPLE  = "#6C63FF"
TEAL    = "#00C49A"
CORAL   = "#FF6B6B"
AMBER   = "#F59E0B"
BLUE    = "#3B82F6"
PINK    = "#EC4899"
PALETTE = [PURPLE, TEAL, CORAL, AMBER, BLUE, PINK,
           "#8B5CF6","#06D6A0","#F472B6","#60A5FA"]
BG      = "#FFFFFF"

def light_layout(fig, height=280):
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color="#9CA3AF", size=10),
        height=height,
        margin=dict(l=0, r=10, t=10, b=0),
        showlegend=False,
        xaxis=dict(gridcolor="#F3F4F6", zerolinecolor="#F3F4F6",
                   showline=False, tickfont=dict(color="#9CA3AF", size=9)),
        yaxis=dict(gridcolor="#F3F4F6", zerolinecolor="#F3F4F6",
                   showline=False, tickfont=dict(color="#9CA3AF", size=9)),
    )
    return fig

# ════════════════════════════════════════════
#  HEADER
# ════════════════════════════════════════════
st.markdown("""
<div>
    <div class="dash-breadcrumb">Pages / Dashboard</div>
    <div class="dash-title"> Indian Startup Funding Dashboard</div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════
#  FILTER BAR
# ════════════════════════════════════════════
years       = sorted(df["Year"].dropna().unique().astype(int).tolist())
all_cities  = ["All"] + sorted(df["City  Location"].value_counts().head(10).index.tolist())
all_sectors = ["All"] + sorted(df["Industry Vertical"].value_counts().head(15).index.tolist())

f1, f2, f3 = st.columns([2, 1.5, 1.5])
with f1:
    sel_years = st.select_slider("Date range", options=years,
                                 value=(years[0], years[-1]))
with f2:
    sel_city = st.selectbox("City filter", all_cities)
with f3:
    sel_sector = st.selectbox("Sector filter", all_sectors)

# ════════════════════════════════════════════
#  FILTER
# ════════════════════════════════════════════
fdf = df[df["Year"].between(sel_years[0], sel_years[1])]
if sel_city   != "All": fdf = fdf[fdf["City  Location"]    == sel_city]
if sel_sector != "All": fdf = fdf[fdf["Industry Vertical"] == sel_sector]

total_funding = fdf["Amount in USD"].sum()
avg_deal      = fdf["Amount in USD"].mean() if len(fdf) > 0 else 0
top_city      = fdf.groupby("City  Location")["Amount in USD"].sum().idxmax() if len(fdf) > 0 else "N/A"
top_sector    = fdf.groupby("Industry Vertical")["Amount in USD"].sum().idxmax() if len(fdf) > 0 else "N/A"
top_investor  = fdf["Investors Name"].value_counts().index[0] if len(fdf) > 0 else "N/A"

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# ════════════════════════════════════════════
#  ROW 1 — Trend chart + KPI column
# ════════════════════════════════════════════
row1_left, row1_right = st.columns([2.2, 1])

with row1_left:
    st.markdown('<div class="chart-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="chart-wrap-title">Funding Trend Report</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="chart-wrap-sub">${total_funding/1e9:.1f}B total · {sel_years[0]}–{sel_years[1]}</div>',
                unsafe_allow_html=True)

    yearly = fdf.groupby("Year")["Amount in USD"].sum().reset_index()
    yearly.columns = ["Year", "Funding"]
    yearly_count = fdf.groupby("Year").size().reset_index(name="Count")

    fig_main = go.Figure()
    fig_main.add_trace(go.Scatter(
        x=yearly["Year"], y=yearly["Funding"],
        mode="lines", name="Total funding",
        line=dict(color=PURPLE, width=3, shape="spline"),
        fill="tozeroy", fillcolor="rgba(108,99,255,0.08)",
        hovertemplate="<b>%{x}</b><br>$%{y:,.0f}<extra></extra>"
    ))
    fig_main.add_trace(go.Scatter(
        x=yearly_count["Year"], y=yearly_count["Count"],
        mode="lines", name="Deal count",
        line=dict(color=TEAL, width=2, shape="spline", dash="dot"),
        yaxis="y2",
        hovertemplate="<b>%{x}</b><br>%{y} deals<extra></extra>"
    ))
    fig_main.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, height=220,
        margin=dict(l=0, r=40, t=10, b=0),
        font=dict(color="#9CA3AF", size=10),
        showlegend=True,
        legend=dict(font=dict(size=10, color="#6B7280"),
                    orientation="h", y=1.15, x=1,
                    xanchor="right", bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="#F3F4F6", zerolinecolor="#F3F4F6",
                   showline=False, tickfont=dict(color="#9CA3AF")),
        yaxis=dict(gridcolor="#F3F4F6", zerolinecolor="#F3F4F6",
                   showline=False, tickfont=dict(color="#9CA3AF"),
                   tickvals=[i*2e9 for i in range(0,7)],
                   ticktext=[f"${i*2}B" for i in range(0,7)]),
        yaxis2=dict(overlaying="y", side="right", showgrid=False,
                    tickfont=dict(color=TEAL, size=9)),
    )
    st.plotly_chart(fig_main, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with row1_right:
    st.markdown(f"""
    <div class="kpi-card purple">
        <div class="kpi-label">Total Funding</div>
        <div class="kpi-value">${total_funding/1e9:.1f}B</div>
        <div class="kpi-up">↑ Indian ecosystem</div>
        <div class="kpi-sub">{sel_years[0]} – {sel_years[1]}</div>
    </div>
    <div class="kpi-card teal">
        <div class="kpi-label">Total Startups</div>
        <div class="kpi-value">{len(fdf):,}</div>
        <div class="kpi-sub">funded companies</div>
    </div>
    <div class="kpi-card coral">
        <div class="kpi-label">Avg Deal Size</div>
        <div class="kpi-value">${avg_deal/1e6:.1f}M</div>
        <div class="kpi-sub">per round</div>
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════
#  ROW 2 — 3 charts
# ════════════════════════════════════════════
r2c1, r2c2, r2c3 = st.columns(3)

with r2c1:
    st.markdown('<div class="chart-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="chart-wrap-title">Top Cities</div>', unsafe_allow_html=True)
    top_c = (fdf.groupby("City  Location")["Amount in USD"]
             .sum().sort_values(ascending=False).head(7).reset_index())
    top_c.columns = ["City","Funding"]
    fig_c = px.bar(top_c, x="City", y="Funding", color="Funding",
                   color_continuous_scale=[[0,"#EEF0FF"],[1,PURPLE]])
    fig_c.update_traces(marker_cornerradius=4,
                        hovertemplate="<b>%{x}</b><br>$%{y:,.0f}<extra></extra>")
    fig_c.update_coloraxes(showscale=False)
    fig_c.update_xaxes(tickangle=35, tickfont=dict(size=9))
    fig_c.update_yaxes(tickvals=[i*5e9 for i in range(0,5)],
                       ticktext=[f"${i*5}B" for i in range(0,5)])
    light_layout(fig_c, height=240)
    st.plotly_chart(fig_c, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with r2c2:
    st.markdown('<div class="chart-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="chart-wrap-title">Sector Breakdown</div>', unsafe_allow_html=True)
    pie_data = (fdf.groupby("Industry Vertical")["Amount in USD"]
                .sum().sort_values(ascending=False).head(6).reset_index())
    pie_data.columns = ["Sector","Funding"]
    fig_pie = px.pie(pie_data, values="Funding", names="Sector",
                     color_discrete_sequence=PALETTE, hole=0.5)
    fig_pie.update_traces(
        textposition="outside", textfont_size=9,
        hovertemplate="<b>%{label}</b><br>$%{value:,.0f}<extra></extra>"
    )
    fig_pie.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, height=240,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=True,
        legend=dict(font=dict(size=9, color="#6B7280"),
                    orientation="v", x=1, y=0.5,
                    bgcolor="rgba(0,0,0,0)"),
        font=dict(color="#6B7280")
    )
    st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with r2c3:
    st.markdown('<div class="chart-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="chart-wrap-title">Top Investors</div>', unsafe_allow_html=True)
    top_i = fdf["Investors Name"].value_counts().head(7).reset_index()
    top_i.columns = ["Investor","Deals"]
    fig_i = px.bar(top_i, x="Deals", y="Investor", orientation="h",
                   color="Deals",
                   color_continuous_scale=[[0,"#E6FAF5"],[1,TEAL]])
    fig_i.update_traces(marker_cornerradius=4,
                        hovertemplate="<b>%{y}</b><br>%{x} deals<extra></extra>")
    fig_i.update_coloraxes(showscale=False)
    fig_i.update_yaxes(categoryorder="total ascending", tickfont=dict(size=9))
    light_layout(fig_i, height=240)
    st.plotly_chart(fig_i, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════
#  ROW 3 — Sectors + KPI cards + Deal count
# ════════════════════════════════════════════
r3c1, r3c2, r3c3 = st.columns([1.5, 1, 1.5])

with r3c1:
    st.markdown('<div class="chart-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="chart-wrap-title">Sectors by Funding</div>', unsafe_allow_html=True)
    top_s = (fdf.groupby("Industry Vertical")["Amount in USD"]
             .sum().sort_values(ascending=False).head(8).reset_index())
    top_s.columns = ["Sector","Funding"]
    fig_s = px.bar(top_s, x="Funding", y="Sector", orientation="h",
                   color="Funding",
                   color_continuous_scale=[[0,"#FDF0F7"],[1,PINK]])
    fig_s.update_traces(marker_cornerradius=4,
                        hovertemplate="<b>%{y}</b><br>$%{x:,.0f}<extra></extra>")
    fig_s.update_coloraxes(showscale=False)
    fig_s.update_yaxes(categoryorder="total ascending", tickfont=dict(size=9))
    fig_s.update_xaxes(tickvals=[i*2e9 for i in range(0,6)],
                       ticktext=[f"${i*2}B" for i in range(0,6)])
    light_layout(fig_s, height=260)
    st.plotly_chart(fig_s, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with r3c2:
    st.markdown(f"""
    <div class="kpi-card amber">
        <div class="kpi-label">Top City</div>
        <div class="kpi-value" style="font-size:20px">{top_city}</div>
        <div class="kpi-up">↑ Largest hub</div>
    </div>
    <div class="kpi-card blue">
        <div class="kpi-label">Top Sector</div>
        <div class="kpi-value" style="font-size:16px;line-height:1.3">{top_sector}</div>
        <div class="kpi-up">↑ Most funded</div>
    </div>
    <div class="kpi-card purple">
        <div class="kpi-label">Top Investor</div>
        <div class="kpi-value" style="font-size:15px;line-height:1.3">{top_investor}</div>
        <div class="kpi-sub">Most active VC</div>
    </div>
    """, unsafe_allow_html=True)

with r3c3:
    st.markdown('<div class="chart-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="chart-wrap-title">Deal Count by Year</div>', unsafe_allow_html=True)
    yearly_c = fdf.groupby("Year").size().reset_index(name="Deals")
    fig_yc = px.bar(yearly_c, x="Year", y="Deals", color="Deals",
                    color_continuous_scale=[[0,"#EFF6FF"],[1,BLUE]])
    fig_yc.update_traces(marker_cornerradius=4,
                         hovertemplate="<b>%{x}</b><br>%{y} deals<extra></extra>")
    fig_yc.update_coloraxes(showscale=False)
    light_layout(fig_yc, height=260)
    st.plotly_chart(fig_yc, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ════════════════════════════════════════════
#  STATIC AI INSIGHTS
# ════════════════════════════════════════════
st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
st.markdown("###  AI Business Insights")

if os.path.exists("reports/ai_insights.txt"):
    with open("reports/ai_insights.txt", "r", encoding="utf-8") as f:
        insights = f.read()

    insights = re.sub(r'\n{3,}', '\n\n', insights.strip())
    lines = insights.split('\n')
    html_lines = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("="): continue
        elif line[0].isdigit() and "." in line[:3]:
            html_lines.append(
                f'<p style="font-weight:600;color:{PURPLE};font-size:13px;'
                f'margin:16px 0 6px 0;text-transform:uppercase;'
                f'letter-spacing:0.05em">{line}</p>'
            )
        elif line.startswith("-"):
            html_lines.append(
                f'<p style="margin:4px 0 4px 16px;color:#4B5563;font-size:13px">'
                f'• {line[1:].strip()}</p>'
            )
        else:
            html_lines.append(
                f'<p style="margin:4px 0;color:#111827;font-weight:500;'
                f'font-size:13px">{line}</p>'
            )
    st.markdown(
        f'<div class="insight-wrap">{"".join(html_lines)}</div>',
        unsafe_allow_html=True
    )

# ════════════════════════════════════════════
#  LIVE AI CHAT
# ════════════════════════════════════════════
st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
st.markdown("###  Ask AI About This Data")
st.markdown("<p style='color:#9CA3AF;font-size:13px;margin-top:-10px'>"
            "Ask anything about Indian startup funding — powered by Groq AI</p>",
            unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Suggested questions
st.markdown("<p style='font-size:12px;color:#6B7280;margin-bottom:6px'>💡 Try asking:</p>",
            unsafe_allow_html=True)
col_q1, col_q2, col_q3 = st.columns(3)
with col_q1:
    if st.button("Which city should I invest in?", use_container_width=True):
        st.session_state.pending_question = "Which city should I invest in and why?"
with col_q2:
    if st.button("What caused the 2020 funding crash?", use_container_width=True):
        st.session_state.pending_question = "What caused the 2020 funding crash?"
with col_q3:
    if st.button("Top sectors for next 5 years?", use_container_width=True):
        st.session_state.pending_question = "Which sectors have the most growth potential for the next 5 years?"

user_input = st.chat_input("Ask anything about Indian startup funding...")

if "pending_question" in st.session_state:
    user_input = st.session_state.pending_question
    del st.session_state.pending_question

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.spinner("Thinking..."):
        reply = ask_groq(st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "assistant", "content": reply})

if st.session_state.chat_history:
    st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-label-user">You</div>'
                f'<div class="chat-msg-user">{msg["content"]}</div>',
                unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="chat-label-ai"> AI Analyst</div>'
                f'<div class="chat-msg-ai">{msg["content"]}</div>',
                unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🗑️ Clear chat"):
        st.session_state.chat_history = []
        st.rerun()

# ════════════════════════════════════════════
#  FOOTER
# ════════════════════════════════════════════
st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;color:#9CA3AF;font-size:12px'>"
    "Built with Python · Streamlit · Plotly · Groq AI &nbsp;|&nbsp; "
    "Data: Kaggle Indian Startup Funding Dataset</p>",
    unsafe_allow_html=True
)