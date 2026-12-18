import os
import pandas as pd
import streamlit as st
from PIL import Image
from google import genai
from detector import analyze_change

st.set_page_config(page_title="EcoPulse AI — Satellite Monitor", page_icon="🛰️", layout="wide")
st.title("🛰️ EcoPulse AI: Satellite-Based Environmental Monitoring")
st.caption("Multi-Decade Change Detection (1985–2022), Trend Tracking & AI Damage Reporting")

YEARS = [1985, 1995, 2007, 2022]

PRESETS = {
    "Brazil — Rondônia (Deforestation)": (["rondonia", "rodendia", "brazil"], "Rapid deforestation & forest clearing"),
    "Alaska — Columbia Glacier (Climate Change)": (["alaska", "glacier"], "Glacier retreat & ice-mass loss"),
    "UAE — Dubai Coastline (Urbanization)": (["dubai"], "Coastal land reclamation & urban sprawl"),
    "Central Asia — Aral Sea (Water Loss)": (["aral", "ural"], "Severe lake shrinkage & desertification"),
}


def find_image(keywords: list[str], year: int):
    year_str = str(year)
    for root, _, files in os.walk("data"):
        for fname in files:
            lower = fname.lower()
            if lower.endswith((".png", ".jpg", ".jpeg")) and year_str in lower:
                if any(k in lower for k in keywords):
                    return os.path.join(root, fname)
    return None


# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Controls")
    mode = st.radio("Image Source", ["Preset Hotspots (1985–2022)", "Upload Custom Images"])

    if mode == "Preset Hotspots (1985–2022)":
        selected_label = st.selectbox("Select Region", list(PRESETS.keys()))
        keywords, context_desc = PRESETS[selected_label]
        col_y1, col_y2 = st.columns(2)
        start_year = col_y1.selectbox("Before Year", YEARS[:-1], index=0)
        valid_end_years = [y for y in YEARS if y > start_year]
        end_year = col_y2.selectbox("After Year", valid_end_years, index=len(valid_end_years) - 1)
        auto_crop = st.checkbox("Auto-crop Timelapse UI", value=True)
    else:
        selected_label = st.text_input("Region Name", "Custom Region")
        context_desc = "User-uploaded satellite comparison"
        start_year, end_year = "Before", "After"
        before_file = st.file_uploader("Upload BEFORE Image", type=["png", "jpg", "jpeg"])
        after_file = st.file_uploader("Upload AFTER Image", type=["png", "jpg", "jpeg"])
        auto_crop = st.checkbox("Auto-crop UI borders", value=False)

    sensitivity = st.slider("Detection Sensitivity (lower = more sensitive)", 15, 70, 32)
    st.divider()
    api_key = st.text_input("Gemini API Key (for AI Report)", type="password")

# --- Load Selected Images ---
if mode == "Preset Hotspots (1985–2022)":
    before_path = find_image(keywords, start_year)
    after_path = find_image(keywords, end_year)
    if not before_path or not after_path:
        st.warning(f"Missing files in `data/` for {selected_label} ({start_year} / {end_year}).")
        st.stop()
    before_img = Image.open(before_path)
    after_img = Image.open(after_path)
else:
    if not before_file or not after_file:
        st.info("Upload both a Before and After satellite image in the sidebar.")
        st.stop()
    before_img = Image.open(before_file)
    after_img = Image.open(after_file)

# --- Run Analysis ---
result = analyze_change(before_img, after_img, sensitivity=sensitivity, auto_crop=auto_crop)
m = result["metrics"]

st.subheader(f"📍 {selected_label} ({start_year} → {end_year})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Area Changed", f"{m['change_pct']}%")
c2.metric("Vegetation Shift", f"{m['veg_delta']:+.2f}%")
c3.metric("Impact Hotspots", m["hotspots"])
c4.metric("Severity Rating", m["severity"])

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Before vs After", "🚨 AI Damage Mask", "🌡️ Intensity Heatmap", "📈 1985–2022 Trend"])

with tab1:
    col1, col2 = st.columns(2)
    col1.image(result["before_img"], caption=f"Before ({start_year})", use_container_width=True)
    col2.image(result["after_img"], caption=f"After ({end_year})", use_container_width=True)

with tab2:
    st.image(result["overlay_img"], caption="Red = Detected Change | Yellow Boxes = Major Impact Clusters", use_container_width=True)

with tab3:
    st.image(result["heatmap_img"], caption="Change Intensity Heatmap", use_container_width=True)

with tab4:
    if mode == "Preset Hotspots (1985–2022)":
        base_path = find_image(keywords, YEARS[0])
        if base_path:
            base_img = Image.open(base_path)
            trend_rows = [{"Year": str(YEARS[0]), "Cumulative Change (%)": 0.0}]
            for yr in YEARS[1:]:
                p = find_image(keywords, yr)
                if p:
                    res = analyze_change(base_img, Image.open(p), sensitivity=sensitivity, auto_crop=auto_crop)
                    trend_rows.append({"Year": str(yr), "Cumulative Change (%)": res["metrics"]["change_pct"]})
            df = pd.DataFrame(trend_rows).set_index("Year")
            st.line_chart(df)
            st.dataframe(df, use_container_width=True)
    else:
        st.info("Multi-year trend chart is available for Preset Hotspots.")

# --- Gemini AI Report ---
st.divider()
st.subheader("🤖 Automated AI Environmental Impact Report")

if st.button("Generate Gemini Damage Report", type="primary"):
    if not api_key:
        st.error("Paste your Gemini API key in the sidebar first.")
    else:
        with st.spinner("Analyzing satellite imagery with Gemini..."):
            try:
                client = genai.Client(api_key=api_key)
                prompt = f"""
                You are an expert remote-sensing environmental scientist.
                Compare Image 1 ({start_year}) and Image 2 ({end_year}) of {selected_label} ({context_desc}).
                Measured metrics:
                - Surface Area Transformed: {m['change_pct']}%
                - Vegetation Index Shift: {m['veg_delta']:+.2f}%
                - Major Impact Clusters: {m['hotspots']}
                - Severity: {m['severity']}

                Provide a concise Environmental Damage Report with:
                1. **Observed Visual Changes**
                2. **Ecological & Climate Impact**
                3. **3 Concrete Recommended Actions**
                """
                # Uses current Gemini 4 Hydrogen model (can also swap to "gemini-3.5-flash-lite" for fastest/lowest-cost)
                response = client.models.generate_content(
                    model="gemini-4-hydrogen",
                    contents=[prompt, result["before_img"], result["after_img"]],
                )
                st.markdown(response.text)
                st.download_button(
                    "📥 Download Report (.md)",
                    data=response.text,
                    file_name=f"{selected_label.lower().replace(' ', '_')}_report.md",
                    mime="text/markdown",
                )
            except Exception as e:
                st.error(f"Gemini API error: {e}")