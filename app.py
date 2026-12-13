import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import requests
import plotly.express as px
import folium
from streamlit_folium import st_folium

# --- CONFIGURATION ---
st.set_page_config(page_title="RatingLens AI | Pro", page_icon="🍽️", layout="wide", initial_sidebar_state="expanded")

# --- CUSTOM CSS STYLING (Premium Dark UI) ---
st.markdown("""
    <style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    /* Main Background */
    .stApp {
        background: radial-gradient(circle at 0% 0%, #1a1c29 0%, #0d0f17 100%);
    }
    
    /* Fix Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(20, 22, 35, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Global Text */
    h1, h2, h3, h4, h5, h6, p, label, .stMarkdown { color: #e2e8f0 !important; }
    
    /* Input Fields Dark Theme */
    .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div>div {
        background-color: rgba(255, 255, 255, 0.05) !important;
        color: white !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 8px !important;
    }

    /* Button Styling */
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        color: white !important; border-radius: 10px; font-weight: 600;
        font-size: 16px; padding: 12px 24px; border: none;
        transition: all 0.3s ease; box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
        width: 100%;
    }
    .stButton>button:hover { transform: translateY(-3px); box-shadow: 0 8px 25px rgba(168, 85, 247, 0.6); }
    
    /* Glass Cards */
    .glass-card {
        background: rgba(30, 33, 48, 0.6);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 25px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 20px;
        transition: transform 0.3s ease;
    }
    .glass-card:hover {
        transform: translateY(-5px);
        border: 1px solid rgba(168, 85, 247, 0.3);
    }
    
    .metric-value { font-size: 38px; font-weight: 700; color: #a855f7 !important; margin: 0; }
    .metric-label { font-size: 14px; color: #94a3b8 !important; text-transform: uppercase; letter-spacing: 1px; }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.03);
        border-radius: 10px; padding: 10px 20px; color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(168, 85, 247, 0.15) !important;
        color: #a855f7 !important; border: 1px solid rgba(168, 85, 247, 0.3) !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- INITIALIZE SESSION STATE ---
if 'history' not in st.session_state: st.session_state.history = []

# --- LOAD DATA AND MODEL ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "models", "best_rating_model.pkl")

@st.cache_resource
def load_model(): return joblib.load(model_path)
pipeline = load_model()

@st.cache_data
def get_data(): return pd.read_csv(os.path.join(BASE_DIR, "data", "raw", "Dataset .csv"), encoding="utf-8")
df_raw = get_data()
cities = sorted(df_raw["City"].unique())

# --- SECURE API KEYS ---
# Retrieving keys from Streamlit Secrets instead of hardcoding
try:
    WEATHER_API_KEY = st.secrets["OPENWEATHER_KEY"]
    CARTO_KEY = st.secrets["CARTO_KEY"]
except Exception:
    # Fallback for local testing if secrets aren't set up yet
    WEATHER_API_KEY = ""
    CARTO_KEY = ""

# --- SIDEBAR ---
with st.sidebar:
    # Glowing Custom Logo
    st.markdown("""
        <div style="text-align: center; margin-bottom: 20px;">
            <svg width="60" height="60" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 2L2 7L12 12L22 7L12 2Z" stroke="url(#paint0_linear)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M2 17L12 22L22 17" stroke="url(#paint0_linear)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M2 12L12 17L22 12" stroke="url(#paint0_linear)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                <defs>
                    <linearGradient id="paint0_linear" x1="2" y1="2" x2="22" y2="22" gradientUnits="userSpaceOnUse">
                        <stop stop-color="#6366f1"/>
                        <stop offset="1" stop-color="#a855f7"/>
                    </linearGradient>
                </defs>
            </svg>
            <h2 style="margin: 10px 0 0 0; font-size: 24px; font-weight: 700; background: -webkit-linear-gradient(#6366f1, #a855f7); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">RatingLens AI</h2>
            <p style="font-size: 12px; color: #64748b !important; margin-top: 5px;">Cognifyz ML Internship</p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Model Performance")
    st.markdown("""
        <div class="glass-card" style="padding: 15px;">
            <p class="metric-label">Algorithm</p>
            <p class="metric-value" style="font-size: 20px;">Random Forest</p>
            <hr style="border-color: rgba(255,255,255,0.1); margin: 10px 0;">
            <p class="metric-label">R² Score</p>
            <p class="metric-value">0.5834</p>
            <p class="metric-label">Mean Absolute Error</p>
            <p class="metric-value">0.2607</p>
        </div>
    """, unsafe_allow_html=True)

    if st.session_state.history:
        st.markdown("### 🕒 Recent Predictions")
        for item in reversed(st.session_state.history[-3:]):
            st.markdown(f"📍 **{item['city']}**: ⭐ {item['rating']:.2f}")

# --- MAIN UI ---
st.title("🍽️ Restaurant Intelligence Engine")
st.markdown("Predict ratings, analyze market trends, and discover similar restaurants.")

tab1, tab2, tab3, tab4 = st.tabs(["🎯 Predict & Analyze", "📈 Business Analytics", "🤖 Recommender Engine", "🗺️ Geo-Mapping"])

# ==========================================
# TAB 1: PREDICTION & WEATHER
# ==========================================
with tab1:
    st.markdown("### 📍 Enter Restaurant Details")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        city = st.selectbox("City", cities)
        cuisines = st.text_input("Cuisines", "North Indian, Chinese")
        country_code = st.number_input("Country Code (1 = India)", min_value=1, value=1)
    
    with col2:
        avg_cost = st.number_input("Average Cost for two (₹)", min_value=0, value=1000, step=100)
        price_range = st.slider("Price Range", 1, 4, 2)
    
    with col3:
        votes = st.number_input("Number of Votes", min_value=0, value=50, step=10)
        has_table = st.selectbox("Has Table Booking?", ["Yes", "No"])
        has_delivery = st.selectbox("Has Online Delivery?", ["Yes", "No"])

    if st.button("🚀 Run Prediction Engine"):
        with st.spinner("Executing Random Forest inference..."):
            
            input_data = pd.DataFrame({
                "Country Code": [country_code], "City": [city], "Cuisines": [cuisines],
                "Average Cost for two": [avg_cost], "Price range": [price_range],
                "Has Table booking": [1 if has_table == "Yes" else 0],
                "Has Online delivery": [1 if has_delivery == "Yes" else 0], "Votes": [votes]
            })

            # 1. Prediction
            prediction = pipeline.predict(input_data)[0]
            st.session_state.history.append({"city": city, "rating": prediction})

            # 2. Confidence Gauge (Advanced)
            rf_model = pipeline.named_steps['model']
            preprocessor = pipeline.named_steps['preprocessor']
            X_transformed = preprocessor.transform(input_data)
            tree_preds = [tree.predict(X_transformed)[0] for tree in rf_model.estimators_]
            confidence = 100 - (np.std(tree_preds) * 10) 
            
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"""
                    <div class="glass-card" style="text-align: center; border-left: 5px solid #a855f7;">
                        <p class="metric-label">Predicted Aggregate Rating</p>
                        <h1 style="font-size: 60px; margin: 0; color: #a855f7 !important;">⭐ {prediction:.2f}</h1>
                        <p style="color: #94a3b8 !important;">Out of 5.0</p>
                    </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                    <div class="glass-card" style="text-align: center; border-left: 5px solid #10b981;">
                        <p class="metric-label">Model Confidence</p>
                        <h1 style="font-size: 60px; margin: 0; color: #10b981 !important;">{min(confidence, 99.9):.1f}%</h1>
                        <p style="color: #94a3b8 !important;">Based on 100 Decision Trees</p>
                    </div>
                """, unsafe_allow_html=True)

            # 3. Weather API
            st.markdown("---")
            st.markdown("### 🌤️ Live Weather Context")
            weather_success, temp, desc = False, 28, "Partly Cloudy"
            
            if not WEATHER_API_KEY:
                st.warning("⚠️ API Key not found. Please check Streamlit secrets.")
            else:
                try:
                    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
                    res = requests.get(url)
                    if res.status_code == 200:
                        data = res.json()
                        temp = data['main']['temp']
                        desc = data['weather'][0]['description'].capitalize()
                        weather_success = True
                    elif res.status_code == 401:
                        st.warning("⚠️ API Key activating. Showing simulated data.")
                    else:
                        st.warning(f"⚠️ City '{city}' not found in global weather DB.")
                except Exception as e:
                    st.error(f"API Error: {e}")

            c_wea, c_ins = st.columns(2)
            with c_wea:
                st.markdown(f"""
                    <div class="glass-card">
                        <h4>📍 {city} {'(Live)' if weather_success else '(Simulated)'}</h4>
                        <h2 style="color: #f59e0b !important;">{temp}°C, {desc}</h2>
                    </div>
                """, unsafe_allow_html=True)
            with c_ins:
                insight = "☔ Rainy! Order online today." if "rain" in desc.lower() else ("☀️ Hot! Find a place with good AC." if temp > 30 else "✨ Pleasant weather! Great for dining out.")
                st.markdown(f"""
                    <div class="glass-card" style="border-left: 5px solid #f59e0b;">
                        <h4>💡 AI Insight</h4>
                        <p>{insight}</p>
                        <p style="font-size: 13px; color: #94a3b8 !important;">Your inputs (Votes: {votes}, Cost: ₹{avg_cost}) heavily influenced this rating.</p>
                    </div>
                """, unsafe_allow_html=True)

            # Download Report
            report = f"RatingLens AI Report\nCity: {city}\nRating: {prediction:.2f}\nWeather: {temp}C, {desc}"
            st.download_button("📥 Download Report", report, file_name=f"report_{city}.txt")

# ==========================================
# TAB 2: BUSINESS ANALYTICS
# ==========================================
with tab2:
    st.markdown("### 📈 Market Insights & Data Analytics")
    st.write("Explore how different factors impact restaurant ratings across the dataset.")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        fig_scatter = px.scatter(df_raw[df_raw['Aggregate rating'] > 0], 
                                 x="Average Cost for two", y="Aggregate rating", 
                                 color="Price range", size="Votes",
                                 title="Impact of Cost & Price Range on Ratings",
                                 template="plotly_dark", color_continuous_scale="Purples")
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    with col_b:
        top_cuisines = df_raw['Cuisines'].value_counts().head(10).index
        df_top_cuisines = df_raw[df_raw['Cuisines'].isin(top_cuisines)]
        fig_box = px.box(df_top_cuisines, x="Cuisines", y="Aggregate rating", 
                         title="Rating Distribution for Top 10 Cuisines",
                         template="plotly_dark", color="Cuisines")
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

# ==========================================
# TAB 3: RECOMMENDER ENGINE
# ==========================================
with tab3:
    st.markdown("### 🤖 Content-Based Recommender System")
    st.write("Find the best restaurants based on your specific preferences.")
    
    rec_col1, rec_col2, rec_col3 = st.columns(3)
    with rec_col1:
        rec_city = st.selectbox("Select Target City", cities, key="rec_city")
    with rec_col2:
        rec_cuisine = st.text_input("Preferred Cuisine", "North Indian", key="rec_cuisine")
    with rec_col3:
        rec_budget = st.slider("Max Cost for Two (₹)", 500, 5000, 2000, key="rec_budget")
        
    if st.button("🔍 Find Top Recommendations"):
        recs = df_raw[(df_raw['City'] == rec_city) & 
                      (df_raw['Cuisines'].str.contains(rec_cuisine, case=False, na=False)) & 
                      (df_raw['Average Cost for two'] <= rec_budget) &
                      (df_raw['Aggregate rating'] > 0)]
        
        if recs.empty:
            st.warning("No restaurants found matching your exact criteria. Try increasing your budget or changing the cuisine.")
        else:
            top_recs = recs.sort_values(by=['Aggregate rating', 'Votes'], ascending=[False, False]).head(5)
            st.success(f"Found {len(recs)} matches! Here are the Top 5 based on Rating and Popularity:")
            
            for idx, row in top_recs.iterrows():
                st.markdown(f"""
                    <div class="glass-card" style="padding: 15px; display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <h4 style="margin: 0;">{row['Restaurant Name']}</h4>
                            <p style="margin: 0; font-size: 14px;">{row['Cuisines']} • {row['City']}</p>
                        </div>
                        <div style="text-align: right;">
                            <h3 style="margin: 0; color: #10b981 !important;">⭐ {row['Aggregate rating']}</h3>
                            <p style="margin: 0; font-size: 12px;">{row['Votes']} votes • ₹{row['Average Cost for two']}</p>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

# ==========================================
# TAB 4: GEOGRAPHICAL MAPS
# ==========================================
with tab4:
    st.markdown("### 🗺️ Interactive Restaurant Map")
    st.write(f"Explore the exact locations of all restaurants in **{city}**.")
    
    city_data = df_raw[df_raw["City"] == city]
    map_data = city_data[['Latitude', 'Longitude', 'Restaurant Name', 'Cuisines', 'Aggregate rating']].dropna()
    
    if not map_data.empty:
        center_lat = map_data['Latitude'].mean()
        center_lon = map_data['Longitude'].mean()
        
        # Use the CARTO key from secrets
        if CARTO_KEY:
            tile_url = f"https://basemaps.cartocdn.com/rastertiles/dark_all/{{z}}/{{x}}/{{y}}.png?key={CARTO_KEY}"
        else:
            tile_url = "https://basemaps.cartocdn.com/rastertiles/dark_all/{z}/{x}/{y}.png" # Fallback (will show watermark)
        
        m = folium.Map(
            location=[center_lat, center_lon], 
            zoom_start=12, 
            control_scale=True,
            tiles=tile_url,
            attr="© OpenStreetMap contributors, © CARTO"
        )
        
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite View',
            overlay=False,
            control=True
        ).add_to(m)

        for idx, row in map_data.iterrows():
            if row['Aggregate rating'] >= 4.5: color = 'green'
            elif row['Aggregate rating'] >= 4.0: color = 'orange'
            else: color = 'red'
                
            folium.Marker(
                location=[row['Latitude'], row['Longitude']],
                popup=folium.Popup(f"<b>{row['Restaurant Name']}</b><br>{row['Cuisines']}<br>Rating: ⭐ {row['Aggregate rating']}", max_width=250),
                tooltip=row['Restaurant Name'],
                icon=folium.Icon(color=color, icon='cutlery', prefix='fa')
            ).add_to(m)
            
        folium.LayerControl().add_to(m)
        st_folium(m, width="100%", height=600, returned_objects=[])
        
    else:
        st.warning("No coordinate data available for this city.")

st.markdown("---")
st.caption("Built by Ashish Kumar Prusty | Cognifyz ML Internship | Advanced Dashboard v3.0")