import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os

from data_fetcher import WorldBankDataFetcher, WeatherDataFetcher, NewsDataFetcher
from ml_model import ClimateRiskPredictor, create_sample_training_data
from nlp_sentiment import ClimateSentimentAnalyzer

st.set_page_config(
    page_title="Climate Risk AI Predictor - SDG 13",
    page_icon="🌍",
    layout="wide"
)

@st.cache_resource
def initialize_components(weather_api_key=None, news_api_key=None):
    """Initialize all components"""
    wb_fetcher = WorldBankDataFetcher()
    weather_fetcher = WeatherDataFetcher(api_key=weather_api_key)
    news_fetcher = NewsDataFetcher(api_key=news_api_key)
    sentiment_analyzer = ClimateSentimentAnalyzer()
    predictor = ClimateRiskPredictor()
    
    return wb_fetcher, weather_fetcher, news_fetcher, sentiment_analyzer, predictor

def train_model(_predictor, _wb_fetcher, use_real_data=True):
    """Train the model with World Bank data or sample data"""
    if os.path.exists('climate_model.keras'):
        loaded = _predictor.load_model()
        if loaded:
            if os.path.exists('training_metrics.pkl'):
                import pickle
                try:
                    with open('training_metrics.pkl', 'rb') as f:
                        _predictor.metrics = pickle.load(f)
                except Exception as e:
                    print(f"Error loading metrics: {str(e)}")
            
            if os.path.exists('data_source.txt'):
                try:
                    with open('data_source.txt', 'r') as f:
                        data_source = f.read().strip()
                except:
                    data_source = "cached"
            else:
                data_source = "cached"
            
            return _predictor, {"message": "Model loaded from disk", "data_source": data_source}
        else:
            st.warning("⚠️ Saved model file is corrupted or incompatible. Training new model...")
    
    data_source = "synthetic"
    if use_real_data:
        try:
            major_countries = ['USA', 'CHN', 'IND', 'BRA', 'DEU', 'GBR', 'FRA', 'JPN', 'CAN', 'AUS']
            df, _ = _wb_fetcher.prepare_training_data(major_countries, start_year=2000, end_year=2020)
            
            if df.empty or len(df) < 50:
                st.warning(f"⚠️ Insufficient real World Bank data ({len(df)} rows), using sample data for training")
                df = create_sample_training_data()
                data_source = "synthetic"
            else:
                st.success(f"✅ Successfully fetched {len(df)} data points from World Bank for training")
                data_source = "world_bank"
        except Exception as e:
            st.warning(f"⚠️ Error fetching real data: {str(e)}. Using sample data.")
            df = create_sample_training_data()
            data_source = "synthetic"
    else:
        df = create_sample_training_data()
    
    X, y = _predictor.prepare_features(df)
    
    training_results = _predictor.train(X, y, epochs=50, batch_size=32)
    training_results['data_source'] = data_source
    
    _predictor.save_model()
    
    import pickle
    with open('training_metrics.pkl', 'wb') as f:
        pickle.dump(_predictor.metrics, f)
    
    with open('data_source.txt', 'w') as f:
        f.write(data_source)
    
    return _predictor, training_results

@st.cache_data
def get_countries(_wb_fetcher):
    """Get list of countries"""
    try:
        countries_df = _wb_fetcher.get_available_countries()
        return countries_df
    except:
        default_countries = pd.DataFrame({
            'name': ['United States', 'China', 'India', 'Brazil', 'Germany', 'United Kingdom', 'France', 'Japan', 'Canada', 'Australia'],
            'id': ['USA', 'CHN', 'IND', 'BRA', 'DEU', 'GBR', 'FRA', 'JPN', 'CAN', 'AUS']
        })
        return default_countries

def main():
    st.title("🌍 AI-Driven Climate Risk Prediction System")
    st.markdown("### Addressing UN SDG 13: Climate Action")
    st.markdown("---")
    
    st.sidebar.header("🎯 Configuration")
    
    st.sidebar.subheader("🔑 API Keys (Optional)")
    weather_api_key = st.sidebar.text_input("OpenWeatherMap API Key", type="password", value=os.environ.get('OPENWEATHER_API_KEY', ''))
    news_api_key = st.sidebar.text_input("NewsAPI Key", type="password", value=os.environ.get('NEWS_API_KEY', ''))
    
    if not weather_api_key:
        st.sidebar.info("💡 Weather data will use demo mode without API key")
    if not news_api_key:
        st.sidebar.info("💡 News data will use demo mode without API key")
    
    st.sidebar.markdown("---")
    
    wb_fetcher, weather_fetcher, news_fetcher, sentiment_analyzer, predictor = initialize_components(
        weather_api_key=weather_api_key if weather_api_key else None,
        news_api_key=news_api_key if news_api_key else None
    )
    
    with st.spinner("Training neural network model..."):
        predictor, training_info = train_model(predictor, wb_fetcher)
    
    countries_df = get_countries(wb_fetcher)
    
    selected_country_name = st.sidebar.selectbox(
        "Select Country",
        options=countries_df['name'].tolist(),
        index=0
    )
    
    country_code = countries_df[countries_df['name'] == selected_country_name]['id'].values[0]
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Risk Prediction", "📈 Model Performance", "🌤️ Real-time Weather", "📰 Climate Sentiment"])
    
    with tab1:
        st.header(f"Climate Risk Assessment: {selected_country_name}")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Adjust Climate Indicators")
            
            co2_emissions = st.slider("CO2 Emissions (metric tons per capita)", 0.0, 25.0, 10.0, 0.1)
            temperature = st.slider("Precipitation (mm)", 0, 3000, 1000, 10)
            forest_area = st.slider("Forest Area (% of land)", 0.0, 100.0, 50.0, 0.1)
            renewable_energy = st.slider("Renewable Energy (% of total)", 0.0, 100.0, 25.0, 0.1)
            gdp_per_capita = st.slider("GDP per Capita (USD)", 0, 100000, 20000, 1000)
            urban_population = st.slider("Urban Population (%)", 0.0, 100.0, 60.0, 0.1)
            year = st.slider("Year", 2000, 2030, 2024)
        
        with col2:
            features = {
                'CO2_emissions': co2_emissions,
                'temperature': temperature,
                'forest_area': forest_area,
                'renewable_energy': renewable_energy,
                'gdp_per_capita': gdp_per_capita,
                'urban_population': urban_population,
                'year': year
            }
            
            risk_level, confidence = predictor.predict_risk(features)
            
            st.metric("Predicted Climate Risk", risk_level)
            st.metric("Confidence", f"{confidence*100:.1f}%")
            
            risk_colors = {'Low': 'green', 'Medium': 'orange', 'High': 'red'}
            risk_color = risk_colors.get(risk_level, 'gray')
            
            st.markdown(f"""
            <div style='padding: 20px; background-color: {risk_color}20; border-left: 5px solid {risk_color}; border-radius: 5px;'>
                <h3 style='color: {risk_color};'>Risk Level: {risk_level}</h3>
                <p>Based on the current climate indicators, the AI model predicts a <strong>{risk_level.lower()}</strong> climate risk level.</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.subheader("Climate Indicators Radar Chart")
        
        categories = ['CO2 Emissions', 'Precipitation', 'Forest Area', 'Renewable Energy', 'GDP', 'Urban Pop']
        values = [
            co2_emissions / 25 * 100,
            temperature / 3000 * 100,
            forest_area,
            renewable_energy,
            gdp_per_capita / 100000 * 100,
            urban_population
        ]
        
        fig_radar = go.Figure(data=go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            fillcolor='rgba(0, 123, 255, 0.3)',
            line=dict(color='rgb(0, 123, 255)', width=2)
        ))
        
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            height=400
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)
        
        st.subheader(f"📊 Historical Climate Data: {selected_country_name}")
        
        if st.button("Fetch Real World Bank Data"):
            with st.spinner("Fetching data from World Bank API..."):
                try:
                    historical_data = wb_fetcher.fetch_climate_data(country_code, start_year=2010, end_year=2023)
                    
                    if not historical_data.empty:
                        if 'year' not in historical_data.columns:
                            st.warning("⚠️ Data fetched but 'year' column is missing. Unable to visualize trends.")
                        else:
                            historical_data = historical_data.dropna(subset=['year'])
                            
                            st.success(f"✅ Successfully fetched {len(historical_data)} data points from World Bank API")
                            
                            available_indicators = [col for col in ['CO2_emissions', 'temperature', 'forest_area', 'renewable_energy'] if col in historical_data.columns]
                            
                            indicators_with_data = []
                            for ind in available_indicators:
                                if historical_data[ind].notna().sum() > 0:
                                    indicators_with_data.append(ind)
                            
                            if indicators_with_data:
                                fig_trends = make_subplots(
                                    rows=len(indicators_with_data), cols=1,
                                    subplot_titles=indicators_with_data,
                                    vertical_spacing=0.1
                                )
                                
                                for idx, indicator in enumerate(indicators_with_data, 1):
                                    plot_data = historical_data[['year', indicator]].dropna()
                                    
                                    if not plot_data.empty:
                                        fig_trends.add_trace(
                                            go.Scatter(
                                                x=plot_data['year'],
                                                y=plot_data[indicator],
                                                mode='lines+markers',
                                                name=indicator,
                                                line=dict(width=2)
                                            ),
                                            row=idx, col=1
                                        )
                                
                                fig_trends.update_layout(
                                    height=200 * len(indicators_with_data),
                                    showlegend=False,
                                    title_text="Climate Indicators Trends (World Bank Data)"
                                )
                                
                                st.plotly_chart(fig_trends, use_container_width=True)
                                
                                with st.expander("View Raw Data"):
                                    st.dataframe(historical_data)
                            else:
                                st.warning("⚠️ No indicator data with valid values available for visualization")
                    else:
                        st.warning("⚠️ No data available from World Bank for this country in the specified time range")
                except Exception as e:
                    st.error(f"❌ Error fetching World Bank data: {str(e)}")
    
    with tab2:
        st.header("🧠 Neural Network Performance Metrics")
        
        if predictor.metrics:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Accuracy", f"{predictor.metrics['accuracy']*100:.2f}%")
            with col2:
                st.metric("Precision", f"{predictor.metrics['precision']*100:.2f}%")
            with col3:
                st.metric("Recall", f"{predictor.metrics['recall']*100:.2f}%")
            with col4:
                st.metric("F1 Score", f"{predictor.metrics['f1_score']*100:.2f}%")
            
            st.subheader("Confusion Matrix")
            
            cm = np.array(predictor.metrics['confusion_matrix'])
            labels = predictor.label_encoder.classes_
            
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=labels,
                y=labels,
                colorscale='Blues',
                text=cm,
                texttemplate='%{text}',
                textfont={"size": 16}
            ))
            
            fig_cm.update_layout(
                title="Confusion Matrix",
                xaxis_title="Predicted",
                yaxis_title="Actual",
                height=400
            )
            
            st.plotly_chart(fig_cm, use_container_width=True)
            
            st.subheader("Classification Report")
            st.text(predictor.metrics['classification_report'])
            
            st.subheader("Model Architecture")
            st.info("""
            *Neural Network Architecture:*
            - Input Layer: Climate indicators (CO2, temperature, forest area, etc.)
            - Hidden Layer 1: 128 neurons with ReLU activation + 30% Dropout
            - Hidden Layer 2: 64 neurons with ReLU activation + 30% Dropout
            - Hidden Layer 3: 32 neurons with ReLU activation + 20% Dropout
            - Output Layer: 3 classes (Low, Medium, High risk) with Softmax activation
            
            *Training Details:*
            - Optimizer: Adam
            - Loss Function: Sparse Categorical Crossentropy
            - Training Epochs: 50
            - Batch Size: 32
            """)
        else:
            st.warning("Model metrics not available. Please train the model first.")
    
    with tab3:
        st.header(f"🌤️ Real-time Weather Data: {selected_country_name}")
        
        city_name = st.text_input("Enter city name", value=selected_country_name.split()[0] if selected_country_name else "London")
        
        if st.button("Get Weather Data"):
            with st.spinner("Fetching weather data..."):
                current_weather = weather_fetcher.get_current_weather(city_name)
                
                if current_weather:
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Temperature", f"{current_weather['main']['temp']:.1f}°C")
                    with col2:
                        st.metric("Humidity", f"{current_weather['main']['humidity']:.0f}%")
                    with col3:
                        st.metric("Pressure", f"{current_weather['main']['pressure']:.0f} hPa")
                    with col4:
                        st.metric("Wind Speed", f"{current_weather['wind']['speed']:.1f} m/s")
                    
                    st.info(f"Weather: {current_weather['weather'][0]['description'].title()}")
                    
                    forecast = weather_fetcher.get_forecast(city_name)
                    
                    if forecast and 'list' in forecast:
                        st.subheader("5-Day Temperature Forecast")
                        
                        temps = [item['main']['temp'] for item in forecast['list'][:5]]
                        days = [f"Day {i+1}" for i in range(5)]
                        
                        fig_forecast = go.Figure(data=[
                            go.Bar(x=days, y=temps, marker_color='lightblue')
                        ])
                        
                        fig_forecast.update_layout(
                            title="Temperature Forecast",
                            xaxis_title="Days",
                            yaxis_title="Temperature (°C)",
                            height=300
                        )
                        
                        st.plotly_chart(fig_forecast, use_container_width=True)
    
    with tab4:
        st.header("📰 Climate News Sentiment Analysis")
        
        with st.spinner("Analyzing climate news sentiment..."):
            news_articles = news_fetcher.get_climate_news(query='climate change', max_results=10)
            
            if news_articles:
                sentiment_df = sentiment_analyzer.analyze_news_batch(news_articles)
                
                if not sentiment_df.empty:
                    summary = sentiment_analyzer.get_sentiment_summary(sentiment_df)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Positive", f"{summary['positive_pct']:.1f}%")
                    with col2:
                        st.metric("Negative", f"{summary['negative_pct']:.1f}%")
                    with col3:
                        st.metric("Neutral", f"{summary['neutral_pct']:.1f}%")
                    with col4:
                        climate_score = sentiment_analyzer.get_climate_sentiment_score(sentiment_df)
                        st.metric("Climate Sentiment Score", f"{climate_score:.1f}/100")
                    
                    st.subheader("Sentiment Distribution")
                    
                    sentiment_counts = sentiment_df['sentiment'].value_counts()
                    
                    fig_sentiment = go.Figure(data=[
                        go.Pie(
                            labels=sentiment_counts.index,
                            values=sentiment_counts.values,
                            marker=dict(colors=['#28a745', '#ffc107', '#dc3545'])
                        )
                    ])
                    
                    fig_sentiment.update_layout(height=300)
                    st.plotly_chart(fig_sentiment, use_container_width=True)
                    
                    st.subheader("Recent Climate News")
                    
                    for idx, row in sentiment_df.iterrows():
                        sentiment_color = {'Positive': 'green', 'Negative': 'red', 'Neutral': 'gray'}[row['sentiment']]
                        
                        st.markdown(f"""
                        <div style='padding: 10px; margin: 10px 0; border-left: 4px solid {sentiment_color}; background-color: #f8f9fa;'>
                            <strong>{row['title']}</strong><br>
                            <small>Source: {row['source']} | Sentiment: <span style='color: {sentiment_color};'>{row['sentiment']}</span> (Polarity: {row['polarity']:.2f})</small>
                        </div>
                        """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    ### About This Application
    
    This AI-driven solution addresses *UN SDG 13: Climate Action* using:
    
    - 🧠 *Neural Networks*: Deep learning model for climate risk prediction
    - 📊 *World Bank Data*: Historical climate indicators
    - 🌤️ *Real-time APIs*: Current weather conditions
    - 📰 *NLP Analysis*: Sentiment analysis of climate news
    
    *Model Metrics:*
    - Accuracy, Precision, Recall, F1-Score
    - Confusion Matrix visualization
    
    *Data Sources:*
    - World Bank Open Data API
    - OpenWeatherMap API
    - Climate news feeds
    """)

if _name_ == "_main_":
    main()
