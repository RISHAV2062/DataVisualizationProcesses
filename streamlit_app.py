import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Fortune 500 Stock Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    h1 {
        color: #1f77b4;
        font-weight: 700;
    }
    h2, h3 {
        color: #2c3e50;
    }
    </style>
""", unsafe_allow_html=True)

# Fortune 500 company tickers (top companies)
FORTUNE_500_TICKERS = {
    'Apple': 'AAPL', 'Microsoft': 'MSFT', 'Alphabet': 'GOOGL', 'Amazon': 'AMZN',
    'NVIDIA': 'NVDA', 'Meta': 'META', 'Berkshire Hathaway': 'BRK-B', 'Tesla': 'TSLA',
    'Visa': 'V', 'JPMorgan Chase': 'JPM', 'Walmart': 'WMT', 'Johnson & Johnson': 'JNJ',
    'Procter & Gamble': 'PG', 'Mastercard': 'MA', 'UnitedHealth': 'UNH', 'Home Depot': 'HD',
    'Chevron': 'CVX', 'Merck': 'MRK', 'AbbVie': 'ABBV', 'Coca-Cola': 'KO',
    'PepsiCo': 'PEP', 'Costco': 'COST', 'McDonald\'s': 'MCD', 'Intel': 'INTC',
    'Cisco': 'CSCO', 'Adobe': 'ADBE', 'Netflix': 'NFLX', 'Disney': 'DIS',
    'Salesforce': 'CRM', 'Oracle': 'ORCL', 'Pfizer': 'PFE', 'Nike': 'NKE',
    'Abbott': 'ABT', 'Texas Instruments': 'TXN', 'Broadcom': 'AVGO', 'Qualcomm': 'QCOM'
}

@st.cache_data(ttl=3600)
def fetch_stock_data(ticker, period='1y'):
    """Fetch stock data with caching"""
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        info = stock.info
        return df, info
    except:
        return None, None

def calculate_metrics(df):
    """Calculate key performance metrics"""
    if df is None or len(df) == 0:
        return None
    
    current_price = df['Close'].iloc[-1]
    start_price = df['Close'].iloc[0]
    price_change = current_price - start_price
    price_change_pct = (price_change / start_price) * 100
    
    high_52w = df['High'].max()
    low_52w = df['Low'].min()
    avg_volume = df['Volume'].mean()
    
    # Volatility (standard deviation of returns)
    returns = df['Close'].pct_change()
    volatility = returns.std() * np.sqrt(252) * 100  # Annualized
    
    # Moving averages
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()
    
    return {
        'current_price': current_price,
        'price_change': price_change,
        'price_change_pct': price_change_pct,
        'high_52w': high_52w,
        'low_52w': low_52w,
        'avg_volume': avg_volume,
        'volatility': volatility,
        'ma50': df['MA50'].iloc[-1] if len(df) >= 50 else None,
        'ma200': df['MA200'].iloc[-1] if len(df) >= 200 else None
    }

def create_candlestick_chart(df, company_name):
    """Create interactive candlestick chart with volume"""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3],
        subplot_titles=(f'{company_name} Stock Price', 'Trading Volume')
    )
    
    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price',
            increasing_line_color='#00ff00',
            decreasing_line_color='#ff0000'
        ),
        row=1, col=1
    )
    
    # Moving averages
    if 'MA50' in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df['MA50'], name='MA50',
                      line=dict(color='orange', width=1)),
            row=1, col=1
        )
    if 'MA200' in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df['MA200'], name='MA200',
                      line=dict(color='blue', width=1)),
            row=1, col=1
        )
    
    # Volume bars
    colors = ['red' if df['Close'].iloc[i] < df['Open'].iloc[i] else 'green' 
              for i in range(len(df))]
    fig.add_trace(
        go.Bar(x=df.index, y=df['Volume'], name='Volume',
               marker_color=colors, showlegend=False),
        row=2, col=1
    )
    
    fig.update_layout(
        height=700,
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        template='plotly_white'
    )
    
    return fig

def create_comparison_chart(selected_companies, period='1y'):
    """Create normalized comparison chart for multiple companies"""
    fig = go.Figure()
    
    for company, ticker in selected_companies.items():
        df, _ = fetch_stock_data(ticker, period)
        if df is not None and len(df) > 0:
            # Normalize to 100
            normalized = (df['Close'] / df['Close'].iloc[0]) * 100
            fig.add_trace(go.Scatter(
                x=df.index,
                y=normalized,
                name=company,
                mode='lines',
                line=dict(width=2)
            ))
    
    fig.update_layout(
        title='Normalized Stock Performance Comparison (Base = 100)',
        xaxis_title='Date',
        yaxis_title='Normalized Price',
        hovermode='x unified',
        height=500,
        template='plotly_white'
    )
    
    return fig

def create_heatmap(companies_data):
    """Create correlation heatmap"""
    price_data = {}
    
    for company, ticker in companies_data.items():
        df, _ = fetch_stock_data(ticker, '1y')
        if df is not None and len(df) > 0:
            price_data[company] = df['Close']
    
    if len(price_data) > 1:
        df_prices = pd.DataFrame(price_data)
        correlation = df_prices.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=correlation.values,
            x=correlation.columns,
            y=correlation.columns,
            colorscale='RdBu',
            zmid=0,
            text=correlation.values,
            texttemplate='%{text:.2f}',
            textfont={"size": 10},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title='Stock Price Correlation Matrix',
            height=600,
            template='plotly_white'
        )
        
        return fig
    return None

def create_performance_bar(companies_data):
    """Create bar chart of year-to-date performance"""
    performance = []
    
    for company, ticker in companies_data.items():
        df, _ = fetch_stock_data(ticker, '1y')
        if df is not None and len(df) > 0:
            metrics = calculate_metrics(df)
            if metrics:
                performance.append({
                    'Company': company,
                    'YTD Return (%)': metrics['price_change_pct'],
                    'Volatility (%)': metrics['volatility']
                })
    
    if performance:
        df_perf = pd.DataFrame(performance).sort_values('YTD Return (%)', ascending=False)
        
        fig = go.Figure()
        
        colors = ['green' if x > 0 else 'red' for x in df_perf['YTD Return (%)']]
        
        fig.add_trace(go.Bar(
            x=df_perf['Company'],
            y=df_perf['YTD Return (%)'],
            marker_color=colors,
            text=df_perf['YTD Return (%)'].round(2),
            textposition='outside',
            name='YTD Return'
        ))
        
        fig.update_layout(
            title='Year-to-Date Performance Comparison',
            xaxis_title='Company',
            yaxis_title='Return (%)',
            height=500,
            template='plotly_white',
            showlegend=False
        )
        
        return fig
    return None

def create_volatility_scatter(companies_data):
    """Create risk-return scatter plot"""
    data = []
    
    for company, ticker in companies_data.items():
        df, _ = fetch_stock_data(ticker, '1y')
        if df is not None and len(df) > 0:
            metrics = calculate_metrics(df)
            if metrics:
                data.append({
                    'Company': company,
                    'Return (%)': metrics['price_change_pct'],
                    'Volatility (%)': metrics['volatility']
                })
    
    if data:
        df_scatter = pd.DataFrame(data)
        
        fig = px.scatter(
            df_scatter,
            x='Volatility (%)',
            y='Return (%)',
            text='Company',
            size=[20]*len(df_scatter),
            color='Return (%)',
            color_continuous_scale='RdYlGn',
            title='Risk-Return Analysis'
        )
        
        fig.update_traces(textposition='top center')
        fig.update_layout(height=500, template='plotly_white')
        
        return fig
    return None

# Main App
def main():
    st.title('📈 Fortune 500 Stock Analytics Dashboard')
    st.markdown('### Advanced Analysis of Top Fortune 500 Companies')
    
    # Sidebar
    st.sidebar.header('🎯 Controls')
    
    # Analysis mode
    analysis_mode = st.sidebar.radio(
        'Analysis Mode',
        ['Single Company Deep Dive', 'Multi-Company Comparison', 'Portfolio Analysis']
    )
    
    # Time period selection
    period_map = {
        '1 Month': '1mo',
        '3 Months': '3mo',
        '6 Months': '6mo',
        '1 Year': '1y',
        '2 Years': '2y',
        '5 Years': '5y'
    }
    period_label = st.sidebar.selectbox('Time Period', list(period_map.keys()), index=3)
    period = period_map[period_label]
    
    if analysis_mode == 'Single Company Deep Dive':
        # Single company analysis
        selected_company = st.sidebar.selectbox('Select Company', list(FORTUNE_500_TICKERS.keys()))
        ticker = FORTUNE_500_TICKERS[selected_company]
        
        with st.spinner(f'Loading data for {selected_company}...'):
            df, info = fetch_stock_data(ticker, period)
            
            if df is not None and len(df) > 0:
                metrics = calculate_metrics(df)
                
                # Key metrics
                col1, col2, col3, col4, col5 = st.columns(5)
                
                with col1:
                    st.metric(
                        'Current Price',
                        f'${metrics["current_price"]:.2f}',
                        f'{metrics["price_change_pct"]:.2f}%'
                    )
                
                with col2:
                    st.metric('52W High', f'${metrics["high_52w"]:.2f}')
                
                with col3:
                    st.metric('52W Low', f'${metrics["low_52w"]:.2f}')
                
                with col4:
                    st.metric('Volatility', f'{metrics["volatility"]:.2f}%')
                
                with col5:
                    st.metric('Avg Volume', f'{metrics["avg_volume"]/1e6:.2f}M')
                
                # Charts
                st.plotly_chart(create_candlestick_chart(df, selected_company), use_container_width=True)
                
                # Additional info
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader('📊 Technical Indicators')
                    if metrics['ma50']:
                        st.write(f"**50-Day MA:** ${metrics['ma50']:.2f}")
                    if metrics['ma200']:
                        st.write(f"**200-Day MA:** ${metrics['ma200']:.2f}")
                    st.write(f"**Price Change:** ${metrics['price_change']:.2f} ({metrics['price_change_pct']:.2f}%)")
                
                with col2:
                    st.subheader('ℹ️ Company Info')
                    if info:
                        st.write(f"**Sector:** {info.get('sector', 'N/A')}")
                        st.write(f"**Industry:** {info.get('industry', 'N/A')}")
                        if 'marketCap' in info:
                            st.write(f"**Market Cap:** ${info['marketCap']/1e9:.2f}B")
            else:
                st.error('Unable to fetch data. Please try again.')
    
    elif analysis_mode == 'Multi-Company Comparison':
        # Multi-company comparison
        selected_companies = st.sidebar.multiselect(
            'Select Companies (2-10)',
            list(FORTUNE_500_TICKERS.keys()),
            default=list(FORTUNE_500_TICKERS.keys())[:5],
            max_selections=10
        )
        
        if len(selected_companies) >= 2:
            companies_dict = {c: FORTUNE_500_TICKERS[c] for c in selected_companies}
            
            with st.spinner('Loading comparison data...'):
                # Comparison chart
                st.plotly_chart(create_comparison_chart(companies_dict, period), use_container_width=True)
                
                # Performance bar chart
                perf_chart = create_performance_bar(companies_dict)
                if perf_chart:
                    st.plotly_chart(perf_chart, use_container_width=True)
                
                # Risk-return scatter
                scatter_chart = create_volatility_scatter(companies_dict)
                if scatter_chart:
                    st.plotly_chart(scatter_chart, use_container_width=True)
        else:
            st.warning('Please select at least 2 companies for comparison.')
    
    else:  # Portfolio Analysis
        st.sidebar.subheader('Portfolio Builder')
        selected_portfolio = st.sidebar.multiselect(
            'Select Companies for Portfolio',
            list(FORTUNE_500_TICKERS.keys()),
            default=list(FORTUNE_500_TICKERS.keys())[:8]
        )
        
        if len(selected_portfolio) >= 3:
            portfolio_dict = {c: FORTUNE_500_TICKERS[c] for c in selected_portfolio}
            
            with st.spinner('Analyzing portfolio...'):
                # Correlation heatmap
                heatmap = create_heatmap(portfolio_dict)
                if heatmap:
                    st.plotly_chart(heatmap, use_container_width=True)
                
                # Performance metrics table
                st.subheader('📋 Portfolio Performance Metrics')
                performance = []
                
                for company, ticker in portfolio_dict.items():
                    df, _ = fetch_stock_data(ticker, period)
                    if df is not None and len(df) > 0:
                        metrics = calculate_metrics(df)
                        if metrics:
                            performance.append({
                                'Company': company,
                                'Current Price': f"${metrics['current_price']:.2f}",
                                'YTD Return': f"{metrics['price_change_pct']:.2f}%",
                                'Volatility': f"{metrics['volatility']:.2f}%",
                                '52W High': f"${metrics['high_52w']:.2f}",
                                '52W Low': f"${metrics['low_52w']:.2f}"
                            })
                
                if performance:
                    df_performance = pd.DataFrame(performance)
                    st.dataframe(df_performance, use_container_width=True)
        else:
            st.warning('Please select at least 3 companies for portfolio analysis.')
    
    # Footer
    st.sidebar.markdown('---')
    st.sidebar.markdown('**Data Source:** Yahoo Finance')
    st.sidebar.markdown('**Last Updated:** ' + datetime.now().strftime('%Y-%m-%d %H:%M'))

if __name__ == '__main__':
    main()
