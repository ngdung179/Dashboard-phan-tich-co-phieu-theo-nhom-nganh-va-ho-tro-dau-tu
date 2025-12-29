import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import base64
from PIL import Image
import subprocess
import os
from datetime import datetime, timedelta

# --- THƯ VIỆN CHO AI & ML ---
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from scipy.stats import norm

# ==========================================
# 1. CẤU HÌNH TRANG & DỮ LIỆU
# ==========================================
st.set_page_config(
    page_title="Dashboard Nhóm 13",
    page_icon="PTIT.png",
    layout="wide"
)

def update_data_if_needed():
    data_file = 'dulieusauxuly/historical_data_clean.csv'
    if os.path.exists(data_file):
        file_time = datetime.fromtimestamp(os.path.getmtime(data_file))
        if datetime.now() - file_time > timedelta(hours=24):
            print("Dữ liệu cũ, đang cập nhật...")
            try:
                subprocess.run(["python", "laydulieu.py"], check=True, cwd=os.getcwd())
                subprocess.run(["python", "tienxulydulieu.py"], check=True, cwd=os.getcwd())
            except subprocess.CalledProcessError as e:
                print(f"Lỗi cập nhật: {e}")
    else:
        # Nếu không có file, chạy lần đầu
        try:
            subprocess.run(["python", "laydulieu.py"], check=True, cwd=os.getcwd())
            subprocess.run(["python", "tienxulydulieu.py"], check=True, cwd=os.getcwd())
        except subprocess.CalledProcessError as e:
            print(f"Lỗi khởi tạo dữ liệu: {e}")

# Gọi cập nhật nếu cần
update_data_if_needed()

def get_img_as_base64(file):
    try:
        with open(file, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except:
        return ""

# Chèn Logo
try:
    img = get_img_as_base64("PTIT.png")
    if img:
        logo_html = f"""
            <div style="display: flex; justify-content: center; margin-bottom: 20px;">
                <img src="data:image/png;base64,{img}" width="100" style="border-radius: 10px;">
            </div>
        """
        st.sidebar.markdown(logo_html, unsafe_allow_html=True)
except Exception as e:
    pass

# Hàm load dữ liệu
@st.cache_data
def load_data():
    try:
        df_hist = pd.read_csv('dulieusauxuly/historical_data_clean.csv')
        df_hist['Date'] = pd.to_datetime(df_hist['Date'])
        df_fin = pd.read_csv('dulieusauxuly/financial_info_clean.csv')
        return df_hist, df_fin
    except:
        return pd.DataFrame(), pd.DataFrame()

df_hist, df_fin = load_data()
if df_hist.empty:
    st.error("Không tìm thấy dữ liệu. Hãy chạy file tienxulydulieu.py trước.")
    st.stop()

# ==========================================
# I. KHU VỰC ĐIỀU KHIỂN (SIDEBAR)
# ==========================================
st.sidebar.title("Dashboard")

available_tickers = df_hist['Ticker'].unique()
selected_ticker = st.sidebar.selectbox("Chọn Mã Cổ phiếu", available_tickers, index=0)

ticker_sector = df_fin[df_fin['Ticker'] == selected_ticker]['Sector'].values[0] if 'Sector' in df_fin.columns else "N/A"
st.sidebar.caption(f"Nhóm ngành: {ticker_sector}")

min_date = df_hist['Date'].min()
max_date = df_hist['Date'].max()

start_date = st.sidebar.date_input("Ngày bắt đầu", min_date, min_value=min_date, max_value=max_date)
end_date = st.sidebar.date_input("Ngày kết thúc", max_date, min_value=min_date, max_value=max_date)

if start_date > end_date:
    st.sidebar.error("Ngày bắt đầu phải nhỏ hơn ngày kết thúc!")

if st.sidebar.button("Cập nhật Dữ liệu"):
    with st.spinner("Đang cập nhật dữ liệu..."):
        try:
            # Chạy laydulieu.py
            subprocess.run(["python", "laydulieu.py"], check=True, cwd=os.getcwd())
            # Chạy tienxulydulieu.py
            subprocess.run(["python", "tienxulydulieu.py"], check=True, cwd=os.getcwd())
            st.cache_data.clear()
            st.toast('Dữ liệu đã được cập nhật!', icon='✅')
            st.rerun()
        except subprocess.CalledProcessError as e:
            st.error(f"Lỗi khi cập nhật dữ liệu: {e}")

df_filtered = df_hist[
    (df_hist['Ticker'] == selected_ticker) & 
    (df_hist['Date'] >= pd.to_datetime(start_date)) & 
    (df_hist['Date'] <= pd.to_datetime(end_date))
]

# ==========================================
# MAIN DASHBOARD
# ==========================================
st.title(f"Mã Cổ phiếu: {selected_ticker}")

latest_data = df_filtered.iloc[-1]
prev_data = df_filtered.iloc[-2]
change = latest_data['Close'] - prev_data['Close']
pct_change = (change / prev_data['Close']) * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("Giá đóng cửa", f"{latest_data['Close']:,.0f}", f"{change:,.0f} ({pct_change:.2f}%)", help="Giá khớp lệnh cuối cùng của phiên giao dịch gần nhất. Màu xanh/đỏ thể hiện tăng/giảm so với phiên trước.")
col2.metric("Khối lượng", f"{latest_data['Volume']:,.0f}", help="Tổng số lượng cổ phiếu được giao dịch (mua/bán) thành công trong phiên này.")
col3.metric("RSI (14)", f"{latest_data['RSI_14']:.2f}", help="Chỉ số sức mạnh tương đối (14 ngày).\n- > 70: Quá mua (Cẩn thận giảm).\n- < 30: Quá bán (Cơ hội hồi phục).")
col4.metric("Vốn hóa (Tỷ VND)", f"{df_fin[df_fin['Ticker']==selected_ticker]['Market_Cap_Billion'].values[0]:,.0f}", help="Tổng giá trị thị trường của doanh nghiệp = (Giá cổ phiếu x Số lượng cổ phiếu lưu hành).")

# TAB
tab1, tab2, tab3, tab4 = st.tabs(["Phân tích Kỹ thuật", "Giá trị & Tài chính", "Phân tích rủi ro", "Dự báo & So sánh mô hình"])

# ==========================================
# II. PHÂN TÍCH KỸ THUẬT
# ==========================================
with tab1:
    st.subheader("Diễn biến Giá & Khối lượng")
    fig_price = go.Figure()
    fig_price.add_trace(go.Candlestick(
        x=df_filtered['Date'],
        open=df_filtered['Open'], high=df_filtered['High'],
        low=df_filtered['Low'], close=df_filtered['Close'],
        name='Giá thị trường'
    ))
    fig_price.add_trace(go.Scatter(x=df_filtered['Date'], y=df_filtered['MA20'], line=dict(color='orange', width=1), name='MA 20'))
    fig_price.add_trace(go.Scatter(x=df_filtered['Date'], y=df_filtered['MA50'], line=dict(color='blue', width=1), name='MA 50'))
    fig_price.update_layout(height=500, xaxis_rangeslider_visible=False, template="plotly_white")
    st.plotly_chart(fig_price, use_container_width=True)
    
    # 2. Biểu đồ Khối lượng 
    st.subheader("Khối lượng giao dịch")
    
    # Dùng bộ màu Neon tương phản cao:
    # - Tăng (Up): Màu Xanh lá mạ sáng (#00E396)
    # - Giảm (Down): Màu Đỏ tươi (#FF4560)
    vol_colors = ['#00E396' if c >= o else '#FF4560' for c, o in zip(df_filtered['Close'], df_filtered['Open'])]

    fig_vol = go.Figure()
    
    fig_vol.add_trace(go.Bar(
        x=df_filtered['Date'],
        y=df_filtered['Volume'],
        name='Volume',
        marker_color=vol_colors,
        marker_line_width=0,  # Bỏ viền để cột trông dày hơn
        opacity=1.0           # Độ đậm 100% (không trong suốt)
    ))

    fig_vol.update_layout(
        height=350,
        title=dict(text=f"Volume - Trung bình: {df_filtered['Volume'].mean():,.0f}"),
        template="plotly_dark", # Nền tối
        xaxis_rangeslider_visible=False,
        yaxis=dict(
            title="Khối lượng",
            side="right",
            showgrid=True,        # Hiện lưới ngang mờ để dễ so sánh
            gridcolor='rgba(128,128,128,0.2)' # Màu lưới xám nhạt
        ),
        margin=dict(l=0, r=20, t=40, b=20),
        bargap=0.1 # Giảm khoảng cách giữa các cột để chúng to hơn
    )
    st.plotly_chart(fig_vol, use_container_width=True)

# ... (Đặt đoạn này vào vị trí bạn muốn hiển thị, ví dụ cuối Tab 1 hoặc trong Tab 3) ...

    st.markdown("---")
    st.subheader("Phân tích Tương quan: Giá & Khối lượng")
    
    # 1. Chuẩn bị dữ liệu màu sắc (Xanh nếu tăng, Đỏ nếu giảm)
    # Tạo cột tạm để tô màu cho đẹp
    df_chart = df_filtered.copy()
    df_chart['Trend'] = np.where(df_chart['Daily_Return'] >= 0, 'Tăng', 'Giảm')
    
    # 2. Vẽ biểu đồ Scatter (Phân tán)
    fig_corr_vol = px.scatter(
        df_chart, 
        x="Volume", 
        y="Close", 
        color="Trend",
        color_discrete_map={'Tăng': '#00E396', 'Giảm': '#FF4560'}, # Màu Neon Xanh/Đỏ
        hover_data=['Date', 'Daily_Return'], # Hiện ngày khi di chuột vào
        title="Biểu đồ Phân tán: Quan hệ giữa Khối lượng và Giá đóng cửa"
    )

    # 3. Tinh chỉnh giao diện
    fig_corr_vol.update_layout(
        template="plotly_dark",
        height=500,
        xaxis_title="Khối lượng giao dịch (Cổ phiếu)",
        yaxis_title="Giá đóng cửa (VND)",
        legend_title="Trạng thái phiên"
    )

    st.plotly_chart(fig_corr_vol, use_container_width=True)
    
    # 4. Tính hệ số tương quan cụ thể
    correlation = df_filtered['Close'].corr(df_filtered['Volume'])
    
    # Đánh giá ý nghĩa
    corr_meaning = ""
    if correlation > 0.5: corr_meaning = "(Tương quan Dương mạnh - Giá tăng thì Vol tăng)"
    elif correlation < -0.5: corr_meaning = "(Tương quan Âm mạnh - Giá giảm thì Vol tăng)"
    else: corr_meaning = "(Ít tương quan - Giá và Vol không ảnh hưởng nhiều lẫn nhau)"
    
    st.info(f"**Hệ số tương quan (Correlation Coefficient): {correlation:.2f}** {corr_meaning}")

# ==========================================
# III. PHÂN TÍCH GIÁ TRỊ
# ==========================================
with tab2:
    st.subheader("Các yếu tố thúc đẩy giá trị")
    fin_data = df_fin[df_fin['Ticker'] == selected_ticker].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P/E Ratio", f"{fin_data['PE_Ratio']:.2f}", help="**Hệ số Giá/Lợi nhuận (Price to Earnings)**\n\n"
             "Nhà đầu tư phải bỏ ra bao nhiêu đồng để đổi lấy 1 đồng lợi nhuận từ công ty.\n"
             "- **Thấp:** Có thể là cổ phiếu đang bị định giá rẻ (cơ hội mua).\n"
             "- **Cao:** Kỳ vọng tăng trưởng cao hoặc đang bị định giá đắt.")
    c2.metric("P/B Ratio", f"{fin_data['PB_Ratio']:.2f}", help="**Hệ số Giá/Giá trị sổ sách (Price to Book)**\n\n"
             "So sánh giá thị trường của cổ phiếu với giá trị tài sản ròng (sổ sách) của công ty.\n"
             "- **P/B < 1:** Giá cổ phiếu thấp hơn cả giá trị tài sản thực (thường gặp ở cổ phiếu Bank/BĐS khi thị trường xấu).")
    c3.metric("ROE (%)", f"{fin_data['ROE']*100:.2f}%",  help="**Tỷ suất lợi nhuận trên vốn chủ sở hữu (Return On Equity)**\n\n"
             "Đo lường hiệu quả sử dụng vốn. Công ty tạo ra bao nhiêu đồng lãi từ 100 đồng vốn của cổ đông.\n"
             "- **ROE > 15%:** Thường là dấu hiệu của một công ty làm ăn rất hiệu quả và có lợi thế cạnh tranh.")
    c4.metric("EPS (VND)", f"{fin_data['EPS']:,.0f}",  help="**Lợi nhuận trên mỗi cổ phiếu (Earnings Per Share)**\n\n"
             "Phần lợi nhuận sau thuế phân bổ cho một cổ phiếu đang lưu hành.\n"
             "- Đây là chỉ số quan trọng nhất để tính toán P/E.")
    
    current_sector = fin_data['Sector']
    sector_peers = df_fin[df_fin['Sector'] == current_sector]
    avg_pe_sector = sector_peers['PE_Ratio'].mean()
    
    st.markdown("---")
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=[selected_ticker, f"TB Ngành {current_sector}"],
        y=[fin_data['PE_Ratio'], avg_pe_sector],
        marker_color=['#2E86C1', '#BDC3C7'],
        text=[f"{fin_data['PE_Ratio']:.2f}", f"{avg_pe_sector:.2f}"], textposition='auto'
    ))
    fig_bar.update_layout(title="So sánh P/E", height=400)
    st.plotly_chart(fig_bar, use_container_width=True)
    # ==========================================
    # GỢI Ý HỖ TRỢ QUYẾT ĐỊNH ĐẦU TƯ (RULE-BASED)
    # ==========================================
    st.markdown("---")
    st.subheader("Gợi ý hỗ trợ quyết định đầu tư")

    pe_ratio = fin_data['PE_Ratio']
    roe = fin_data['ROE']

    if pe_ratio < avg_pe_sector and roe >= 0.15:
        st.success(
            f"Cổ phiếu {selected_ticker} đang được định giá thấp hơn trung bình "
            f"ngành {current_sector} và có hiệu quả sinh lời tốt (ROE ≥ 15%)."
        )

    elif pe_ratio < avg_pe_sector and roe < 0.15:
        st.info(
            f"Cổ phiếu {selected_ticker} có định giá hấp dẫn so với "
            f"ngành {current_sector}, nhưng hiệu quả sinh lời chưa thực sự nổi bật."
        )

    elif pe_ratio >= avg_pe_sector and roe >= 0.15:
        st.warning(
            f"Cổ phiếu {selected_ticker} có hiệu quả sinh lời tốt, "
            f"nhưng mức định giá đang cao hơn trung bình ngành {current_sector}."
        )

    else:
        st.error(
            f"Cổ phiếu {selected_ticker} hiện chưa có nhiều yếu tố tích cực "
            f"khi so sánh trong nhóm ngành {current_sector}."
        )

    st.markdown("**Căn cứ phân tích:**")

    col1, col2, col3 = st.columns(3)

    col1.metric("P/E cổ phiếu", round(pe_ratio, 2))
    col2.metric(f"P/E TB ngành {current_sector}", round(avg_pe_sector, 2))
    col3.metric("ROE", f"{roe*100:.2f}%")

    st.caption(
        "Gợi ý được xây dựng theo rule-based logic, kết hợp chỉ số định giá (P/E) "
        "và hiệu quả hoạt động (ROE)"
    )

    
    

# ==========================================
# IV. RỦI RO
# ==========================================
with tab3:
    st.subheader("Phân tích Rủi ro & Thống kê")
    st.markdown("#### Đánh giá Rủi ro (VaR)")
    returns = df_filtered['Daily_Return'].dropna()
    
    if not returns.empty:
        mean_return = returns.mean()
        std_dev = returns.std()
        var_95 = norm.ppf(0.05, mean_return, std_dev)
        
        col_risk1, col_risk2 = st.columns(2)

        with col_risk1:
            st.metric(
                label="Độ biến động (Volatility)",
                value=f"{std_dev*100:.2f}%",
                help="**Độ lệch chuẩn (Standard Deviation)**\n\n"
                     "Đo lường mức độ 'rung lắc' trung bình hàng ngày của cổ phiếu.\n"
                     "- **Cao (>2%):** Cổ phiếu biến động mạnh, rủi ro cao nhưng cơ hội lãi nhanh.\n"
                     "- **Thấp (<1%):** Cổ phiếu ổn định, an toàn."
            )

        with col_risk2:
            st.metric(
                label="Value at Risk (VaR 95%)",
                value=f"{var_95*100:.2f}%",
                help="**Giá trị chịu rủi ro (VaR) ở độ tin cậy 95%**\n\n"
                     "Dự báo khoản lỗ tối đa trong 1 ngày.\n"
            )
        
        # ==========================================
        # ĐÁNH GIÁ RỦI RO NGẮN (VOLATILITY)
        # ==========================================
        st.markdown("### Đánh giá rủi ro ngắn hạn")

        # Volatility cổ phiếu (đã có Daily_Return trong dữ liệu)
        vol_stock = df_filtered['Daily_Return'].std()

        # Volatility trung bình ngành
        sector_data = df_hist[df_hist['Ticker'].isin(
            df_fin[df_fin['Sector'] == current_sector]['Ticker']
        )]
        vol_sector = sector_data.groupby('Ticker')['Daily_Return'].std().mean()

        col_r1, col_r2 = st.columns(2)

        col_r1.metric(
            "Volatility cổ phiếu",
            f"{vol_stock*100:.2f}%"
        )

        col_r2.metric(
            f"Volatility TB ngành {current_sector}",
            f"{vol_sector*100:.2f}%"
        )

        if vol_stock < vol_sector:
            st.success(
                "Cổ phiếu có mức biến động giá thấp hơn trung bình ngành, "
                "phù hợp với nhà đầu tư có khẩu vị rủi ro thấp."
            )
        else:
            st.warning(
                "Cổ phiếu có mức biến động giá cao hơn trung bình ngành, "
                "nhà đầu tư cần cân nhắc yếu tố rủi ro ngắn hạn."
        )

        # 1. tiêu đề 
        st.subheader(
            "Phân phối lợi suất hàng ngày",
            help="**Biểu đồ Histogram (Phân phối tần suất)**\n\n"
                 "Biểu đồ này cho biết trong quá khứ, mức sinh lời hàng ngày của cổ phiếu thường tập trung ở khoảng nào.\n"
                 "- **Đỉnh cao nhất:** Mức lợi suất xuất hiện nhiều nhất (thường quanh 0% - đi ngang).\n"
                 "- **Đuôi bên trái (Vùng vạch đỏ):** Những ngày giảm giá mạnh. Đuôi càng dài thì rủi ro giảm sốc càng cao.\n"
                 "- **Đuôi bên phải:** Những ngày tăng giá mạnh."
        )

        # 2. Vẽ biểu đồ 
        fig_dist = px.histogram(returns, nbins=50) 
        fig_dist.add_vline(x=var_95, line_dash="dash", line_color="red", annotation_text="VaR 95%")
        
        # Tinh chỉnh lề (margin) để biểu đồ sát với tiêu đề hơn
        fig_dist.update_layout(height=350, margin=dict(t=10, b=10, l=20, r=20))
        
        st.plotly_chart(fig_dist, use_container_width=True)
    else:
        st.warning("Chưa đủ dữ liệu.")

    st.markdown("---")
    
    st.subheader(
        "Ma trận tương quan biến động giá",
        help="**Ma trận Tương quan (Correlation Matrix)**\n\n"
             "Biểu đồ này đo lường mức độ liên kết về giá giữa các cặp cổ phiếu (từ -1 đến 1).\n\n"
             "- **Màu Đỏ đậm (Gần +1):** Hai cổ phiếu thường tăng/giảm cùng nhau. (Rủi ro tập trung cao).\n"
             "- **Màu Xanh đậm (Gần -1):** Hai cổ phiếu đi ngược chiều nhau (Mã này tăng thì mã kia giảm).\n"
             "- **Màu Nhạt (Gần 0):** Hai cổ phiếu ít liên quan đến nhau. (Tốt nhất để đa dạng hóa danh mục)."
    )
    # ------------------------

    df_pivot = df_hist.pivot_table(index='Date', columns='Ticker', values='Close')
    corr_matrix = df_pivot.corr()
    
    fig_heatmap = px.imshow(
        corr_matrix, 
        text_auto=".2f", 
        aspect="auto", 
        color_continuous_scale='RdBu_r', 
        origin='lower'
    )
    
    # Cấu hình lại layout cho đẹp hơn
    fig_heatmap.update_layout(
        height=800,
        margin=dict(t=30, b=10, l=10, r=10),
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

# ==========================================
# V. DỰ BÁO AI & SO SÁNH
# ==========================================
with tab4:
    st.subheader(f"Huấn luyện, Đánh giá & Dự báo xu hướng giá {selected_ticker}")   
    
    # --- KHỞI TẠO SESSION STATE ---
    if 'models_trained' not in st.session_state:
        st.session_state.models_trained = False
    if 'model_results' not in st.session_state:
        st.session_state.model_results = {}

    # 1. Cấu hình
    c_ai1, c_ai2, c_ai3 = st.columns(3)
    
    with c_ai1:
        look_back = st.number_input(
            "Số ngày học (Lookback)", 
            value=60, min_value=30,
            help="**Cửa sổ trượt (Sliding Window)**\n\n"
                 "Số lượng ngày quá khứ liên tiếp mà mô hình sẽ dùng để dự đoán giá của ngày tiếp theo.\n"
        )
        
    with c_ai2:
        future_days = st.number_input(
            "Số ngày dự báo", 
            value=30, min_value=1,
            help="**Tầm dự báo (Horizon)**\n\n"
                 "Bạn muốn AI dự đoán giá cho bao nhiêu ngày tiếp theo trong tương lai?"
        )
        
    with c_ai3:
        epochs = st.number_input(
            "Epochs (Chỉ cho LSTM)", 
            value=20, min_value=5,
            help="**Số vòng lặp huấn luyện**\n\n"
                 "Số lần mô hình 'học đi học lại' toàn bộ tập dữ liệu.\n"
                 "- **Thấp:** Học nhanh nhưng có thể chưa nắm bắt hết quy luật.\n"
                 "- **Cao:** Học kỹ nhưng tốn thời gian và dễ bị 'học vẹt' (Overfitting)."
        )

    # Nút bấm 1: Huấn luyện
    if st.button("Huấn luyện & Kiểm thử Mô hình", type="primary"):
        with st.spinner("Đang huấn luyện Linear Regression, Random Forest và LSTM..."):
            try:
                # --- A. CHUẨN BỊ DỮ LIỆU ---
                # Lấy dữ liệu đến ngày kết thúc được chọn
                data_ai = df_hist[
                    (df_hist['Ticker'] == selected_ticker) & 
                    (df_hist['Date'] <= pd.to_datetime(end_date)) 
                ][['Date', 'Close']].sort_values('Date')

                dataset = data_ai['Close'].values.reshape(-1, 1)
                
                # Kiểm tra đủ dữ liệu
                if len(dataset) < look_back + 10:
                    st.error(f"Dữ liệu không đủ để huấn luyện. Cần ít nhất {look_back+10} dòng.")
                    st.stop()

                scaler = MinMaxScaler(feature_range=(0, 1))
                scaled_data = scaler.fit_transform(dataset)

                def create_dataset(dataset, look_back=60):
                    X, y = [], []
                    for i in range(look_back, len(dataset)):
                        X.append(dataset[i-look_back:i, 0])
                        y.append(dataset[i, 0])
                    return np.array(X), np.array(y)

                # Chia dữ liệu train/test
                training_len = int(np.ceil(len(dataset) * 0.8))
                
                train_data = scaled_data[0:training_len, :]
                X_train, y_train = create_dataset(train_data, look_back)
                
                test_data = scaled_data[training_len - look_back:, :]
                X_test, y_test = create_dataset(test_data, look_back)
                y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

                # --- B. HUẤN LUYỆN ---
                # 1. Linear Regression
                lr_model = LinearRegression()
                lr_model.fit(X_train, y_train)
                lr_pred = lr_model.predict(X_test)
                lr_pred_actual = scaler.inverse_transform(lr_pred.reshape(-1, 1))

                # 2. Random Forest
                rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
                rf_model.fit(X_train, y_train)
                rf_pred = rf_model.predict(X_test)
                rf_pred_actual = scaler.inverse_transform(rf_pred.reshape(-1, 1))

                # 3. LSTM
                X_train_lstm = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
                X_test_lstm = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
                
                lstm_model = Sequential()
                lstm_model.add(LSTM(50, return_sequences=True, input_shape=(X_train_lstm.shape[1], 1)))
                lstm_model.add(LSTM(50, return_sequences=False))
                lstm_model.add(Dense(25))
                lstm_model.add(Dense(1))
                lstm_model.compile(optimizer='adam', loss='mean_squared_error')
                lstm_model.fit(X_train_lstm, y_train, batch_size=32, epochs=epochs, verbose=0)
                
                lstm_pred = lstm_model.predict(X_test_lstm)
                lstm_pred_actual = scaler.inverse_transform(lstm_pred)

                # --- C. LƯU KẾT QUẢ ---
                st.session_state.models_trained = True
                st.session_state.model_results = {
                    'y_test_actual': y_test_actual,
                    'lr_pred': lr_pred_actual,
                    'rf_pred': rf_pred_actual,
                    'lstm_pred': lstm_pred_actual,
                    'valid_dates': data_ai['Date'].iloc[training_len:],
                    'lr_model': lr_model,
                    'rf_model': rf_model,
                    'lstm_model': lstm_model,
                    'scaler': scaler,
                    'last_data': scaled_data,
                    # LƯU Ý: Dòng này rất quan trọng để sửa lỗi ngày
                    'last_date_in_data': data_ai['Date'].iloc[-1] 
                }
                st.success("Huấn luyện hoàn tất! Xem kết quả đánh giá bên dưới.")

            except Exception as e:
                st.error(f"Lỗi huấn luyện: {e}")

    # --- HIỂN THỊ KẾT QUẢ ---
    if st.session_state.models_trained:
        results = st.session_state.model_results
        
        # 1. Bảng đánh giá
        def calculate_metrics(y_true, y_pred, name):
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            return [name, mae, rmse, r2]

        metrics_data = [
            calculate_metrics(results['y_test_actual'], results['lr_pred'], "Linear Regression"),
            calculate_metrics(results['y_test_actual'], results['rf_pred'], "Random Forest"),
            calculate_metrics(results['y_test_actual'], results['lstm_pred'], "LSTM (Deep Learning)")
        ]
        
        df_metrics = pd.DataFrame(metrics_data, columns=["Mô hình", "MAE", "RMSE", "R² Score"])
        
        st.markdown("---")
        st.markdown("#### Kết quả đánh giá độ chính xác (Trên tập kiểm thử)")
        
        # Sử dụng st.dataframe với column_config để thêm dấu ? (tooltip)
        st.dataframe(
            df_metrics,
            hide_index=True, # Ẩn cột số thứ tự 0, 1, 2
            use_container_width=True, # Giãn bảng full chiều ngang
            column_config={
                "Mô hình": st.column_config.TextColumn("Mô hình"),
                
                "MAE": st.column_config.NumberColumn(
                    "MAE",
                    help="**Mean Absolute Error (Sai số tuyệt đối trung bình)**\n\n"
                         "Trung bình mô hình dự đoán lệch bao nhiêu VND so với giá thực tế.\n"
                         "- **Càng thấp càng tốt**.\n"
                         "- Ví dụ: MAE = 500 nghĩa là dự báo lệch trung bình 500 đồng.",
                    format="%.2f"
                ),
                
                "RMSE": st.column_config.NumberColumn(
                    "RMSE",
                    help="**Root Mean Squared Error (Căn bậc hai sai số bình phương)**\n\n"
                         "Tương tự MAE nhưng **phạt nặng hơn** các lần dự báo sai lệch lớn (outliers).\n"
                         "- **Càng thấp càng tốt**.\n"
                         "- Luôn lớn hơn hoặc bằng MAE.",
                    format="%.2f"
                ),
                
                "R² Score": st.column_config.NumberColumn(
                    "R² Score",
                    help="**Coefficient of Determination (Hệ số xác định)**\n\n"
                         "Cho biết mô hình giải thích được bao nhiêu % sự biến động của giá.\n"
                         "- **Càng cao càng tốt**.\n",
                    format="%.4f"
                )
            }
        )

        st.markdown("---")
        
        # 3. Dự báo tương lai
        st.markdown("#### Dự báo xu hướng giá tương lai")
        selected_model_name = st.selectbox(
            "Chọn mô hình dự báo:", 
            ["Linear Regression", "Random Forest", "LSTM (Deep Learning)"]
        )

        if st.button("Chạy Dự báo Tương lai"):
            with st.spinner(f"Đang dùng {selected_model_name} để dự báo..."):
                scaler = results['scaler']
                # Lấy dữ liệu cuối cùng từ session state
                last_inputs = results['last_data'][len(results['last_data']) - look_back:].reshape(1, -1)
                temp_input = list(last_inputs)
                temp_input = temp_input[0].tolist()
                lst_output = []
                
                # Chọn model
                if selected_model_name == "Linear Regression":
                    model = results['lr_model']
                elif selected_model_name == "Random Forest":
                    model = results['rf_model']
                else:
                    model = results['lstm_model']

                # Vòng lặp dự báo
                for i in range(future_days):
                    if len(temp_input) > look_back:
                        x_input = np.array(temp_input[1:])
                        if selected_model_name == "LSTM (Deep Learning)":
                            x_input = x_input.reshape((1, look_back, 1))
                        else:
                            x_input = x_input.reshape(1, -1)
                            
                        yhat = model.predict(x_input, verbose=0) if selected_model_name == "LSTM (Deep Learning)" else model.predict(x_input)
                        
                        val = yhat[0][0] if selected_model_name == "LSTM (Deep Learning)" else yhat[0]
                        temp_input.extend([val])
                        temp_input = temp_input[1:]
                        lst_output.extend([val])
                    else:
                        x_input = last_inputs
                        if selected_model_name == "LSTM (Deep Learning)":
                            x_input = x_input.reshape((1, look_back, 1))
                        yhat = model.predict(x_input, verbose=0) if selected_model_name == "LSTM (Deep Learning)" else model.predict(x_input)
                        val = yhat[0][0] if selected_model_name == "LSTM (Deep Learning)" else yhat[0]
                        temp_input.extend([val])
                        lst_output.extend([val])

                future_prices = scaler.inverse_transform(np.array(lst_output).reshape(-1, 1))

                # --- ĐOẠN SỬA LỖI NGÀY ---
                # Lấy ngày cuối cùng từ dữ liệu huấn luyện
                last_train_date = results['last_date_in_data']
                future_dates_list = []
                curr_date = last_train_date
                
                while len(future_dates_list) < future_days:
                    curr_date += pd.Timedelta(days=1)
                    if curr_date.weekday() < 5: 
                        future_dates_list.append(curr_date)

                df_future = pd.DataFrame({'Date': future_dates_list, 'Price': future_prices[:len(future_dates_list)].flatten()})

                # Vẽ biểu đồ
                fig_future = go.Figure()
                fig_future.add_trace(go.Scatter(
                    x=results['valid_dates'].tail(60), 
                    y=results['y_test_actual'].flatten()[-60:], 
                    name='Lịch sử gần đây'
                ))
                fig_future.add_trace(go.Scatter(
                    x=df_future['Date'], 
                    y=df_future['Price'], 
                    name=f'Dự báo ({selected_model_name})', 
                    line=dict(color='red', width=2)
                ))
                fig_future.update_layout(title=f"Xu hướng giá {future_days} ngày tới (Kể từ {last_train_date.date()})", template="plotly_dark")
                st.plotly_chart(fig_future, use_container_width=True)
                
                # KPI
                final_price = df_future['Price'].iloc[-1]
                current_price = results['y_test_actual'][-1][0]
                diff = final_price - current_price
                st.metric(f"Giá dự báo ngày {future_dates_list[-1].date()}", f"{final_price:,.0f}", f"{diff:,.0f} ({(diff/current_price)*100:.2f}%)")
st.markdown("---")
st.caption("Nhóm 13 - Phân tích dữ liệu tài chính")
# chạy dashboard = python -m streamlit run dashboard.py