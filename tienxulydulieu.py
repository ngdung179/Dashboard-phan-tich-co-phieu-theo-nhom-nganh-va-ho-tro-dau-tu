import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
# Tự động nhận diện thư mục đầu vào 
INPUT_FOLDER = 'dulieugoc'
if not os.path.exists(INPUT_FOLDER):
        print("LỖI: Không tìm thấy thư mục dữ liệu gốc (dulieugoc/dulieutho). Hãy chạy laydulieu.py trước.")
        exit()

OUTPUT_FOLDER = 'dulieusauxuly'
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# ==========================================
# HÀM TÍNH TOÁN RSI
# ==========================================
def calculate_rsi(series, window=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

# ==========================================
# 1. XỬ LÝ DỮ LIỆU LỊCH SỬ 
# ==========================================
def process_historical_data():
    print("\n" + "="*50)
    print(f"BẮT ĐẦU XỬ LÝ DỮ LIỆU TỪ: {INPUT_FOLDER}")
    print("="*50)
    
    input_path = os.path.join(INPUT_FOLDER, 'historical_data.csv')
    
    if not os.path.exists(input_path):
        print(f"Không tìm thấy file: {input_path}")
        return

    # 1. Đọc dữ liệu
    try:
        df = pd.read_csv(input_path)
        print(f"Đọc file thô thành công. Tổng dòng: {len(df)}")
    except Exception as e:
        print(f"Lỗi đọc file CSV: {e}")
        return

    # 2. Xử lý dữ liệu cơ bản & NGÀY THÁNG (QUAN TRỌNG)
    df = df.dropna(subset=['Ticker'])
    
    # --- SỬA LỖI NGÀY THÁNG TẠI ĐÂY ---
    # format='mixed': Tự động nhận diện nhiều kiểu ngày khác nhau
    # utc=True: Chuẩn hóa múi giờ để tránh lỗi so sánh
    # .dt.tz_localize(None): Loại bỏ thông tin múi giờ để về dạng ngày thuần túy
    # .dt.normalize(): Loại bỏ giờ phút giây (00:00:00)
    try:
        df['Date'] = pd.to_datetime(df['Date'], format='mixed', utc=True).dt.tz_localize(None).dt.normalize()
    except Exception as e:
        print(f"Lỗi xử lý ngày tháng: {e}")
        return
    # -----------------------------------
    
    # Ép kiểu số
    cols_to_numeric = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in cols_to_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Lọc bỏ dòng không có giá hoặc ngày
    df = df.dropna(subset=['Close', 'Date'])
    
    # Điền 0 cho Volume nếu thiếu (thay vì xóa)
    if 'Volume' in df.columns:
        df['Volume'] = df['Volume'].fillna(0)
    
    rows_before_outlier = len(df)

    # ==============================================================================
    # 2.5. XỬ LÝ DỮ LIỆU NGOẠI LAI (OUTLIER)
    # ==============================================================================
    print("Đang quét và xử lý dữ liệu ngoại lai...")

    # A. Xử lý Lỗi Logic (Hard Constraints)
    # Giá Thấp nhất không thể cao hơn Giá Cao nhất
    df = df[df['Low'] <= df['High']]
    
    # Giá và Volume không được âm hoặc bằng 0 (Trừ Volume có thể bằng 0)
    df = df[(df['Open'] > 0) & (df['High'] > 0) & (df['Low'] > 0) & (df['Close'] > 0) & (df['Volume'] >= 0)]

    # B. Xử lý Lỗi Biến động Sốc (Statistical Outliers)
    # Sắp xếp trước khi tính toán
    df = df.sort_values(by=['Ticker', 'Date'])
    
    # Tính biến động giá
    temp_pct_change = df.groupby('Ticker')['Close'].pct_change()

    # Quy tắc: Loại bỏ các ngày có biến động > 100% hoặc < -90% trong 1 phiên (Lỗi dữ liệu)
    mask_shock = (temp_pct_change > 1.0) | (temp_pct_change < -0.9)
    
    if mask_shock.sum() > 0:
        print(f"   Phát hiện {mask_shock.sum()} dòng biến động giá vô lý (Lỗi dữ liệu). Đang loại bỏ...")
        df = df[~mask_shock]

    rows_after_outlier = len(df)
    print(f"   -> Đã lọc bỏ {rows_before_outlier - rows_after_outlier} dòng dữ liệu lỗi/ngoại lai.")
    # ==============================================================================

    # Sắp xếp lại sau khi lọc
    df = df.sort_values(by=['Ticker', 'Date']).reset_index(drop=True)

    # 4. Feature Engineering (Chỉ báo kỹ thuật)
    print("Đang tính toán MA20, MA50, RSI...")
    pd.options.mode.chained_assignment = None 
    
    try:
        df['MA20'] = df.groupby('Ticker')['Close'].transform(lambda x: x.rolling(window=20).mean()).fillna(method='bfill')
        df['MA50'] = df.groupby('Ticker')['Close'].transform(lambda x: x.rolling(window=50).mean()).fillna(method='bfill')
        df['Daily_Return'] = df.groupby('Ticker')['Close'].pct_change().fillna(0)
        df['RSI_14'] = df.groupby('Ticker')['Close'].transform(lambda x: calculate_rsi(x, window=14)).fillna(50)
    except Exception as e:
        print(f"Lỗi khi tính chỉ báo: {e}")

    # 5. Scaling & Encoding (Chuẩn hóa cho AI)

    # --- BỔ SUNG: XỬ LÝ TÍNH MÙA VỤ (SEASONALITY) ---
    print("  Trích xuất đặc trưng thời gian (Mùa vụ)...")
    
    # 1. Ngày trong tuần (0=Thứ 2, 4=Thứ 6): Bắt quy luật giao dịch trong tuần
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    
    # 2. Tháng trong năm (1-12): Bắt quy luật báo cáo tài chính/mùa đại hội cổ đông
    df['Month'] = df['Date'].dt.month
    
    # 3. Quý trong năm (1-4): Bắt quy luật chốt NAV quý
    df['Quarter'] = df['Date'].dt.quarter
    
    # 4. Có phải cuối tháng không? (Thường chốt lời cuối tháng)
    df['Is_Month_End'] = df['Date'].dt.is_month_end.astype(int)

    print("Chuẩn hóa dữ liệu (Scaling)...")
    le = LabelEncoder()
    df['Ticker_Encoded'] = le.fit_transform(df['Ticker'])

    if len(df) > 0:
        scaler = MinMaxScaler()
        df['Close_Scaled'] = scaler.fit_transform(df[['Close']])
        if 'Volume' in df.columns:
            df['Volume_Scaled'] = scaler.fit_transform(df[['Volume']])
    
    # 6. Lưu file kết quả
    output_path = os.path.join(OUTPUT_FOLDER, 'historical_data_clean.csv')
    
    # Sắp xếp cột cho đẹp: Date, Ticker, Sector lên đầu
    cols_order = ['Date', 'Ticker', 'Sector'] + [c for c in df.columns if c not in ['Date', 'Ticker', 'Sector']]
    # Chỉ lấy các cột thực sự có trong df
    cols_order = [c for c in cols_order if c in df.columns]
    df = df[cols_order]
    
    df.to_csv(output_path, index=False, float_format='%.3f')
    
    print("\n" + "="*50)
    print("HOÀN TẤT XỬ LÝ LỊCH SỬ")
    print(f"File sạch đã lưu tại: {output_path}")
    print(f"Tổng số dòng sạch: {len(df)}")
    if not df.empty:
        print(f"Dữ liệu từ {df['Date'].min().date()} đến {df['Date'].max().date()}")

# ==========================================
# 2. XỬ LÝ DỮ LIỆU TÀI CHÍNH
# ==========================================
def process_financial_data():
    print("\n" + "="*50)
    print("BẮT ĐẦU XỬ LÝ DỮ LIỆU TÀI CHÍNH")
    print("="*50)
    
    input_path = os.path.join(INPUT_FOLDER, 'financial_info.csv')
    
    if not os.path.exists(input_path):
        print(f"Không tìm thấy file: {input_path}")
        return

    try:
        df = pd.read_csv(input_path)
        
        # 1. Xử lý ngoại lai cho chỉ số tài chính
        if 'PE_Ratio' in df.columns:
            # Winsorizing: Kẹp giá trị P/E quá cao về 500
            df.loc[df['PE_Ratio'] > 500, 'PE_Ratio'] = 500

        # Điền giá trị thiếu bằng 0
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = df[col].fillna(0)
            
        # Tính Market Cap Tỷ đồng nếu chưa có
        if 'Market_Cap' in df.columns and 'Market_Cap_Billion' not in df.columns:
            df['Market_Cap_Billion'] = df['Market_Cap'] / 1_000_000_000
            
        output_path = os.path.join(OUTPUT_FOLDER, 'financial_info_clean.csv')
        df.to_csv(output_path, index=False, float_format='%.3f')
        print(f"Đã lưu file tài chính sạch: {output_path}")
        
    except Exception as e:
        print(f"Lỗi xử lý tài chính: {e}")

# ==========================================
# CHẠY CHƯƠNG TRÌNH
# ==========================================
if __name__ == "__main__":
    process_historical_data()
    process_financial_data()
    print("\nXONG")