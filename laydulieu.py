import yfinance as yf
import pandas as pd
import os
from datetime import datetime

# ==========================================
# CẤU HÌNH & HÀM HỖ TRỢ
# ==========================================
TICKERS_CONFIG = {
    'VCB': 'Ngan hang', 'TCB': 'Ngan hang', 'STB': 'Ngan hang',
    'VHM': 'Bat dong san', 'DIG': 'Bat dong san', 'DXG': 'Bat dong san',
    'HPG': 'Thep', 'HSG': 'Thep', 'NKG': 'Thep',
    'SSI': 'Chung khoan', 'VND': 'Chung khoan', 'HCM': 'Chung khoan',
    'MWG': 'Ban le', 'FRT': 'Ban le', 'PNJ': 'Ban le',
    'FPT': 'Cong nghe', 'CMG': 'Cong nghe', 'ELC': 'Cong nghe'
}

DATA_FOLDER = 'dulieugoc'
if not os.path.exists(DATA_FOLDER): os.makedirs(DATA_FOLDER)

def get_yahoo_ticker(ticker):
    return f"{ticker}.VN"
# -------------------------------

# ==========================================
# 1. TẢI DỮ LIỆU LỊCH SỬ
# ==========================================
print("\n--- 1. ĐANG TẢI DỮ LIỆU LỊCH SỬ ---")
all_history = []

for ticker, sector in TICKERS_CONFIG.items():
    symbol = get_yahoo_ticker(ticker)
    print(f"Đang tải: {ticker}...", end=" ")
    
    try:
        # Tải dữ liệu
        df = yf.download(symbol, start="2020-01-01", progress=False, auto_adjust=True)
        
        # Xử lý lỗi MultiIndex của yfinance mới
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        if not df.empty:
            df = df.reset_index()
            
            # Chuẩn hóa tên cột
            df.columns = [str(c).capitalize() for c in df.columns]
            
            # Chuẩn hóa ngày tháng (YYYY-MM-DD) để không bị lỗi 00:00:00
            df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
            
            df['Ticker'] = ticker
            df['Sector'] = sector
            
            # Lọc cột an toàn
            cols = ['Date', 'Ticker', 'Sector', 'Open', 'High', 'Low', 'Close', 'Volume']
            valid_cols = [c for c in cols if c in df.columns]
            df = df[valid_cols]
            
            all_history.append(df)
            print(f"OK ({len(df)} dòng)")
        else:
            print("Rỗng")
            
    except Exception as e:
        print(f"Lỗi: {e}")

if all_history:
    final_df = pd.concat(all_history, ignore_index=True)
    path = os.path.join(DATA_FOLDER, 'historical_data.csv')
    final_df.to_csv(path, index=False)
    print(f"\n Đã lưu dữ liệu lịch sử: {path}")

# ==========================================
# 2. TẢI CHỈ SỐ TÀI CHÍNH
# ==========================================
print("\n--- 2. ĐANG TẢI CHỈ SỐ TÀI CHÍNH ---")
financial_list = []

for ticker, sector in TICKERS_CONFIG.items():
    symbol = get_yahoo_ticker(ticker) 
    # print(f"Lấy info: {ticker}...", end="\r")
    
    try:
        stock = yf.Ticker(symbol)
        info = stock.info
        
        data = {
            'Ticker': ticker,
            'Sector': sector,
            'Market_Cap': info.get('marketCap', 0),
            'PE_Ratio': info.get('trailingPE', 0),
            'PB_Ratio': info.get('priceToBook', 0),
            'EPS': info.get('trailingEps', 0),
            'ROE': info.get('returnOnEquity', 0),
            'Revenue': info.get('totalRevenue', 0),
            'Profit_Margin': info.get('profitMargins', 0),
            'Last_Updated': datetime.now().strftime("%Y-%m-%d")
        }
        financial_list.append(data)
    except:
        # Nếu lỗi mạng thì tạo dữ liệu rỗng để không crash
        pass

if financial_list:
    fin_df = pd.DataFrame(financial_list)
    path_fin = os.path.join(DATA_FOLDER, 'financial_info.csv')
    fin_df.to_csv(path_fin, index=False)
    print(f" Đã lưu chỉ số tài chính: {path_fin}")

print("\n=== HOÀN TẤT THU THẬP DỮ LIỆU ===")