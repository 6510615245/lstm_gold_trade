import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import matplotlib.pyplot as plt

# =========================
# 1. โหลด model + scaler
# =========================
model = load_model('thai_gold_lstm.keras')
scaler = joblib.load('scaler.pkl')

# =========================
# 2. โหลดข้อมูล
# =========================
df = pd.read_csv('2026.csv')

df['datetime'] = pd.to_datetime(
    df['Date'].str.replace(r'(\d{4})', lambda x: str(int(x.group(0)) - 543), regex=True)
    + ' ' + df['Time'],
    dayfirst=True,
    errors='coerce'
)

df = df.dropna(subset=['datetime'])
df = df.set_index('datetime')

# แปลงตัวเลข
cols = ['Buy','Sell','Gold_spot','THB','Change']
for col in cols:
    df[col] = df[col].astype(str).str.replace(',', '')
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna().sort_index()

# =========================
# 🔥 filter มกราคม 2026
# =========================
df = df[(df.index.year == 2026) & (df.index.month == 1)]

# =========================
# 3. resample
# =========================
df = df.resample('2T').ffill()
df = df[['Buy','Sell','Gold_spot','THB','Change']]

# =========================
# 4. indicators
# =========================
price = df['Sell']

delta = price.diff()
gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / loss
df['RSI'] = 100 - (100 / (1 + rs))

df['EMA_10'] = price.ewm(span=10).mean()
df['EMA_20'] = price.ewm(span=20).mean()

ema12 = price.ewm(span=12).mean()
ema26 = price.ewm(span=26).mean()
df['MACD'] = ema12 - ema26
df['MACD_signal'] = df['MACD'].ewm(span=9).mean()

mean = price.rolling(20).mean()
std = price.rolling(20).std()
df['BB_upper'] = mean + 2*std
df['BB_lower'] = mean - 2*std

# =========================
# 5. seasonality
# =========================
df['is_songkran'] = df.index.strftime('%m-%d').isin(['04-13','04-14','04-15']).astype(int)
df['is_newyear'] = df.index.strftime('%m-%d').isin(['01-01']).astype(int)
df['is_cny'] = df.index.month.isin([1,2]).astype(int)

# =========================
# 6. features
# =========================
features = [
    'Sell','Gold_spot','THB',
    'RSI','EMA_10','EMA_20',
    'MACD','MACD_signal',
    'BB_upper','BB_lower',
    'is_songkran','is_newyear','is_cny'
]

df = df[features].dropna()

# ❗ ใช้ transform เท่านั้น
scaled = scaler.transform(df)

# =========================
# 7. sequence
# =========================
window_size = 48

X = []
for i in range(len(scaled) - window_size):
    X.append(scaled[i:i+window_size])

X = np.array(X)

# =========================
# 8. predict
# =========================
pred = model.predict(X)

def inverse_scale(y_scaled):
    dummy = np.zeros((len(y_scaled), len(features)))
    dummy[:, 0] = y_scaled.flatten()
    return scaler.inverse_transform(dummy)[:, 0]

pred_real = inverse_scale(pred)
y_real = df['Sell'].values[window_size:]

# =========================
# 9. signal (สำคัญ)
# =========================
signal = []

for i in range(1, len(pred_real)):
    if pred_real[i] < pred_real[i-1]:
        signal.append('BUY')
    elif pred_real[i] > pred_real[i-1]:
        signal.append('SELL')
    else:
        signal.append('HOLD')

# =========================
# 10. backtest
# =========================
money = 1500
gold = 0
buy_amount = 1000

history = []
buy_points = []
sell_points = []

for i in range(len(signal)):
    price = y_real[i]

    if signal[i] == 'BUY' and money >= buy_amount:
        gold += buy_amount / price
        money -= buy_amount
        buy_points.append((i, price))

    elif signal[i] == 'SELL' and gold > 0:
        money += gold * price
        gold = 0
        sell_points.append((i, price))

    total = money + (gold * price)
    history.append(total)

history = np.array(history)

# =========================
# 11. result
# =========================
print("💰 เงินเริ่มต้น: 1500")
print("💰 เงินสุดท้าย:", round(history[-1], 2))
print("📈 กำไร:", round(history[-1] - 1500, 2))

# =========================
# 12. plot
# =========================
plt.figure(figsize=(15,6))

plt.plot(y_real, label='Price', alpha=0.7)

if buy_points:
    bx, by = zip(*buy_points)
    plt.scatter(bx, by, marker='^', label='BUY')

if sell_points:
    sx, sy = zip(*sell_points)
    plt.scatter(sx, sy, marker='v', label='SELL')

plt.legend()
plt.title('Backtest Jan 2026')
plt.grid(alpha=0.3)
plt.show()