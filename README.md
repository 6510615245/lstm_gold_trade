# Gold Trading LSTM Backtest Project

โปรเจกต์นี้เป็นการสร้างและทดสอบระบบจำลองการเทรดทองคำด้วยโมเดล LSTM (Long Short-Term Memory) โดยใช้ข้อมูล Time Series ของราคาทองคำย้อนหลัง และทำ Backtest แบบแยกข้อมูล Train / Validation / Test ตามหลัก Data Science เพื่อป้องกัน Data Leakage และป้องกันไม่ให้โมเดลเห็นข้อมูลอนาคตล่วงหน้า

---

# Project Structure

```text
lstm_gold_trade/
│
├── data/
│   ├── 2026.csv
│   └── thai_gold_price2022-2025.csv
│
├── models/
│   ├── scaler.pkl
│   ├── thai_gold_lstm.h5
│   └── thai_gold_lstm.keras
│
├── output/
│   ├── backtest_summary.csv
│   ├── backtest_summary.xlsx
│   ├── closed_trades_with_metrics.csv
│   ├── portfolio_history.csv
│   ├── prediction_2026_jan_apr.csv
│   ├── prepared_gold_data.csv
│   ├── signals_2026_jan_apr.csv
│   └── trade_log.csv
│
└── src/
    ├── backtest_engine.py
    ├── calculate_metrics.py
    ├── generate_signal.py
    ├── model_predict.py
    └── prepare_data.py
```

---

# Dataset Split

ข้อมูลถูกแบ่งตามลำดับเวลา (Time-Based Split)

```text
Train       : Before 2025
Validation  : 2025
Test        : February – April 2026
```

เหตุผลที่ไม่ใช้การสุ่มแบ่งข้อมูล เพราะข้อมูลราคาทองคำเป็น Time Series หากสุ่มแบ่งอาจเกิด Data Leakage ได้ เนื่องจากข้อมูลอนาคตอาจหลุดเข้าไปอยู่ในชุด Train

---

# Workflow ของระบบ

```text
ข้อมูลราคาทองดิบ
        ↓
prepare_data.py
        ↓
สร้าง Feature และเตรียมข้อมูล
        ↓
prepared_gold_data.csv
        ↓
model_predict.py
        ↓
โหลด LSTM Model และ Scaler
        ↓
ทำนายราคาทองช่วง Jan-Apr 2026
        ↓
prediction_2026_jan_apr.csv
        ↓
generate_signal.py
        ↓
แปลงผลทำนายเป็น BUY / SELL / HOLD
        ↓
signals_2026_jan_apr.csv
        ↓
backtest_engine.py
        ↓
จำลองการซื้อขายด้วยทุน 1,500 บาท
        ↓
trade_log.csv + portfolio_history.csv
        ↓
calculate_metrics.py
        ↓
คำนวณผลลัพธ์รายเดือนและผลรวม
        ↓
backtest_summary.csv / backtest_summary.xlsx
```

---

# 1. prepare_dataset.py

prepare_data.py

ไฟล์นี้มีหน้าที่เตรียมข้อมูลก่อนนำเข้าโมเดล

หน้าที่หลักคือ

- โหลดข้อมูลราคาทองจาก CSV
- แปลงวันที่ให้เป็น datetime
- แปลงปี พ.ศ. เป็น ค.ศ.
- แปลงตัวเลขที่อยู่ในรูป string ให้เป็น float
- เรียงข้อมูลตามเวลา
- สร้าง Technical Features
- สร้าง Holiday Features
- ลบข้อมูลที่เป็นค่าว่าง
- บันทึกผลลัพธ์เป็น prepared_gold_data.csv

Feature ที่สร้างในไฟล์นี้ ได้แก่ Sell, Gold_spot, THB, RSI, EMA_10, EMA_20, MACD, MACD_signal, BB_upper, BB_lower, is_songkran, is_newyear, และ is_cny

---

# 2. model_predict.py

ไฟล์นี้มีหน้าที่โหลดโมเดล LSTM และใช้โมเดลทำนายราคาทองในช่วง Jan-Apr 2026

## Sequence Length

```python
WINDOW_SIZE = 48
```

โมเดลจะใช้ข้อมูลย้อนหลัง 48 timestep เพื่อทำนายราคาขายทอง (`Sell`) ใน timestep ถัดไป

---

# 3. backtest_engine.py

การจำลองการซื้อขาย ระบบเริ่มต้นด้วยเงินสด 1,500 บาท และเริ่มต้นโดยยังไม่มีทอง

# 4. calculate_metrics.py

ไฟล์นี้ใช้คำนวณ Parameter และ Metrics หลัง Backtest เสร็จ

---

# Important Notes About Metrics

## Trade Return (%)

Trade Return เป็น metric หลักที่เหมาะกับระบบนี้มากที่สุด เพราะระบบเป็น Short-Term / Intraday Trading

สูตร:

```text
Trade Return =
(Sell Price - Buy Price) / Buy Price × 100
```

---

## Annualized Trade (%)

Annualized Trade ใช้เพื่อเปรียบเทียบเชิงทฤษฎีของดีลเท่านั้น

เนื่องจากระบบถือสถานะสั้นมาก (ไม่กี่ชั่วโมงหรือไม่กี่วัน) การ annualize ผลตอบแทนไปเป็นรายปีอาจทำให้ตัวเลขสูงมากผิดปกติ

ดังนั้น:

```text
Annualized Trade
ไม่ได้หมายถึงผลตอบแทนจริงที่คาดว่าจะเกิดขึ้นทั้งปี
```

---

## True XIRR (%)

True XIRR ใช้หลักการ Cash Flow ตามเวลา

แต่ในระบบนี้ไม่มีการเติมหรือถอนเงินระหว่างเดือน ทำให้ XIRR จะใกล้เคียงกับ Portfolio Return

---

## Estimated XIRR (%)

Estimated XIRR เป็นการ annualize ผลตอบแทนของทั้งเดือน

จึงอาจได้ค่าค่อนข้างสูง หากเดือนนั้นมีกำไรสูง

---

## Sharpe Ratio

Sharpe Ratio ถูกคำนวณจาก Daily Portfolio Return แบบ Conservative และไม่ได้ annualize เพื่อหลีกเลี่ยงค่าที่สูงเกินจริงจากข้อมูลช่วงสั้น

---

# วิธีรันโปรเจกต์

## 1. Activate Virtual Environment

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

---

## 2. Install Requirements

```powershell
pip install -r requirements.txt
```

---

## 3. Prepare Dataset

```powershell
python src\prepare_dataset.py
```

---

## 4. Run Model

```powershell
python src\model_predict.py
```

```powershell
python src\generate_signal.py
```

---

## 5. Run Backtest

```powershell
python src\backtest_engine.py
```

---

## 6. Run Calculate Metrics

```powershell
python src\calculate_metrics.py
```

---

# Output Files

```text
output/prepared_gold_data.csv
output/prediction_2026_jan_apr.csv
output/signals_2026_jan_apr.csv
output/trade_log.csv
output/portfolio_history.csv
output/closed_trades_with_metrics.csv
output/backtest_summary.csv
output/backtest_summary.xlsx
```

---

## สิ่งที่ควรดูหลังรัน Backtest

- trade_log.csv
- portfolio_history.csv
- backtest_summary.csv

---

## ผล Backtest

![JAN 2026](\output\backtest\jan_2026.png)
![FEB 2026](\output\backtest\feb_2026.png)
![MAR 2026](\output\backtest\mar_2026.png)
![APR 2026](\output\backtest\apr_2026.png)
![ALL 2026](\output\backtest\all_2026.png)
---
