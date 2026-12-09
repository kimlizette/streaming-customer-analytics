# Dataset

This project uses the **Streaming Service Data** dataset (5,000 customer records, 12 features) sourced from Kaggle.

## Schema

| Column | Type | Description | Missing Values |
| :--- | :--- | :--- | :---: |
| `Customer_ID` | String | Unique customer identifier (`CUST000001`–`CUST005000`) | 0 |
| `Age` | Float | Customer age in years (18–69) | 500 (10%) |
| `Gender` | Categorical | Customer gender | 0 |
| `Subscription_Length` | Integer | Tenure in months (1–59) | 0 |
| `Region` | Categorical | Geographic region (`North`, `South`, `East`, `West`) | 0 |
| `Payment_Method` | Categorical | Payment method (`Credit Card`, `Debit Card`, `PayPal`, etc.) | 0 |
| `Support_Tickets_Raised` | Integer | Number of support tickets submitted (0–9) | 0 |
| `Satisfaction_Score` | Float | Customer satisfaction rating (1–10) | 500 (10%) |
| `Discount_Offered` | Float | Discount percentage/amount offered | 0 |
| `Last_Activity` | Integer | Days since last platform activity | 0 |
| `Monthly_Spend` | Float | Monthly expenditure (**Regression target**) | 0 |
| `Churned` | Binary (`0`/`1`) | Whether the customer churned (**Classification target**) | 0 |

## Usage

Place `streaming.csv` inside this `data/` directory before running [`notebooks/streaming_customer_analytics.ipynb`](../notebooks/streaming_customer_analytics.ipynb).
