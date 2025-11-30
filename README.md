# Neural Networks for E-Commerce Sales Forecasting (Week 5)

## 1. Project Overview

This project implements a **neural-network–based regression model** to forecast **short-horizon e-commerce sales** using tabular, time-indexed data.  

You act as a data scientist at **Zenith Electronics**, building a model that predicts **next-day sales** to support:

- Inventory planning  
- Marketing and promo scheduling  
- Operational decision-making  

The core workflow:

1. Load raw transaction-level sales data  
2. Aggregate to **daily sales**  
3. Engineer **calendar, lag, and rolling** features  
4. Build a **time-aware train/validation/test** split  
5. Train and tune an **MLPRegressor** (neural network)  
6. Compare against **naïve** and **linear (Ridge)** baselines  
7. Evaluate with MAE, RMSE, R², and MAPE, and visualize predictions and residuals  

---

## 2. Dataset

**Source**  
Public Kaggle dataset: *Sales Forecasting* (Superstore Sales) by Rohit Sahoo.

> URL (copy into browser):  
> `https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting`

The dataset contains transactional order-level data similar to a “Superstore” e-commerce business, with fields such as:

- `Order Date` – date the order was placed  
- `Sales` – monetary value of each order  
- Additional dimensions (e.g., segment, category, region)

**Local file assumption**

After downloading and unzipping the dataset, place the main orders CSV as:

```text
data/raw/superstore_sales.csv
