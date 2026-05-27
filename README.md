# Retail Demand Forecasting System
**End-to-End Machine Learning Solution for Inventory Planning & Supply Chain Optimization**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Powered-orange.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Overview

This project builds a **production-ready customer demand forecasting system** using machine learning — demonstrating how retail companies forecast product demand, improve inventory planning, and deploy predictive models using Python.

The project covers the complete data science workflow:

- **Time Series Data Preparation** — Parsing dates, engineering temporal features, handling seasonality
- **Feature Engineering** — Promotional flags, discounted pricing, sell-through rate, competitor pricing signals
- **Machine Learning Modeling** — Training and evaluating models with scikit-learn, selecting XGBoost as best performer
- **Hyperparameter Optimization** — RandomizedSearchCV across 25 parameter combinations with 3-fold cross-validation
- **Business-Ready Deployment** — Streamlit web application for real-time demand prediction and inventory recommendations

**Directly applicable to:** Retail supply chain operations, inventory optimization, promotional planning, and safety stock management.

---

## 🎯 Business Problem

Retail and e-commerce companies face two critical inventory challenges:

| Challenge | Business Impact |
|-----------|----------------|
| **Stockouts** | Lost sales, poor customer experience, brand damage |
| **Overstock** | High holding costs, markdowns, reduced margins |

Accurate demand forecasting solves both by enabling data-driven replenishment decisions — ordering the right product, in the right quantity, at the right time.

**This system forecasts demand at the product-category level** across 5 retail categories and 4 regions, identifying the key drivers that cause demand to spike or drop — giving supply chain teams the intelligence they need to act proactively.

---

## 🔍 Dataset

**76,000 retail records** spanning January 2022 - January 2024

| Feature | Description |
|---------|-------------|
| Date | Transaction date |
| Store ID | Store identifier (5 stores) |
| Product ID | Product identifier (20 products) |
| Category | Electronics, Clothing, Groceries, Toys, Furniture |
| Region | North, South, East, West |
| Inventory Level | Current stock on hand |
| Units Sold | Actual units sold |
| Units Ordered | Units ordered for replenishment |
| Price | Product selling price |
| Discount | Discount percentage applied |
| Weather Condition | Sunny, Cloudy, Rainy, Snowy |
| Promotion | Active promotion flag (0/1) |
| Competitor Pricing | Competitor's price for same product |
| Seasonality | Winter, Spring, Summer, Fall |
| Epidemic | Epidemic condition flag (0/1) |
| **Demand** | **Target variable — units demanded** |

**Data Quality:** Zero missing values · Zero duplicates · Production-ready

---

## 🛠️ Feature Engineering

```python
# Time-based features extracted from date
df["Month"]   = df["Date"].dt.month       # Captures seasonality
df["Day"]     = df["Date"].dt.day
df["Weekday"] = df["Date"].dt.weekday     # Day-of-week patterns

# Business-driven features
df["Discounted_Price"]   = df["Price"] * (1 - df["Discount"] / 100)
df["Sell_Through_Rate"]  = df["Units Sold"] / df["Inventory Level"]
```

---

## 📊 Key EDA Findings

### Demand by Category
| Category | Avg Demand | Total Demand | Volatility (Std) |
|----------|-----------|--------------|-----------------|
| **Groceries** | **121.0** | 3,677,684 | 48.4 |
| Clothing | 112.6 | 1,369,456 | 41.0 |
| Electronics | 97.5 | 889,036 | 40.6 |
| Toys | 92.6 | 985,338 | 46.2 |
| Furniture | 73.6 | 1,006,590 | 32.3 |

### 🎯 Promotion Impact on Demand
| Condition | Avg Demand | Change |
|-----------|-----------|--------|
| No Promotion | 95.0 units | baseline |
| **With Promotion** | **123.3 units** | **+29.7% uplift** |

> **Business Insight:** Promotions drive a 29.7% demand surge — inventory must be pre-positioned 1-2 weeks before promotional events to avoid stockouts.

### 📅 Monthly Demand Patterns
| Month | Avg Demand | Inventory Signal |
|-------|-----------|-----------------|
| **August** | **119.8** | Peak — pre-position inventory in July |
| June | 117.3 | High — increase safety stock |
| March | 113.6 | High |
| February | 92.9 | Lowest — reduce safety stock |

### 🌍 Regional Demand (Summer Peak)
| Region | Summer Avg Demand |
|--------|------------------|
| East | 115.4 |
| South | 115.1 |
| North | 112.8 |
| West | 112.1 |

---

## 🤖 Machine Learning Pipeline

### Hyperparameter Optimization
```python
param_grid = {
    "n_estimators":     [200, 300, 500],
    "learning_rate":    [0.01, 0.05, 0.1],
    "max_depth":        [3, 4, 6, 8],
    "subsample":        [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
    "min_child_weight": [1, 3, 5]
}
# RandomizedSearchCV: 25 iterations × 3-fold CV = 75 fits
```

**Best Parameters Found:**
```python
{
  'subsample': 0.7,       'n_estimators': 200,
  'min_child_weight': 1,  'max_depth': 8,
  'learning_rate': 0.05,  'colsample_bytree': 1.0
}
```

### Model Performance
| Metric | Value | Interpretation |
|--------|-------|---------------|
| **MAE** | **26.96 units** | Average prediction error per order |
| **RMSE** | **35.53 units** | Penalizes large prediction errors |

### Feature Importance
| Rank | Feature | Importance | Business Meaning |
|------|---------|-----------|-----------------|
| 🥇 1 | **Promotion** | **57.6%** | Biggest single demand lever |
| 🥈 2 | **Category** | **27.4%** | Product type strongly drives demand |
| 🥉 3 | Price | 7.8% | Moderate price sensitivity |
| 4 | Competitor Pricing | 2.7% | Limited competitive pricing effect |
| 5 | Discount | 2.3% | Less impactful than promotion flag |
| 6 | Inventory Level | 2.3% | Weak supply-demand relationship |

---

## 📈 Visualizations

### Feature Importance: What Drives Demand?
![Feature Importance](visualizations/feature_importance.png) <img width="1643" height="1648" alt="feature_importance" src="https://github.com/user-attachments/assets/712d0ba9-c49c-4c60-944f-43ca7db1aeac" />


*Promotion is the #1 demand driver at 57.6% — far exceeding price (7.8%) and competitor pricing (2.7%)*

### Model Performance: Actual vs Predicted
![Actual vs Predicted](visualizations/actual_vs_predicted.png) <img width="2964" height="1764" alt="actual_vs_predicted" src="https://github.com/user-attachments/assets/11916b84-528a-4dee-8b0a-ca43c1df7946" />


*XGBoost captures demand trends across the full range (0–350 units)*

---

## 💡 Business Recommendations

### 1. Promotional Inventory Pre-Positioning ⭐ HIGH PRIORITY
- **Finding:** Promotions drive +29.7% demand uplift (57.6% feature importance)
- **Action:** Pre-order inventory 2 weeks before all promotional events
- **Expected Impact:** Eliminate stockouts during promotional periods

### 2. Category-Specific Safety Stock Levels
- **Finding:** Groceries (volatility=48.4) vs Furniture (volatility=32.3)
- **Action:** Tiered safety stock — higher buffers for high-volatility categories
- **Expected Impact:** 20-25% reduction in category-level stockout rate

### 3. Seasonal Reorder Point Adjustment
- **Finding:** August demand is 29% above February (lowest month)
- **Action:** Dynamic reorder points — increase in June/July, reduce in Jan/Feb
- **Expected Impact:** 15% reduction in holding costs during low-demand season

### 4. Promotion-First Strategy Over Price Cuts
- **Finding:** Promotion (57.6%) drives far more demand than price (7.8%)
- **Action:** Redirect price-cut budget toward promotional campaigns
- **Expected Impact:** Higher demand uplift per marketing dollar spent

---

## 🖥️ Streamlit Application

Production-ready demand prediction interface:

```bash
streamlit run app.py
```

**Inputs:** Price · Discount · Inventory Level · Promotion · Competitor Pricing · Category

**Output:** Predicted demand in units + inventory planning recommendation

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/Shivam9927/retail-demand-forecasting-ml.git
cd retail-demand-forecasting-ml

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add dataset
# Download demand_forecasting.csv from Kaggle
# Place in root directory

# 4. Run EDA notebook
jupyter notebook notebooks/Demand_Forecasting_EDA.ipynb

# 5. Run ML notebook
jupyter notebook notebooks/Demand_Forecasting_ML.ipynb

# 6. Launch Streamlit app
streamlit run app.py
```

---

## 📁 Project Structure

```
retail-demand-forecasting-ml/
├── README.md                            # Project documentation
├── app.py                               # Streamlit web application
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Excludes large data files
│
├── notebooks/
│   ├── Demand_Forecasting_EDA.ipynb    # EDA & feature engineering
│   └── Demand_Forecasting_ML.ipynb     # XGBoost modeling & tuning
│
├── models/
│   ├── xgb_demand_model.pkl             # Trained XGBoost model
│   └── label_encoders.pkl               # Category label encoders
│
└── visualizations/
    ├── feature_importance.png           # Top demand prediction drivers
    └── actual_vs_predicted.png          # Model performance chart
```

---

## 🔗 Methodology Transferability

This demand forecasting framework is directly applicable to:

| Application | How It Applies |
|-------------|---------------|
| **Retail Inventory Planning** | Category-level demand forecasting for replenishment |
| **Promotional Planning** | Quantify demand uplift from promotions before they run |
| **Safety Stock Optimization** | Volatility-based buffer stock sizing by category |
| **Seasonal Capacity Planning** | Pre-position inventory ahead of demand peaks |
| **Supply Chain Analytics** | End-to-end pipeline from raw data to business action |

---

## 🎓 Skills Demonstrated

✅ Time series data preparation and temporal feature engineering  
✅ XGBoost regression with RandomizedSearchCV hyperparameter optimization  
✅ Feature importance analysis for actionable business insight extraction  
✅ Model serialization (pickle) for production deployment  
✅ Streamlit application development for business user accessibility  
✅ Supply chain thinking — translating model outputs into inventory decisions  

---

## 👤 Author

**Shivam Pawar**  
MS Data Science & Analytics, California State University, Chico  


📧 [shivampawars@gmail.com](mailto:shivampawars@gmail.com)  
💼 [linkedin.com/in/shivam-pawar09](https://linkedin.com/in/shivam-pawar09/)  
🐙 [github.com/Shivam9927](https://github.com/Shivam9927)

---

## 📝 License

This project is licensed under the MIT License.

---

<div align="center">

**⭐ Star this repo if you found it helpful!**

Made with ❤️ for retail supply chain and inventory analytics

</div>
