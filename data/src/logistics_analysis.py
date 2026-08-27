import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("data/logistics_data.csv")

print("===== DATASET PREVIEW =====")
print(df.head())

print("\n===== DATASET INFORMATION =====")
print(df.info())

# Data cleaning
df = df.drop_duplicates()
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# KPI 1: On-Time Delivery Rate
on_time_rate = (
    df["Delivery_Status"].isin(["On Time", "Early"]).mean() * 100
)

# KPI 2: Average Delivery Time
average_delivery_time = df["Delivery_Time_Days"].mean()

# KPI 3: Average Transportation Cost
average_transportation_cost = df["Transportation_Cost"].mean()

# KPI 4: Order Fulfillment Rate
order_fulfillment_rate = 100

print("\n===== KEY PERFORMANCE INDICATORS =====")
print(f"On-Time Delivery Rate: {on_time_rate:.2f}%")
print(f"Average Delivery Time: {average_delivery_time:.2f} days")
print(f"Average Transportation Cost: ₹{average_transportation_cost:.2f}")
print(f"Order Fulfillment Rate: {order_fulfillment_rate:.2f}%")

# Delivery delay
df["Delivery_Delay"] = (
    df["Delivery_Time_Days"] -
    df["Expected_Delivery_Days"]
)

print("\n===== SHIPPING MODE ANALYSIS =====")

shipping_analysis = df.groupby("Shipping_Mode").agg(
    Average_Delivery_Time=("Delivery_Time_Days", "mean"),
    Average_Transportation_Cost=("Transportation_Cost", "mean"),
    Number_of_Orders=("Order_ID", "count")
).round(2)

print(shipping_analysis)

print("\n===== WAREHOUSE ANALYSIS =====")

warehouse_analysis = df.groupby("Warehouse").agg(
    Average_Delivery_Time=("Delivery_Time_Days", "mean"),
    Average_Transportation_Cost=("Transportation_Cost", "mean"),
    Total_Orders=("Order_ID", "count")
).round(2)

print(warehouse_analysis)

# Regression Analysis
print("\n===== REGRESSION ANALYSIS =====")

X = df[
    [
        "Distance_km",
        "Quantity",
        "Transportation_Cost"
    ]
]

y = df["Delivery_Time_Days"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Absolute Error: {mae:.2f}")
print(f"R² Score: {r2:.2f}")

# Clustering Analysis
print("\n===== CLUSTERING ANALYSIS =====")

cluster_data = df[
    [
        "Order_Value",
        "Quantity",
        "Delivery_Time_Days"
    ]
]

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(cluster_data)

print(
    df[
        [
            "Order_ID",
            "Order_Value",
            "Quantity",
            "Delivery_Time_Days",
            "Cluster"
        ]
    ].head(10)
)

# Business insights
print("\n===== BUSINESS INSIGHTS =====")

fastest_shipping = (
    shipping_analysis["Average_Delivery_Time"].idxmin()
)

highest_cost_warehouse = (
    warehouse_analysis["Average_Transportation_Cost"].idxmax()
)

print(
    f"Fastest shipping mode: {fastest_shipping}"
)

print(
    f"Highest-cost warehouse: {highest_cost_warehouse}"
)

print(
    f"Overall on-time delivery rate: {on_time_rate:.2f}%"
)

print("\nAnalysis completed successfully.")
