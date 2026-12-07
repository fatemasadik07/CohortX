import pandas as pd
from pathlib import Path
from olist_customer_comeback.paths import RAW_DATA_PATH, ML_DATA_PATH

def read_customers():
    customers_df = pd.read_csv(RAW_DATA_PATH/"olist_customers_dataset.csv")
    return customers_df

def read_orders():
    orders_df = pd.read_csv(RAW_DATA_PATH/"olist_orders_dataset.csv")
    return orders_df

def read_order_items():
    order_items_df = pd.read_csv(RAW_DATA_PATH/"olist_order_items_dataset.csv")
    return order_items_df

def read_order_payments():
    order_payments_df = pd.read_csv(RAW_DATA_PATH/"olist_order_payments_dataset.csv")
    return order_payments_df

def read_order_reviews():
    order_reviews_df = pd.read_csv(RAW_DATA_PATH/"olist_order_reviews_dataset.csv")
    return order_reviews_df 

def read_products():
    products_df = pd.read_csv(RAW_DATA_PATH/"olist_products_dataset.csv")
    return products_df

def read_category_name_translation(): 
    category_name_translation_df = pd.read_csv(RAW_DATA_PATH/"product_category_name_translation.csv")
    return category_name_translation_df

def read_geolocation():
    geolocation_df = pd.read_csv(RAW_DATA_PATH/"olist_geolocation_dataset.csv")
    return geolocation_df

def read_sellers():
    sellers_df = pd.read_csv(RAW_DATA_PATH/"olist_sellers_dataset.csv")
    return sellers_df

def read_ml_dataset():
    ml_dataset_df = pd.read_csv(ML_DATA_PATH/"ml_dataset.csv")
    return ml_dataset_df