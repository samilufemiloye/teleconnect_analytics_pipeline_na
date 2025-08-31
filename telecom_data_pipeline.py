# Teleconnect Data pipeline

import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from dotenv import load_dotenv
import psycopg2
import os
from urllib.parse import quote_plus
import logging
from typing import Dict, Any, Tuple

# This will save log output to a file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='pipeline.log',  
    filemode='w' 
)

logger = logging.getLogger("MyPipelineLogger")


def extract_data(file_path: str) -> pd.DataFrame:

    logger.info("Starting data extraction...")
    
    # Define proper data types for key columns
    dtype_dict = {
        'phone_number': 'str',
        'customer_id': 'str',
        'tower_id': 'str',
        'call_id': 'str'
    }
    
    try:
        df = pd.read_csv(file_path, dtype=dtype_dict)
        logger.info(f"Data extracted successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Error extracting data: {str(e)}")
        raise


def assess_data_quality(df: pd.DataFrame) -> Dict[str, Any]:

    logger.info("Starting data quality assessment...")
    
    assessment = {
        'shape': df.shape,
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': df.duplicated().sum(),
        'negative_durations': len(df[df['call_duration_seconds'] < 0]),
        'phone_lengths': df['phone_number'].str.len().value_counts().to_dict(),
        'data_types': df.dtypes.to_dict()
    }
    
    # Check value consistency
    assessment['network_type_values'] = df['network_type'].value_counts().to_dict()
    assessment['call_type_values'] = df['call_type'].value_counts().to_dict()
    assessment['call_success_values'] = df['call_success'].value_counts().to_dict()
    assessment['roaming_values'] = df['roaming'].value_counts().to_dict()
    
    logger.info("Data quality assessment completed.")
    logger.info(f"Missing values found: {sum(assessment['missing_values'].values())}")
    logger.info(f"Duplicates found: {assessment['duplicates']}")
    
    return assessment


def clean_and_transform_data(df: pd.DataFrame) -> pd.DataFrame:

    logger.info("Starting data cleaning and transformation...")
    
    # Create a copy for cleaning
    df_clean = df.copy()
    
    # Handle missing values for critical columns
    initial_rows = len(df_clean)
    df_clean = df_clean.dropna(subset=['customer_id', 'phone_number'])
    logger.info(f"Dropped {initial_rows - len(df_clean)} rows with missing critical data")
    
    # Fill missing values
    fill_values = {
        'call_duration_seconds': 0,
        'data_usage_mb': 0,
        'signal_strength_dbm': df_clean['signal_strength_dbm'].median(),
        'tower_id': 'UNKNOWN'
    }
    df_clean = df_clean.fillna(value=fill_values)
    
    # Remove duplicates
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    logger.info(f"Removed {initial_rows - len(df_clean)} duplicate rows")
    
    # Handle negative call durations
    df_clean.loc[df_clean['call_duration_seconds'] < 0, 'call_duration_seconds'] = 0
    
    # Standardize text formats
    df_clean['call_type'] = df_clean['call_type'].str.lower().str.title()
    df_clean['network_type'] = df_clean['network_type'].str.upper()
    
    # Standardize boolean columns
    def standardize_boolean(value):
        if pd.isna(value):
            return None
        value_str = str(value).lower()
        if value_str in ['yes', 'true', '1', 'y']:
            return True
        elif value_str in ['no', 'false', '0', 'n']:
            return False
        else:
            return None
    
    df_clean['call_success'] = df_clean['call_success'].apply(standardize_boolean)
    df_clean['roaming'] = df_clean['roaming'].apply(standardize_boolean)
    
    # Convert timestamp
    df_clean['call_timestamp'] = pd.to_datetime(df_clean['call_timestamp'])
    
    logger.info("Data cleaning and transformation completed.")
    return df_clean


def validate_data(df: pd.DataFrame) -> pd.DataFrame:

    logger.info("Starting data validation...")
    
    # Validate signal strength (should be between -120 and -30 dBm)
    def validate_signal_strength(signal):
        if pd.isna(signal):
            return None
        return -120 <= signal <= -30
    
    df['signal_valid'] = df['signal_strength_dbm'].apply(validate_signal_strength)
    
    invalid_signals = len(df[df['signal_valid'] == False])
    logger.info(f"Found {invalid_signals} records with invalid signal strength")
    
    logger.info("Data validation completed.")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:

    logger.info("Starting feature engineering...")
    
    # Time-based features
    df['call_hour'] = df['call_timestamp'].dt.hour
    df['day_of_week'] = df['call_timestamp'].dt.day_name()
    df['call_month'] = df['call_timestamp'].dt.month
    
    # Signal quality categorization
    def categorize_signal_strength(signal):
        if pd.isna(signal):
            return 'Unknown'
        elif signal >= -50:
            return 'Excellent'
        elif signal >= -75:
            return 'Good'
        elif signal >= -90:
            return 'Fair'
        else:
            return 'Poor'
    
    df['signal_quality'] = df['signal_strength_dbm'].apply(categorize_signal_strength)
    
    # High value customer indicator (top 20% by revenue)
    df['high_value_customer'] = df['revenue_naira'] > df['revenue_naira'].quantile(0.8)
    
    logger.info("Feature engineering completed.")
    return df


def load_data_to_database(df: pd.DataFrame, table_name: str = 'call_detail_records') -> bool:
 
    logger.info("Starting data loading to database...")
    
    try:
        # Load environment variables
        load_dotenv()
        
        DB_HOST = os.getenv('DB_HOST')
        DB_PORT = os.getenv('DB_PORT')
        DB_NAME = os.getenv('DB_NAME')
        DB_USER = os.getenv('DB_USER')
        DB_PASSWORD = os.getenv('DB_PASSWORD')
        
        # Create connection string
        db_url = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        engine = create_engine(db_url)
        
        # Load data to database
        df.to_sql(table_name, engine, if_exists='replace', index=False)
        
        logger.info(f"Data loaded successfully into PostgreSQL table '{table_name}'.")
        return True
        
    except Exception as e:
        logger.error(f"Error loading data to database: {str(e)}")
        return False


def run_pipeline(file_path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:

    logger.info("Starting complete data pipeline execution...")
    
    try:
        # Step 1: Data Extraction
        df_raw = extract_data(file_path)
        
        # Step 2: Data Quality Assessment
        quality_assessment = assess_data_quality(df_raw)
        
        # Step 3: Data Cleaning and Transformation
        df_clean = clean_and_transform_data(df_raw)
        
        # Step 4: Data Validation
        df_validated = validate_data(df_clean)
        
        # Step 5: Feature Engineering
        df_processed = engineer_features(df_validated)
        
        # Step 6: Data Loading
        load_success = load_data_to_database(df_processed)
                
        logger.info("Pipeline execution completed successfully!")
        
        return df_processed
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        raise


if __name__ == "__main__":
    FILE_PATH = r'C:\Users\user\Desktop\10alytics\Teleconnect\teleconnect_analytics_pipeline_na\data\teleconnect_cdr_data.csv'
    
    try:
        processed_data = run_pipeline(FILE_PATH)
        
    except Exception as e:
        logger.error(f"Failed to execute pipeline: {str(e)}")
