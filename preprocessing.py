# prepocessing.py
import pandas as pd
import numpy as np
import redis
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sklearn.model_selection import train_test_split
import time

# Database connection
DB_URL = "mysql+pymysql://animesh:animesh123@localhost:3306/student_depression_db"
engine = create_engine(DB_URL)

# Redis connection
redis_conn = redis.Redis(host="127.0.0.1", port=6379)

def print_section_header(title):
    """Print a formatted major section header"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print("\n" + "="*80)
    print(f"[{timestamp}] ## {title.upper()} ##")
    print("="*80)

def print_subsection_header(title):
    """Print a formatted subsection header"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print("\n" + "-"*60)
    print(f"[{timestamp}] -- {title} --")
    print("-"*60)

def print_status(message, status="INFO", section=None):
    """Print a status message with appropriate prefix"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    section_prefix = f"[{section}] " if section else ""
    print(f"[{timestamp}] {section_prefix}{status}: {message}")

def store_in_redis(key, df):
    """Store DataFrame in Redis using PyArrow"""
    print_subsection_header(f"REDIS STORAGE - {key}")
    print_status(f"Storing DataFrame in Redis with key: {key}...", section="REDIS")
    try:
        table = pa.Table.from_pandas(df)
        buf = pa.BufferOutputStream()
        pq.write_table(table, buf)
        redis_conn.set(key, buf.getvalue().to_pybytes())
        print_status(f"Successfully stored {key} in Redis", section="REDIS")
        print_status(f"DataFrame shape: {df.shape}", section="REDIS")
    except Exception as e:
        print_status(f"Error storing data in Redis: {str(e)}", status="ERROR", section="REDIS")

def store_in_database(df, table_name, if_exists='replace'):
    """Store DataFrame in the database"""
    print_subsection_header(f"DATABASE STORAGE - {table_name}")
    print_status(f"Storing DataFrame in database table: {table_name}...", section="DATABASE")
    try:
        df.to_sql(table_name, engine, if_exists=if_exists, index=False)
        print_status(f"Successfully stored {len(df)} rows in table '{table_name}'", section="DATABASE")
    except SQLAlchemyError as e:
        print_status(f"Database error while storing data: {e}", status="ERROR", section="DATABASE")

def preprocess_data():
    """Preprocess the depression data and store in Redis"""
    start_time = time.time()
    print_section_header("DEPRESSION DATA PREPROCESSING")
    print_status(f"Process started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", section="MAIN")

    # Fetch data from database
    print_subsection_header("DATA RETRIEVAL")
    try:
        query = "SELECT * FROM depression_data"
        df = pd.read_sql(query, engine)
        print_status(f"Successfully retrieved {len(df)} rows from database", section="DATA LOADING")
        print_status(f"Columns: {', '.join(df.columns[:5])}... ({len(df.columns)} total)", section="DATA LOADING")
    except SQLAlchemyError as e:
        print_status(f"Database error while retrieving data: {e}", status="ERROR", section="DATA LOADING")
        return

    # Check for unexpected columns
    print_status("Checking data structure...", section="DATA LOADING")
    expected_columns = ['Gender', 'Age', 'City', 'Profession', 'Academic Pressure', 'Work Pressure',
                       'CGPA', 'Study Satisfaction', 'Job Satisfaction', 'Sleep Duration',
                       'Dietary Habits', 'Degree', 'Have you ever had suicidal thoughts ?',
                       'Work/Study Hours', 'Financial Stress', 'Family History of Mental Illness', 'Depression']
    missing_columns = [col for col in expected_columns if col not in df.columns]
    extra_columns = [col for col in df.columns if col not in expected_columns]

    if missing_columns:
        print_status(f"Warning: Expected columns are missing: {missing_columns}", status="WARNING", section="DATA LOADING")
    if extra_columns:
        print_status(f"Found unexpected columns: {extra_columns}", section="DATA LOADING")

    # Data exploration
    print_subsection_header("DATA EXPLORATION")
    null_counts = df.isna().sum()
    total_nulls = null_counts.sum()
    if total_nulls > 0:
        print_status(f"Found {total_nulls} missing values:", status="WARNING", section="DATA EXPLORATION")
        for col, count in null_counts[null_counts > 0].items():
            percent = (count / len(df)) * 100
            print_status(f"        - {col}: {count} nulls ({percent:.2f}%)", section="DATA EXPLORATION")

    # Define column types
    categorical_cols = ['Gender', 'City', 'Profession', 'Sleep Duration', 'Dietary Habits', 'Degree',
                       'Have you ever had suicidal thoughts ?', 'Family History of Mental Illness']
    numerical_cols = ['Age', 'Academic Pressure', 'Work Pressure', 'CGPA', 'Study Satisfaction',
                     'Job Satisfaction', 'Work/Study Hours', 'Financial Stress']
    target_col = 'Depression'

    print_status(f"Categorical features: {', '.join(categorical_cols)}", section="DATA EXPLORATION")
    print_status(f"Numerical features: {', '.join(numerical_cols)}", section="DATA EXPLORATION")
    print_status(f"Target: {target_col}", section="DATA EXPLORATION")

    # Age range filtering
    print_subsection_header("AGE RANGE FILTERING")
    print_status("Filtering Age to range [18-35]...", section="AGE FILTERING")
    initial_rows = len(df)
    df = df[(df['Age'] >= 18) & (df['Age'] <= 35)]
    filtered_rows = len(df)
    removed_rows = initial_rows - filtered_rows
    if removed_rows > 0:
        print_status(f"Removed {removed_rows} rows with Age outside 18–35", section="AGE FILTERING")
    else:
        print_status("No rows outside Age range 18–35", section="AGE FILTERING")

    # Check for class imbalance
    class_counts = df[target_col].value_counts()
    minority_class_pct = (class_counts.min() / len(df)) * 100
    print_status(f"Class distribution: {dict(class_counts)}", section="DATA EXPLORATION")
    if minority_class_pct < 10:
        print_status(f"Severe class imbalance detected: minority class is only {minority_class_pct:.2f}%",
                    status="WARNING", section="DATA EXPLORATION")

    # Missing value imputation
    print_subsection_header("MISSING VALUE IMPUTATION")
    print_status("Imputing missing values with median...", section="DATA CLEANING")
    for col in numerical_cols:
        if df[col].isna().sum() > 0:
            missing_count = df[col].isna().sum()
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)
            print_status(f"Imputed {missing_count} missing values in '{col}' with median: {median_value:.2f}",
                        section="DATA CLEANING")


    # Store column metadata in Redis
    column_info = {
        'categorical_cols': categorical_cols,
        'numerical_cols': numerical_cols,
        'target_col': target_col
    }
    redis_conn.set('depression:column_info', str(column_info))
    print_status("Stored column information in Redis with key 'depression:column_info'", section="REDIS")

    # Split data
    print_subsection_header("DATA SPLITTING")
    print_status("Splitting data into training and test sets...", section="DATA SPLITTING")
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print_status(f"Training set: {X_train.shape[0]} samples", section="DATA SPLITTING")
    print_status(f"Test set: {X_test.shape[0]} samples", section="DATA SPLITTING")

    # Create training and test dataframes
    train_df = X_train.copy()
    train_df[target_col] = y_train
    test_df = X_test.copy()
    test_df[target_col] = y_test

    # Store dataframes in Redis
    store_in_redis("depression:cleaned_df", df)
    store_in_redis("depression:train_df", train_df)
    store_in_redis("depression:test_df", test_df)

    # Store cleaned data in database
    store_in_database(df, "cleaned_depression_data")

    # Process completion
    elapsed_time = time.time() - start_time
    print_section_header("PROCESS COMPLETE")
    print_status(f"Total execution time: {elapsed_time:.2f} seconds", section="MAIN")
    print_status(f"Process completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", section="MAIN")

if __name__ == "__main__":
    preprocess_data()