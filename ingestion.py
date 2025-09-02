# ingestion.py
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
import time
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Database connection
DB_URL = "mysql+pymysql://animesh:animesh123@localhost:3306/student_depression_db"
engine = create_engine(DB_URL)

def print_section_header(title):
    """Print a formatted major section header"""
    print("\n" + "="*80)
    print(f"{title.upper()}")
    print("="*80)

def print_subsection_header(title):
    """Print a formatted subsection header"""
    print("\n" + "-"*60)
    print(f"{title}")
    print("-"*60)

def print_status(message, status="INFO"):
    """Print a status message with appropriate prefix"""
    status_prefixes = {
        "INFO": "[INFO]     ",
        "SUCCESS": "[SUCCESS]  ",
        "WARNING": "[WARNING]  ",
        "ERROR": "[ERROR]    ",
        "STEP": "[STEP]     "
    }
    prefix = status_prefixes.get(status, "[INFO]     ")
    print(f"{prefix} {message}")

def ingest_data():
    """Ingest student depression data from CSV file to MariaDB database"""
    start_time = time.time()
    print_section_header("DEPRESSION DATA INGESTION PROCESS")
    print_status(f"Process started at: {time.strftime('%Y-%m-%d %H:%M:%S')}", "INFO")

    # Load the data
    print_subsection_header("DATA LOADING")
    try:
        df = pd.read_csv('dags/assignment/data/Student Depression Dataset.csv')  # Update with your CSV path
        original_count = len(df)

        # Drop id column
        if 'id' in df.columns:
            df = df.drop('id', axis=1)
            print_status("Dropped 'id' column from dataset", "INFO")

        print_status(f"Successfully loaded CSV with {original_count} rows", "SUCCESS")
    except Exception as e:
        print_status(f"Failed to load CSV: {e}", "ERROR")
        return

    # Data quality check
    print_subsection_header("DATA QUALITY CHECK")
    print_status("Running data quality checks...", "STEP")

    # Check for missing values
    null_counts = df.isna().sum()
    total_nulls = null_counts.sum()
    if total_nulls > 0:
        print_status(f"Found {total_nulls} null values across {sum(null_counts > 0)} columns:", "WARNING")
        for col, count in null_counts[null_counts > 0].items():
            print(f"        - {col}: {count} nulls ({count/len(df)*100:.1f}%)")
    else:
        print_status("No null values found in the dataset", "SUCCESS")

    # Define column types
    categorical_cols = ['Gender', 'City', 'Profession', 'Sleep Duration', 'Dietary Habits', 'Degree',
                       'Have you ever had suicidal thoughts ?', 'Family History of Mental Illness']
    numerical_cols = ['Age', 'Academic Pressure', 'Work Pressure', 'CGPA', 'Study Satisfaction',
                     'Job Satisfaction', 'Work/Study Hours', 'Financial Stress']
    target_col = 'Depression'

    print_status("Column information:", "INFO")
    print(f"        - Categorical columns: {', '.join(categorical_cols)}")
    print(f"        - Numerical columns: {', '.join(numerical_cols)}")
    print(f"        - Target column: {target_col}")

    # Basic statistics
    print_subsection_header("DATA STATISTICS")
    print_status("Summary statistics for numerical columns:", "INFO")
    for col in numerical_cols:
        stats = df[col].describe()
        print(f"\n{col}:")
        print(f"        - Min: {stats['min']:.2f}")
        print(f"        - Max: {stats['max']:.2f}")
        print(f"        - Mean: {stats['mean']:.2f}")
        print(f"        - Std Dev: {stats['std']:.2f}")

    # Class distribution
    class_counts = df[target_col].value_counts()
    print("\nTarget class distribution:")
    print(f"        - Depression (1): {class_counts.get(1, 0)} ({class_counts.get(1, 0)/len(df)*100:.2f}%)")
    print(f"        - No Depression (0): {class_counts.get(0, 0)} ({class_counts.get(0, 0)/len(df)*100:.2f}%)")
    if class_counts.get(1, 0) / len(df) < 0.1:
        print_status("Dataset is imbalanced with minority class < 10%", "WARNING")

    # Store in database
    print_subsection_header("DATABASE STORAGE")
    try:
        with engine.begin() as conn:
            df.to_sql('depression_data', conn, if_exists='replace', index=False)
            print_status(f"Successfully stored {len(df)} rows in database", "SUCCESS")

        # Verify data
        query = "SELECT COUNT(*) FROM depression_data"
        with engine.connect() as conn:
            result = conn.execute(text(query))
            count = result.scalar()
        if count == len(df):
            print_status(f"Data verification successful: {count} rows in database", "SUCCESS")
        else:
            print_status(f"Data verification failed: Expected {len(df)} rows, found {count}", "WARNING")
    except SQLAlchemyError as e:
        print_status(f"Database error: {e}", "ERROR")

    # Process completion
    elapsed_time = time.time() - start_time
    print_section_header("PROCESS COMPLETE")
    print_status(f"Total execution time: {elapsed_time:.2f} seconds", "INFO")
    print_status(f"Process completed at: {time.strftime('%Y-%m-%d %H:%M:%S')}", "SUCCESS")

if __name__ == "__main__":
    ingest_data()