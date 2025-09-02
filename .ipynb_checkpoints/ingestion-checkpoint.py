from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
import redis
import pymysql  # Required for mysql+pymysql
import os

# ---------- 🔹 Helper Functions ----------

def load_csv(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File '{file_path}' not found.")
    print(f"📂 Loading dataset from: {file_path}")
    df = pd.read_csv(file_path)
    print(f"✅ CSV loaded. Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    print("📌 Sample:")
    print(df.head(3))
    return df

def connect_mariadb(username, password, host, port, database):
    try:
        engine = create_engine(f'mysql+pymysql://{username}:{password}@{host}:{port}/{database}')
        print("✅ Connected to MariaDB.")
        return engine
    except SQLAlchemyError as e:
        print(f"❌ SQLAlchemy error: {e}")
        raise

def write_to_sql(df, engine, table_name):
    try:
        with engine.begin() as connection:
            df.to_sql(name=table_name, con=connection, if_exists='replace', index=False)
            print(f"✅ Data written to table '{table_name}' with {df.shape[0]} rows.")
    except Exception as e:
        print(f"❌ Error writing to SQL table: {e}")
        raise

def cache_metadata_redis(row_count):
    try:
        r = redis.Redis(host='localhost', port=6379)
        timestamp = str(datetime.now())
        r.set('row_count', row_count)
        r.set('last_ingested', timestamp)
        print(f"✅ Metadata cached in Redis: row_count={row_count}, last_ingested={timestamp}")
    except redis.RedisError as re:
        print(f"❌ Redis error: {re}")
        raise

# ---------- 🔹 Main Ingestion Function ----------

def ingest_data():
    print("🔄 Starting ingestion task...")

    # Parameters
    file_path = '/home/animesh/airflow/dags/Student Depression Dataset.csv'  # Update for Airflow context
    username = 'animesh'
    password = 'animesh123'
    host = 'localhost'
    port = '3306'
    database = 'student_depression_db'
    table_name = 'students'

    # Pipeline
    df = load_csv(file_path)
    engine = connect_mariadb(username, password, host, port, database)
    write_to_sql(df, engine, table_name)
    cache_metadata_redis(df.shape[0])

    print("✅ Ingestion pipeline completed successfully.")

# ---------- 🔹 Define DAG ----------

default_args = {
    'owner': 'animesh',
    'retries': 1,
    'retry_delay': timedelta(minutes=5)
}

with DAG(
    dag_id='ingestion_pipeline',
    description='DAG for ingesting Student Depression Dataset into MariaDB and Redis',
    start_date=datetime(2025, 5, 21),
    schedule_interval='@daily',
    catchup=False,
    default_args=default_args
) as dag:

    ingest_task = PythonOperator(
        task_id='ingest_student_depression_data',
        python_callable=ingest_data
    )
