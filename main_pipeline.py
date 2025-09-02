# main_pipeline.py
from airflow.decorators import task
from airflow.models.dag import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from ingestion import ingest_data
from preprocessing import preprocess_data
from model import train_model
from pre_ge_validation import run_pre_data_validation
from post_ge_validation import run_post_data_validation
from datetime import datetime, timedelta

default_args = {
    "owner": "Your Name",  # Update with your name
    "depends_on_past": False,
    "email": ["your.email@example.com"],  # Update with your email
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=5)
}

with DAG(
    "depression_pipeline",
    default_args=default_args,
    description="End-to-end pipeline for student depression prediction",
    schedule=timedelta(days=1),
    start_date=datetime(2025, 5, 22),
    catchup=False,
    tags=["depression"],
) as dag:
    start_mcs_container = BashOperator(
        task_id='start_mariadb',
        bash_command='sudo docker start mcs_container'
    )

    start_redis_store = BashOperator(
            task_id='start_redis',
            bash_command='sudo docker start redis_store'
    )

    start_mlflow_ui = BashOperator(
        task_id='start_mlflow_ui',
        bash_command="""
        if ! lsof -i:5000; then
            nohup conda run -n pipeline_ingestion mlflow ui --host 0.0.0.0 --port 5000 > /tmp/mlflow_ui.log 2>&1 &
            echo "MLflow UI started"
        else
            echo "MLflow UI already running"
        fi
        """,
    )
    
    data_ingestion = PythonOperator(
        task_id="data_ingestion",
        python_callable=ingest_data
    )

    pre_gx_validation = PythonOperator(
        task_id="pre_gx_validation",
        python_callable=run_pre_data_validation
    )

    data_preprocessing = PythonOperator(
        task_id="data_preprocessing",
        python_callable=preprocess_data
    )

    post_gx_validation = PythonOperator(
        task_id="post_gx_validation",
        python_callable=run_post_data_validation
    )

    model_training = PythonOperator(
        task_id="model_training",
        python_callable=train_model
    )

    [start_mcs_container, start_redis_store, start_mlflow_ui] >> data_ingestion >> pre_gx_validation >> data_preprocessing >> post_gx_validation >> model_training