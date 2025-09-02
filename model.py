import pandas as pd
import numpy as np
import redis
import pyarrow as pa
import pyarrow.parquet as pq
import ast
import time
import pickle
from datetime import datetime
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, classification_report
import mlflow
import mlflow.sklearn

# Redis connection
redis_conn = redis.Redis(host="127.0.0.1", port=6379)

# MLflow config
MLFLOW_TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "depression_prediction"
BASELINE_STATS_KEY = "depression:baseline_stats"

def print_section_header(title):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print("\n" + "=" * 80)
    print(f"[{timestamp}] ## {title.upper()} ##")
    print("=" * 80)

def print_subsection_header(title):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print("\n" + "-" * 60)
    print(f"[{timestamp}] -- {title} --")
    print("-" * 60)

def print_status(message, status="INFO", section=None):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    section_prefix = f"[{section}] " if section else ""
    print(f"[{timestamp}] {section_prefix}{status}: {message}")

def load_from_redis(key):
    print_status(f"Loading data from Redis with key: {key}...", section="REDIS")
    try:
        data = redis_conn.get(key)
        if data is None:
            print_status(f"No data found in Redis with key: {key}", status="ERROR", section="REDIS")
            return None
        reader = pa.BufferReader(data)
        table = pq.read_table(reader)
        df = table.to_pandas()
        print_status(f"Successfully loaded {key} from Redis", section="REDIS")
        return df
    except Exception as e:
        print_status(f"Error loading data from Redis: {str(e)}", status="ERROR", section="REDIS")
        return None

def check_drift(new_df, baseline_stats, numerical_cols, threshold=0.2):
    print_subsection_header("DATA DRIFT DETECTION")
    drifted_cols = []
    for col in numerical_cols:
        new_mean = new_df[col].mean()
        base_mean = baseline_stats[col]["mean"]
        if base_mean == 0:
            continue
        relative_change = abs(new_mean - base_mean) / abs(base_mean)
        if relative_change > threshold:
            drifted_cols.append((col, base_mean, new_mean, relative_change))
    if drifted_cols:
        print_status(f"Data drift detected in columns: {[col[0] for col in drifted_cols]}", section="DRIFT")
        for col, base, new, diff in drifted_cols:
            print_status(f"{col}: baseline={base:.2f}, current={new:.2f}, change={diff*100:.2f}%", section="DRIFT")
    else:
        print_status("No significant drift detected.", section="DRIFT")
    return bool(drifted_cols)

def train_model():
    start_time = time.time()
    print_section_header("DEPRESSION MODEL TRAINING")
    print_status(f"Process started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", section="MAIN")

    # Retrieve data
    train_df = load_from_redis("depression:train_df")
    if train_df is None:
        return

    column_info_str = redis_conn.get('depression:column_info')
    if not column_info_str:
        print_status("Column info not found", status="ERROR", section="DATA")
        return

    column_info = ast.literal_eval(column_info_str.decode('utf-8'))
    categorical_cols = column_info['categorical_cols']
    numerical_cols = column_info['numerical_cols']
    target_col = column_info['target_col']

    X_train = train_df.drop(target_col, axis=1)
    y_train = train_df[target_col]

    # Drift detection
    if redis_conn.exists(BASELINE_STATS_KEY):
        baseline_stats = pickle.loads(redis_conn.get(BASELINE_STATS_KEY))
        drift_detected = check_drift(X_train, baseline_stats, numerical_cols)
        if not drift_detected:
            print_status("No retraining needed. Exiting.", section="DRIFT")
            return
    else:
        print_status("Baseline stats not found. Saving current stats as baseline.", section="DRIFT")
        baseline_stats = X_train[numerical_cols].describe().T[["mean"]].to_dict("index")
        redis_conn.set(BASELINE_STATS_KEY, pickle.dumps(baseline_stats))

    # MLflow setup
    print_subsection_header("MLFLOW SETUP")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = experiment.experiment_id if experiment else mlflow.create_experiment(EXPERIMENT_NAME)

    # Pipeline
    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    pipeline = Pipeline([
        ('pre', preprocessor),
        ('scale', StandardScaler()),
        ('clf', LogisticRegression())
    ])

    print_subsection_header("MODEL TRAINING")
    with mlflow.start_run(experiment_id=experiment_id) as run:
        run_id = run.info.run_id
        print_status(f"MLflow run ID: {run_id}", section="MLFLOW")

        cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
        scores = cross_val_score(pipeline, X_train, y_train, scoring='roc_auc', cv=cv, n_jobs=-1)
        mlflow.log_metric("mean_roc_auc", np.mean(scores))
        mlflow.log_metric("std_roc_auc", np.std(scores))
        print_status(f"ROC AUC: {np.mean(scores):.4f} ± {np.std(scores):.4f}", section="METRIC")

        pipeline.fit(X_train, y_train)
        mlflow.sklearn.log_model(pipeline, "model")
        mlflow.log_param("model_type", "LogisticRegression")

        # Training Metrics
        y_train_pred = pipeline.predict(X_train)
        y_train_prob = pipeline.predict_proba(X_train)[:, 1]
        train_metrics = {
            "train_accuracy": accuracy_score(y_train, y_train_pred),
            "train_roc_auc": roc_auc_score(y_train, y_train_prob),
            "train_precision": precision_score(y_train, y_train_pred),
            "train_recall": recall_score(y_train, y_train_pred),
            "train_f1": f1_score(y_train, y_train_pred)
        }
        for k, v in train_metrics.items():
            mlflow.log_metric(k, v)
            print_status(f"{k}: {v:.4f}", section="TRAIN METRICS")

        # Test set
        print_subsection_header("TEST SET EVALUATION")
        test_df = load_from_redis("depression:test_df")
        if test_df is not None:
            X_test = test_df.drop(target_col, axis=1)
            y_test = test_df[target_col]
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]

            test_metrics = {
                "test_accuracy": accuracy_score(y_test, y_pred),
                "test_roc_auc": roc_auc_score(y_test, y_prob),
                "test_precision": precision_score(y_test, y_pred),
                "test_recall": recall_score(y_test, y_pred),
                "test_f1": f1_score(y_test, y_pred)
            }
            for k, v in test_metrics.items():
                mlflow.log_metric(k, v)
                print_status(f"{k}: {v:.4f}", section="TEST METRICS")

            # Log classification report
            with open("classification_report.txt", "w") as f:
                f.write(classification_report(y_test, y_pred))
            mlflow.log_artifact("classification_report.txt")

        # Register Model
        model_name = "depression_prediction_model"
        registered_model = mlflow.register_model(
            model_uri=f"runs:/{run_id}/model",
            name=model_name
        )
        print_status(f"Registered model version: {registered_model.version}", section="MLFLOW")

        redis_conn.set('depression:model_run_id', run_id)

    print_section_header("PROCESS COMPLETE")
    print_status(f"Execution time: {time.time() - start_time:.2f}s", section="MAIN")

def get_trained_model(X_train, y_train):
    """Train and return a logistic regression model"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    return model, scaler

def get_feature_importance(model, feature_names):
    """Extract feature importance from a trained model"""
    feature_importance = np.abs(model.coef_[0]) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
    features_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    })
    return features_df.sort_values('Importance', ascending=False)

if __name__ == "__main__":
    train_model()
