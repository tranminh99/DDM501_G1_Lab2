from datetime import datetime, timedelta
import pickle
import os
import sys

# Thêm root dự án vào path để Airflow có thể import được module pipeline
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator

# =============================================================================
# Default Arguments
# =============================================================================
default_args = {
    'owner': 'mlops-team',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# =============================================================================
# DAG Definition
# =============================================================================
dag = DAG(
    'movie_rating_training',
    default_args=default_args,
    description='ML Training Pipeline for Movie Rating Prediction',
    schedule_interval='@weekly', 
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=['ml', 'training', 'movie-rating'],
)

# =============================================================================
# Task Functions
# =============================================================================

def load_data_task(**context):
    """Task 1: Load and prepare data."""
    from pipeline.data_ingestion import load_and_split
    
    print("Loading data...")
    trainset, testset, stats = load_and_split()
    
    tmp_dir = '/tmp/airflow_ml_pipeline'
    os.makedirs(tmp_dir, exist_ok=True)
    
    with open(f'{tmp_dir}/trainset.pkl', 'wb') as f:
        pickle.dump(trainset, f)
    with open(f'{tmp_dir}/testset.pkl', 'wb') as f:
        pickle.dump(testset, f)
    
    context['ti'].xcom_push(key='data_stats', value=stats)
    context['ti'].xcom_push(key='data_path', value=tmp_dir)
    return "Data loaded successfully"

# --- TODO 1: Implement preprocess_data_task ---
def preprocess_data_task(**context):
    """Task 2: Preprocess and validate data."""
    from pipeline.preprocessing import preprocess_data
    
    # 1. Lấy đường dẫn từ XCom
    tmp_dir = context['ti'].xcom_pull(task_ids='load_data', key='data_path')
    
    # 2. Load data
    with open(f'{tmp_dir}/trainset.pkl', 'rb') as f:
        trainset = pickle.load(f)
    with open(f'{tmp_dir}/testset.pkl', 'rb') as f:
        testset = pickle.load(f)
    
    # 3. Preprocess
    print("Preprocessing data...")
    report = preprocess_data(trainset, testset)
    
    # 4. Push report
    context['ti'].xcom_push(key='preprocess_report', value=report)
    return "Preprocessing complete"

# --- TODO 2: Implement train_model_task ---
def train_model_task(**context):
    """Task 3: Train the model with MLflow tracking."""
    from pipeline.training import train_model, setup_mlflow
    
    # 1. Get data path
    tmp_dir = context['ti'].xcom_pull(task_ids='load_data', key='data_path')
    
    # 2. Load trainset
    with open(f'{tmp_dir}/trainset.pkl', 'rb') as f:
        trainset = pickle.load(f)
    
    # 3. Setup MLflow (Sử dụng URL service trong Docker)
    setup_mlflow(tracking_uri="http://mlflow:5000")
    
    # 4. Train model
    print("Training SVD model via Airflow...")
    model, run_id = train_model(
        trainset,
        model_type='svd',
        run_name=f"airflow_run_{context['ds']}", # ds là ngày thực thi của Airflow
        n_factors=100,
        n_epochs=20
    )
    
    # 5. Save model tạm thời để evaluate
    with open(f'{tmp_dir}/model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    # 6. Push run_id cho task evaluation
    context['ti'].xcom_push(key='run_id', value=run_id)
    return f"Model trained. Run ID: {run_id}"

# --- TODO 3: Implement evaluate_model_task ---
def evaluate_model_task(**context):
    """Task 4: Evaluate the trained model."""
    from pipeline.evaluation import evaluate_model
    from pipeline.training import setup_mlflow

    # 1. Get metadata
    tmp_dir = context['ti'].xcom_pull(task_ids='load_data', key='data_path')
    run_id = context['ti'].xcom_pull(task_ids='train_model', key='run_id')
    
    # 2. Load model và testset
    with open(f'{tmp_dir}/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(f'{tmp_dir}/testset.pkl', 'rb') as f:
        testset = pickle.load(f)
    
    # 3. Evaluate (MLflow URI cần thiết để log metrics vào đúng run_id)
    setup_mlflow(tracking_uri="http://mlflow:5000")
    print(f"Evaluating model for Run ID: {run_id}")
    metrics = evaluate_model(model, testset, run_id)
    
    # 4. Push metrics để BranchPythonOperator sử dụng
    context['ti'].xcom_push(key='metrics', value=metrics)
    return f"Evaluation complete. RMSE: {metrics['rmse']:.4f}"

def decide_registration(**context):
    """Kiểm tra nếu RMSE < 1.0 thì mới đăng ký model."""
    metrics = context['ti'].xcom_pull(task_ids='evaluate_model', key='metrics')
    rmse = metrics.get('rmse', float('inf'))
    
    if rmse < 1.0:
        print(f"RMSE {rmse:.4f} is good. Proceeding to registration.")
        return 'register_model'
    else:
        print(f"RMSE {rmse:.4f} is too high. Skipping registration.")
        return 'skip_registration'

def register_model_task(**context):
    """Task 5: Register the best model."""
    from pipeline.registry import register_best_model
    from pipeline.training import setup_mlflow
    
    setup_mlflow(tracking_uri="http://mlflow:5000")
    result = register_best_model()
    return f"Model registered successfully"

def cleanup_task(**context):
    """Task cuối: Dọn dẹp file pkl tạm."""
    import shutil
    tmp_dir = context['ti'].xcom_pull(task_ids='load_data', key='data_path')
    if tmp_dir and os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
        print(f"Cleaned up: {tmp_dir}")
    return "Cleanup complete"

# =============================================================================
# Task Definitions (Operator Mapping)
# =============================================================================

t_load_data = PythonOperator(task_id='load_data', python_callable=load_data_task, dag=dag)
t_preprocess = PythonOperator(task_id='preprocess_data', python_callable=preprocess_data_task, dag=dag)
t_train = PythonOperator(task_id='train_model', python_callable=train_model_task, dag=dag)
t_evaluate = PythonOperator(task_id='evaluate_model', python_callable=evaluate_model_task, dag=dag)
t_decide = BranchPythonOperator(task_id='decide_registration', python_callable=decide_registration, dag=dag)
t_register = PythonOperator(task_id='register_model', python_callable=register_model_task, dag=dag)
t_skip = DummyOperator(task_id='skip_registration', dag=dag)
t_cleanup = PythonOperator(task_id='cleanup', python_callable=cleanup_task, trigger_rule='none_failed', dag=dag)

# =============================================================================
# TODO 4: Define Task Dependencies
# =============================================================================
t_load_data >> t_preprocess >> t_train >> t_evaluate >> t_decide
t_decide >> [t_register, t_skip]
[t_register, t_skip] >> t_cleanup