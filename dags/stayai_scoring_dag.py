from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models import Variable
from datetime import datetime, timedelta
import os
import logging
import joblib
import pandas as pd
import sys

# Настройка путей для корректных импортов
current_dir = os.path.dirname(os.path.realpath(__file__))
repo_root = os.path.dirname(current_dir)

# Предварительная загрузка библиотеки libgomp (нужно для работы LightGBM)
import ctypes
if hasattr(ctypes, 'RTLD_GLOBAL'):
    for libgomp_path in [
        os.path.join(current_dir, 'libgomp.so.1'),
        '/opt/airflow/dags/repo/dags/libgomp.so.1',
    ]:
        if os.path.exists(libgomp_path):
            try:
                logging.info(f"Loading libgomp: {libgomp_path}")
                ctypes.CDLL(libgomp_path, mode=ctypes.RTLD_GLOBAL)
                break
            except Exception as e:
                logging.warning(f"Libgomp load error: {e}")

# Пути поиска для Python
paths_to_add = [
    current_dir,
    repo_root,
    '/opt/airflow/dags/repo/dags',
    '/opt/airflow/dags/repo',
    '/opt/airflow/dags',
]
for p in paths_to_add:
    if p not in sys.path:
        sys.path.insert(0, p)

# Подключение наших модулей (с запасом на разные структуры директорий в Airflow)
try:
    from s3_utils import check_model_files, download_file_from_s3
    from db_utils import get_inference_date, load_snapshot_data, save_predictions_idempotently
    from preprocess import preprocess_data
    from inference import run_inference
except ImportError:
    from dags.s3_utils import check_model_files, download_file_from_s3
    from dags.db_utils import get_inference_date, load_snapshot_data, save_predictions_idempotently
    from dags.preprocess import preprocess_data
    from dags.inference import run_inference

default_args = {
    'owner': 'student',
    'depends_on_past': False,
    'start_date': datetime(2026, 8, 1),
    'retries': 1,
    'retry_delay': timedelta(minutes=2),
}

# Описание самого DAG
with DAG(
    dag_id='stayai_scoring_batch_inference',
    default_args=default_args,
    description='Pipeline for StayAI model batch scoring',
    schedule_interval=None,
    catchup=False,
    tags=['stayai', 'scoring'],
) as dag:

    # Берем переменные из Airflow (с дефолтными значениями)
    s3_bucket = Variable.get("stayai_s3_bucket", default_var="s3-ds-20260603-f62e49a20c")
    db_conn_id = Variable.get("stayai_db_conn_id", default_var="stayai_postgres")
    s3_conn_id = Variable.get("stayai_s3_conn_id", default_var="stayai_s3")
    model_key = Variable.get("stayai_model_key", default_var="final_model_lgbm.joblib")
    pipeline_key = Variable.get("stayai_pipeline_key", default_var="preprocessing_pipeline.joblib")

    # 1. Проверяем, что в S3 лежат нужные файлы
    def task_validate_s3_inputs(**kwargs):
        check_model_files(
            bucket_name=s3_bucket,
            model_key=model_key,
            pipeline_key=pipeline_key,
            conn_id=s3_conn_id
        )

    validate_inputs = PythonOperator(
        task_id='validate_s3_inputs',
        python_callable=task_validate_s3_inputs,
    )

    # 2. Определяем дату инференса (максимальную дату в снапшоте)
    def task_get_inference_date(**kwargs):
        inference_date = get_inference_date(conn_id=db_conn_id)
        kwargs['ti'].xcom_push(key='inference_date', value=inference_date)

    detect_date = PythonOperator(
        task_id='detect_inference_date',
        python_callable=task_get_inference_date,
    )

    # 3. Загружаем и предобрабатываем данные
    def task_preprocess(**kwargs):
        ti = kwargs['ti']
        inference_date = ti.xcom_pull(task_ids='detect_inference_date', key='inference_date')
        
        # Скачиваем пайплайн предобработки
        local_pipeline_path = "/tmp/preprocessing_pipeline.joblib"
        download_file_from_s3(
            bucket_name=s3_bucket,
            key=pipeline_key,
            local_path=local_pipeline_path,
            conn_id=s3_conn_id
        )
        pipeline_artifacts = joblib.load(local_pipeline_path)
        
        # Читаем сырые данные
        df_raw = load_snapshot_data(inference_date, conn_id=db_conn_id)
        if df_raw.empty:
            raise ValueError("Loaded empty dataset!")
            
        # Запускаем предобработку
        X_aligned = preprocess_data(df_raw, pipeline_artifacts, inference_date)
        
        # Скидываем во временные файлы, чтобы не перегружать память через XCom
        local_raw_path = f"/tmp/df_raw_{inference_date}.joblib"
        local_X_path = f"/tmp/X_aligned_{inference_date}.joblib"
        
        joblib.dump(df_raw, local_raw_path)
        joblib.dump(X_aligned, local_X_path)
        
        ti.xcom_push(key='local_raw_path', value=local_raw_path)
        ti.xcom_push(key='local_X_path', value=local_X_path)

    preprocess_task = PythonOperator(
        task_id='preprocess_data_task',
        python_callable=task_preprocess,
    )

    # 4. Запускаем инференс (скоринг модели)
    def task_inference(**kwargs):
        ti = kwargs['ti']
        inference_date = ti.xcom_pull(task_ids='detect_inference_date', key='inference_date')
        local_raw_path = ti.xcom_pull(task_ids='preprocess_data_task', key='local_raw_path')
        local_X_path = ti.xcom_pull(task_ids='preprocess_data_task', key='local_X_path')
        
        # Скачиваем саму модель
        local_model_path = "/tmp/final_model_lgbm.joblib"
        download_file_from_s3(
            bucket_name=s3_bucket,
            key=model_key,
            local_path=local_model_path,
            conn_id=s3_conn_id
        )
        
        df_raw = joblib.load(local_raw_path)
        X_aligned = joblib.load(local_X_path)
        
        # Запуск скоринга
        df_preds = run_inference(X_aligned, df_raw, local_model_path)
        
        local_preds_path = f"/tmp/df_preds_{inference_date}.joblib"
        joblib.dump(df_preds, local_preds_path)
        
        ti.xcom_push(key='local_preds_path', value=local_preds_path)

    inference_task = PythonOperator(
        task_id='run_inference_task',
        python_callable=task_inference,
    )

    # 5. Запись результатов в БД и чистка временных файлов
    def task_save_results(**kwargs):
        ti = kwargs['ti']
        inference_date = ti.xcom_pull(task_ids='detect_inference_date', key='inference_date')
        local_preds_path = ti.xcom_pull(task_ids='run_inference_task', key='local_preds_path')
        
        df_preds = joblib.load(local_preds_path)
        
        # Сохраняем результаты идемпотентно
        rows_written = save_predictions_idempotently(df_preds, inference_date, conn_id=db_conn_id)
        
        # Удаляем временные файлы на воркере
        for path in [
            f"/tmp/preprocessing_pipeline.joblib",
            f"/tmp/final_model_lgbm.joblib",
            f"/tmp/df_raw_{inference_date}.joblib",
            f"/tmp/X_aligned_{inference_date}.joblib",
            local_preds_path
        ]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as e:
                    logging.warning(f"Error removing temp file: {e}")

        logging.info(f"Successfully processed {rows_written} rows.")

    save_task = PythonOperator(
        task_id='save_predictions_task',
        python_callable=task_save_results,
    )

    # Задаем последовательность выполнения задач
    validate_inputs >> detect_date >> preprocess_task >> inference_task >> save_task
