try:
    from airflow.hooks.base import BaseHook
    HAS_AIRFLOW = True
except ImportError:
    HAS_AIRFLOW = False

import boto3
import os
import logging

def get_s3_client(conn_id='stayai_s3'):
    """ Получение S3 клиента (из Airflow или локально) """
    if HAS_AIRFLOW:
        try:
            conn = BaseHook.get_connection(conn_id)
            extra = conn.extra_dejson
            
            # Достаем креды из подключения
            aws_access_key_id = extra.get('aws_access_key_id') or conn.login
            aws_secret_access_key = extra.get('aws_secret_access_key') or conn.password
            host = extra.get('host') or extra.get('url') or 'https://storage.yandexcloud.net'
            
            logging.info(f"Retrieved S3 connection '{conn_id}' (host: {host})")
            session = boto3.session.Session()
            return session.client(
                service_name='s3',
                endpoint_url=host,
                aws_access_key_id=aws_access_key_id,
                aws_secret_access_key=aws_secret_access_key
            )
        except Exception as e:
            logging.warning(f"Failed to load connection '{conn_id}': {e}. Use fallbacks.")
            
    # Локальные заглушки для тестов (без зашитых ключей)
    aws_access_key_id = os.environ.get('AWS_ACCESS_KEY_ID')
    aws_secret_access_key = os.environ.get('AWS_SECRET_ACCESS_KEY')
    host = os.environ.get('AWS_S3_ENDPOINT', 'https://storage.yandexcloud.net')
    
    session = boto3.session.Session()
    return session.client(
        service_name='s3',
        endpoint_url=host,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key
    )

def check_model_files(bucket_name, model_key, pipeline_key, conn_id='stayai_s3'):
    """ Проверка наличия модели и пайплайна в бакете """
    s3 = get_s3_client(conn_id)
    logging.info(f"Checking keys in '{bucket_name}'...")
    
    missing_files = []
    for key in [model_key, pipeline_key]:
        try:
            s3.head_object(Bucket=bucket_name, Key=key)
            logging.info(f"File found: {key}")
        except Exception as e:
            logging.error(f"File not found {key}: {e}")
            missing_files.append(key)
            
    if missing_files:
        raise ValueError(f"Missing S3 files: {missing_files}")
    
    return True

def download_file_from_s3(bucket_name, key, local_path, conn_id='stayai_s3'):
    """ Скачивание файла из S3 """
    s3 = get_s3_client(conn_id)
    logging.info(f"Downloading s3://{bucket_name}/{key} to {local_path}...")
    s3.download_file(Bucket=bucket_name, Key=key, Filename=local_path)
    logging.info(f"Downloaded: {local_path}")
    return local_path

def upload_file_to_s3(local_path, bucket_name, key, conn_id='stayai_s3'):
    """ Загрузка локального файла в S3 """
    s3 = get_s3_client(conn_id)
    logging.info(f"Uploading {local_path} to s3://{bucket_name}/{key}...")
    s3.upload_file(Filename=local_path, Bucket=bucket_name, Key=key)
    logging.info("Uploaded.")
    return f"s3://{bucket_name}/{key}"
