try:
    from airflow.hooks.base import BaseHook
    HAS_AIRFLOW = True
except ImportError:
    HAS_AIRFLOW = False

from sqlalchemy import create_engine, text
import pandas as pd
import os
import logging

def get_db_engine(conn_id='stayai_postgres'):
    """ Получение engine для БД (из Airflow или локально) """
    if HAS_AIRFLOW:
        try:
            conn = BaseHook.get_connection(conn_id)
            
            # Строим строку подключения
            user = conn.login
            password = conn.password
            host = conn.host
            port = conn.port or 5432
            dbname = conn.schema or conn.extra_dejson.get('dbname')
            
            logging.info(f"DB Connection loaded: {conn_id} (host: {host})")
            conn_str = f"postgresql://{user}:{password}@{host}:{port}/{dbname}"
            return create_engine(conn_str)
        except Exception as e:
            logging.warning(f"Could not load connection '{conn_id}': {e}. Use fallbacks.")
            
    # Заглушка для локальных тестов (без зашитых паролей)
    user = os.environ.get('DB_USER')
    password = os.environ.get('DB_PASSWORD')
    host = os.environ.get('DB_HOST')
    port = os.environ.get('DB_PORT', '5432')
    dbname = os.environ.get('DB_NAME')
    
    conn_str = f"postgresql://{user}:{password}@{host}:{port}/{dbname}"
    return create_engine(conn_str)

def get_inference_date(conn_id='stayai_postgres'):
    """ Поиск максимальной даты в тестовой таблице """
    engine = get_db_engine(conn_id)
    logging.info("Querying max date...")
    with engine.connect() as conn:
        result = conn.execute(text("SELECT max(snapshot_date) FROM final_project.smartscore_test_snapshot"))
        max_date = result.scalar()
    
    if max_date is None:
        raise ValueError("No data found in snapshot table.")
        
    date_str = max_date.strftime('%Y-%m-%d') if hasattr(max_date, 'strftime') else str(max_date)
    logging.info(f"Max date: {date_str}")
    return date_str

def load_snapshot_data(inference_date, conn_id='stayai_postgres'):
    """ Загрузка данных за определенную дату инференса """
    engine = get_db_engine(conn_id)
    logging.info(f"Loading data for date {inference_date}...")
    
    query = """
    SELECT * 
    FROM final_project.smartscore_test_snapshot 
    WHERE snapshot_date = :date_str;
    """
    df = pd.read_sql(text(query), engine, params={"date_str": inference_date})
    logging.info(f"Loaded {len(df)} rows.")
    return df

def save_predictions_idempotently(df_preds, inference_date, conn_id='stayai_postgres'):
    """ Идемпотентная вставка результатов в public.smartscore_predict """
    engine = get_db_engine(conn_id)
    table_name = "smartscore_predict"
    schema = "public"
    
    # Формируем таблицу для вставки
    df_to_save = pd.DataFrame({
        'listing_id': df_preds['id'].astype(float),
        'score': df_preds['score'].astype(float),
        'predict_class': df_preds['predict_class'].astype(int),
        'inference_date': pd.to_datetime(inference_date)
    })
    
    logging.info(f"Deleting existing records for {inference_date} in {schema}.{table_name}...")
    with engine.begin() as conn:
        # Создаем таблицу, если ее нет
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {schema}.{table_name} (
            listing_id NUMERIC,
            score NUMERIC,
            predict_class INTEGER,
            inference_date DATE
        );
        """
        conn.execute(text(create_table_sql))
        
        # Удаляем старые записи за эту дату для идемпотентности
        conn.execute(
            text(f"DELETE FROM {schema}.{table_name} WHERE inference_date = :date_str"),
            {"date_str": inference_date}
        )
        
    logging.info(f"Inserting predictions into {schema}.{table_name}...")
    df_to_save.to_sql(
        name=table_name,
        con=engine,
        schema=schema,
        if_exists='append',
        index=False,
        method='multi',
        chunksize=1000
    )
    logging.info("Predictions saved.")
    return len(df_to_save)
