import pandas as pd
import numpy as np
import joblib
import re
import logging

def clean_price(price_str):
    if pd.isna(price_str):
        return np.nan
    s = str(price_str).replace('$', '').replace(',', '').strip()
    try:
        return float(s)
    except:
        return np.nan

def extract_bathrooms(text):
    if pd.isna(text):
        return np.nan
    text_lower = str(text).lower()
    if 'half' in text_lower:
        return 0.5
    nums = re.findall(r'\d+(?:\.\d+)?', text_lower)
    if nums:
        return float(nums[0])
    return np.nan

def parse_amenities_count(amenities_str):
    if pd.isna(amenities_str) or not amenities_str:
        return 0
    items = re.findall(r'"([^"]+)"', str(amenities_str))
    if not items:
        items = [x.strip() for x in str(amenities_str).replace('{','').replace('}','').split(',') if x.strip()]
    return len(items)

def preprocess_data(df, pipeline_artifacts, inference_date):
    """ Очистка и подготовка сырых данных перед инференсом """
    logging.info(f"Preprocessing starting for date {inference_date}...")
    df = df.copy()
    
    # 0. Заполнение полей, отсутствующих в тестовом снапшоте
    if 'city' not in df.columns:
        df['city'] = 'unknown'
    if 'bathrooms_text' not in df.columns:
        df['bathrooms_text'] = np.nan
    if 'host_verifications' not in df.columns:
        df['host_verifications'] = "[]"
    if 'host_since' not in df.columns:
        df['host_since'] = np.nan
        
    # 1. Очистка числовых колонок
    df['price_clean'] = df['price'].apply(clean_price)
    
    # Выделяем количество ванных
    if 'bathrooms_num' not in df.columns:
        df['bathrooms_num'] = df['bathrooms_text'].apply(extract_bathrooms)
        
    # Очистка процентов
    for col in ['host_response_rate', 'host_acceptance_rate']:
        if col in df.columns:
            df[f'{col}_isna'] = df[col].isna().astype(int)
            df[f'{col}_clean'] = df[col].astype(str).str.replace('%', '', regex=False).replace('nan', "nan")
            df[f'{col}_clean'] = pd.to_numeric(df[f'{col}_clean'], errors='coerce') / 100.0
            
    # Время жизни профиля хозяина
    df['host_days_active'] = (pd.to_datetime(inference_date) - pd.to_datetime(df['host_since'])).dt.days
    
    # Булевы признаки
    bool_cols = ['host_is_superhost', 'host_identity_verified', 'host_has_profile_pic', 'instant_bookable', 'has_availability']
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(int)
            
    # Текстовые метрики (name, description, neighborhood_overview) с расчетом всех 9 признаков
    for col in ['name', 'description', 'neighborhood_overview']:
        if col not in df.columns:
            df[col] = np.nan
        df[f'has_{col}'] = df[col].notna().astype(int)
        df[f'{col}_len'] = df[col].fillna('').astype(str).str.len()
        df[f'{col}_words'] = df[col].fillna('').astype(str).apply(lambda x: len(x.split()))
    
    # Подсчет удобств (amenities)
    df['amenities'] = df['amenities'].fillna("")
    df['amenities_count'] = df['amenities'].apply(parse_amenities_count)
    
    # Бинарные флаги популярных удобств
    df['has_wifi'] = df['amenities'].str.contains(r'wifi|wi-fi', case=False, na=False).astype(int)
    df['has_ac'] = df['amenities'].str.contains(r'air conditioning|air cond|ac', case=False, na=False).astype(int)
    df['has_workspace'] = df['amenities'].str.contains(r'workspace|desk|office', case=False, na=False).astype(int)
    df['has_kitchen'] = df['amenities'].str.contains(r'kitchen', case=False, na=False).astype(int)
    df['has_parking'] = df['amenities'].str.contains(r'parking|garage', case=False, na=False).astype(int)
    df['has_washer'] = df['amenities'].str.contains(r'washer|washing machine', case=False, na=False).astype(int)
    
    # Количество верификаций хоста
    df['host_verifications_count'] = 0
    if 'host_verifications' in df.columns:
        df['host_verifications'] = df['host_verifications'].fillna("[]")
        df['host_verifications_count'] = df['host_verifications'].apply(
            lambda x: len(re.findall(r"'[^']+'", str(x)))
        )
        
    # Дополнительные признаки
    df['price_per_person'] = df['price_clean'] / df['accommodates'].replace(0, np.nan)
    
    # 2. Заполнение пропусков медианами из обучения
    num_cols_to_impute = pipeline_artifacts['num_cols']
    medians_train = pipeline_artifacts['medians_train']
    overall_medians = pipeline_artifacts['overall_medians']
    
    for col in num_cols_to_impute:
        if col in df.columns:
            if isinstance(medians_train, pd.DataFrame) and col in medians_train.columns:
                # Групповая медиана (по городу и типу комнаты)
                group_med = df[['city', 'room_type']].merge(
                    medians_train[col].reset_index(), on=['city', 'room_type'], how='left'
                )[col]
                group_med.index = df.index
                df[col] = df[col].fillna(group_med).fillna(overall_medians[col])
            else:
                df[col] = df[col].fillna(overall_medians[col])
            
    # Заполняем пропуски счетчиков
    num_counters_medians = pipeline_artifacts.get('num_counters_medians', {})
    for col, median_val in num_counters_medians.items():
        if col in df.columns:
            df[col] = df[col].fillna(median_val)
            
    df['price_per_person'] = df['price_per_person'].fillna(df['price_clean'])
    
    # 3. Фильтрация редких категорий
    top_categories = pipeline_artifacts['top_categories']
    for col in ['property_type', 'neighbourhood_cleansed']:
        if col in df.columns and col in top_categories:
            valid_cats = top_categories[col]
            df[col] = df[col].where(df[col].isin(valid_cats), 'Other')
            
    # 4. Кодирование категориальных признаков с использованием сохраненного OneHotEncoder
    ohe = pipeline_artifacts['ohe']
    cat_cols = ['city', 'room_type', 'host_response_time', 'property_type', 'neighbourhood_cleansed']
    
    # Заполняем пропущенные категориальные значения перед кодированием
    for col in cat_cols:
        if col not in df.columns:
            if col == 'city':
                df[col] = 'unknown'
            elif col == 'host_response_time':
                df[col] = 'missing'
            else:
                df[col] = 'Other'
        else:
            if col == 'host_response_time':
                df[col] = df[col].fillna('missing')
            else:
                df[col] = df[col].fillna('Other')
                
    # Применяем OneHotEncoder
    ohe_features = pd.DataFrame(
        ohe.transform(df[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols),
        index=df.index
    )
    
    # Удаляем исходные категориальные колонки и объединяем с OHE
    df_encoded = df.drop(columns=cat_cols).join(ohe_features)
    
    # 5. Выравнивание колонок под обучающий набор
    train_columns = pipeline_artifacts['train_columns']
    X_aligned = df_encoded.reindex(columns=train_columns, fill_value=0)
    
    logging.info(f"Preprocessing completed. Features: {X_aligned.shape[1]}")
    return X_aligned
