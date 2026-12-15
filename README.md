# StayAI: SmartScore — Сервис скоринга и прогнозирования спроса на аренду жилья

Проект посвящен разработке и автоматизации системы машинного обучения **SmartScore** для сервиса аренды недвижимости StayAI. Система выполняет скоринг объявлений (`is_high_demand`) для ранжирования поисковой выдачи и выявления неактивных листингов.

Реализована обработка проблемы «холодного старта» для новых объявлений, очистка аномалий, оптимизация порога классификации и построение регулярного пакетного инференса в **Apache Airflow**.

---

## 1. Стек технологий

* **Data Science / ML:** Python, LightGBM, Optuna, Scikit-learn, Pandas, NumPy, SHAP
* **Data Engineering & MLOps:** Apache Airflow, PostgreSQL, S3 (Object Storage), Joblib
* **Метрики качества:** Time-based validation, ROC-AUC, PR-AUC, F1-Score

---

## 2. Архитектура сервиса

```mermaid
graph TD
    subgraph S3_Storage ["S3 Object Storage"]
        model[final_model_lgbm.joblib]
        preproc[preprocessing_pipeline.joblib]
    end

    subgraph Postgres ["PostgreSQL"]
        raw_data[(smartscore_test_snapshot)]
        predictions[(smartscore_predict)]
    end

    subgraph Airflow_DAG ["Airflow DAG: stayai_scoring_batch_inference"]
        val_s3[1. validate_s3_inputs]
        det_date[2. detect_inference_date]
        prep[3. preprocess_data_task]
        run_inf[4. run_inference_task]
        save_pred[5. save_predictions_task]
    end

    model -.-> val_s3
    preproc -.-> val_s3
    raw_data --> prep
    preproc --> prep
    prep --> run_inf
    model --> run_inf
    run_inf --> save_pred
    save_pred --> predictions
```

---

## 3. Структура репозитория

```text
├── dags/
│   ├── stayai_scoring_dag.py     # Airflow DAG для ежемесячного пакетного инференса
│   ├── s3_utils.py               # Модуль валидации и загрузки артефактов из S3
│   ├── db_utils.py               # Модуль взаимодействия с базой данных PostgreSQL
│   ├── preprocess.py             # Конвейер очистки и предобработки признаков
│   ├── inference.py              # Модуль инференса и бинаризации предсказаний
│   └── dag.md                    # Техническое описание графа задач Airflow
├── models/
│   ├── preprocessing_pipeline.joblib # Сериализованный пайплайн предобработки
│   └── final_model_lgbm.joblib   # Обученная модель LightGBM
├── notebooks/
│   ├── 1_eda_and_preprocessing.ipynb # Исследовательский анализ и подготовка признаков
│   └── 2_modeling_and_validation.ipynb # Обучение, подбор гиперпараметров (Optuna), SHAP
├── .env.example                  # Шаблон переменных окружения
├── requirements.txt              # Список зависимостей Python
└── README.md                     # Документация проекта
```

---

## 4. Результаты моделирования

1. **Модель:** LightGBM Classifier с байесовской оптимизацией гиперпараметров (Optuna).
2. **Метрики на отложенной тестовой выборке (72 817 объектов):** **ROC-AUC = 0.9822**, **PR-AUC = 0.7280**, **F1 = 0.6841** (более чем в 3 раза выше линейного baseline с F1 = 0.2133).
3. **Порог классификации:** Порог отсечения вероятностей настроен на значение **0.63** для максимизации F1-меры при дисбалансе классов — модель выявляет около 80% объектов с высоким потенциалом спроса до накопления годовой статистики.
4. **Ключевые факторы спроса (SHAP):**
   * Отношение цены объекта к средней стоимости в локации.
   * Количество фотографий, удобств и длина описания.
   * Скорость и процент подтверждения бронирований владельцем.

---

## 5. Установка и запуск

### 5.1. Локальная среда

1. Клонирование репозитория:
   ```bash
   git clone git@github.com:goskom030-git/stayai-ml-service.git
   cd stayai-ml-service
   ```

2. Настройка виртуального окружения:
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\Activate.ps1
   # Linux / macOS
   source venv/bin/activate
   ```

3. Установка зависимостей:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### 5.2. Конфигурация (.env)

Создайте файл `.env` на основе шаблона `.env.example` и укажите параметры доступа к PostgreSQL и S3:

```bash
cp .env.example .env
```

### 5.3. Запуск пайплайна в Airflow

1. Скопируйте содержимое директории `dags/` в директорию DAGs инстанса Apache Airflow.
2. Настройте Connections:
   * `stayai_postgres` — подключение к PostgreSQL.
   * `stayai_s3` — подключение к S3 / Object Storage.
3. Запустите DAG `stayai_scoring_batch_inference`.