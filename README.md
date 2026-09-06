# StayAI: SmartScore — ML-сервис скоринга и прогнозирования спроса на аренду жилья

Проект посвящен разработке и автоматизации системы машинного обучения **SmartScore** для сервиса аренды жилья StayAI. Система выявляет объявления с высоким потенциалом спроса (`is_high_demand`) и помогает оптимизировать поисковую выдачу, пессимизируя неактивные или малопривлекательные листинги.

Особое внимание уделено решению проблемы **«холодного старта»** для новых объявлений, обработке пропусков и выбросов, оптимизации порога классификации и построению отказоустойчивого периодического batch-инференса в **Apache Airflow**.

---

## 1. Стек технологий

* **ML / Data Science:** Python, LightGBM, Optuna, Scikit-learn, Pandas, NumPy, SHAP
* **Data Engineering & MLOps:** Apache Airflow, PostgreSQL, S3 / Yandex Object Storage, Joblib
* **Качество и валидация:** Time-based validation, ROC-AUC, PR-AUC, F1-Score (оптимизация порога)

---

## 2. Архитектура сервиса и пайплайн инференса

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

## 3. Структура проекта

```text
├── dags/
│   ├── stayai_scoring_dag.py     # Определение Airflow DAG для периодического пакетного инференса
│   ├── s3_utils.py               # Утилиты валидации и загрузки артефактов из S3
│   ├── db_utils.py               # Работа с базой данных: чтение снапшотов и сохранение прогнозов
│   ├── preprocess.py             # Модуль предобработки признаков
│   ├── inference.py              # Модуль инференса и бинаризации предсказаний по порогу
│   └── dag.md                    # Подробное описание графа задач Airflow
├── models/
│   ├── preprocessing_pipeline.joblib # Сериализованный конвейер предобработки
│   └── final_model_lgbm.joblib   # Обученная модель градиентного бустинга LightGBM
├── notebooks/
│   ├── 1_eda_and_preprocessing.ipynb # Исследовательский анализ данных, генерация признаков и пайплайн
│   └── 2_modeling_and_validation.ipynb # Подбор гиперпараметров (Optuna), валидация и SHAP-анализ
├── .env.example                  # Шаблон конфигурации переменных окружения
├── requirements.txt              # Список зависимостей проекта
└── README.md                     # Документация проекта
```

---

## 4. Результаты моделирования

1. **Модель:** Градиентный бустинг **LightGBM Classifier**, настроенный с помощью байесовской оптимизации (Optuna).
2. **Оптимизация порога:** Порог отсечения вероятности настроен на значение **0.63** для максимизации $F_1$-score на несбалансированных данных.
3. **Ключевые факторы спроса (SHAP):**
   * Ценовое позиционирование относительно средних цен в локации.
   * Полнота и качество описания объявления, количество фотографий и удобств.
   * Скорость и процент подтверждения бронирований арендодателем.

---

## 5. Установка и запуск

### 5.1. Локальная разработка и запуск ноутбуков

1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/your-username/stayai_diplom.git
   cd stayai_diplom
   ```

2. Создайте и активируйте виртуальное окружение:
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Установите зависимости:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### 5.2. Настройка конфигурации (.env)

Скопируйте `.env.example` в `.env` и укажите параметры подключения к вашим инстансам PostgreSQL и S3:

```bash
cp .env.example .env
```

### 5.3. Запуск Airflow DAG

1. Разместите содержимое папки `dags/` в директории DAGs вашего инстанса Apache Airflow.
2. Настройте Connections в Airflow:
   * `stayai_postgres` — подключение к PostgreSQL.
   * `stayai_s3` — подключение к S3 / Object Storage.
3. Запустите DAG `stayai_scoring_batch_inference` вручную или по расписанию.