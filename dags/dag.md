# Описание Airflow DAG: `stayai_scoring_batch_inference`

Документ описывает структуру, логику задач, источники данных и место хранения артефактов для периодического пайплайна батч-оценок SmartScore.

---

## 1. Схема работы (Workflow Diagram)

```mermaid
graph TD
    start([Запуск DAG]) --> val_s3[validate_s3_inputs]
    val_s3 --> det_date[detect_inference_date]
    det_date --> prep[preprocess_data_task]
    prep --> run_inf[run_inference_task]
    run_inf --> save_pred[save_predictions_task]
    save_pred --> finish([Успешное завершение])
```

---

## 2. Описание задач (Tasks Description)

| Имя задачи | Тип оператора | Описание |
| :--- | :--- | :--- |
| `validate_s3_inputs` | `PythonOperator` | Проверяет существование обученной LightGBM-модели (`final_model_lgbm.joblib`) и конвейера предобработки (`preprocessing_pipeline.joblib`) в бакете S3 перед запуском основных вычислений. |
| `detect_inference_date` | `PythonOperator` | Выполняет SQL-запрос к таблице `smartscore_test_snapshot` для автоматического определения максимальной даты снимка (`snapshot_date`). Передает ее через XCom в последующие задачи. |
| `preprocess_data_task` | `PythonOperator` | Загружает сырые данные из PostgreSQL, скачивает пайплайн предобработки с S3, выполняет очистку цен, обработку пропущенных значений, расчет текстовых длин, кодирование категорий с помощью sklearn `OneHotEncoder` и сохраняет промежуточные результаты в `/tmp`. |
| `run_inference_task` | `PythonOperator` | Загружает модель LightGBM Classifier из S3, считывает предобработанные данные с воркера, выполняет скоринг объявлений (предсказание вероятностей спроса) и бинаризует их по оптимальному порогу **0.63**. |
| `save_predictions_task` | `PythonOperator` | Реализует **идемпотентность**: сначала удаляет старые прогнозы в таблице `public.smartscore_predict` за целевую дату, после чего записывает новые оценки и очищает временные локальные файлы. |

---

## 3. Источники данных и место хранения артефактов

* **Источник сырых данных:** PostgreSQL, таблица `final_project.smartscore_test_snapshot`.
* **База данных прогнозов (приемник):** PostgreSQL, таблица `public.smartscore_predict` для сохранения результатов инференса.
* **Хранилище артефактов:** S3-совместимое Object Storage.
  * Путь к модели: `s3://<bucket-name>/final_model_lgbm.joblib`
  * Путь к препроцессору: `s3://<bucket-name>/preprocessing_pipeline.joblib`