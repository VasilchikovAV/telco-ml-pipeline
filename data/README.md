# Данные

Источник: IBM Telco Customer Churn.
Скачать CSV: python -m telco_churn.train --download.
Исходный CSV не включается в Git; локально находится в data/raw.

Train/test: 5 634 / 1 409, стратификация по Churn, random_state=42.
Для прогноза нужны 19 полей; customerID и Churn исключены из модели.

Полный список полей находится в telco_churn/features.py и artifacts/metadata.json.
Сырой TotalCharges преобразуется в число внутри сохраняемого пайплайна. Пробельные и нечисловые значения переходят в NaN и заполняются медианой обучающей части.
Примеры обычного входа и пропуска: examples/input.json, examples/input_missing_total_charges.json.

Результат: probability_churn и predicted_churn при пороге 0,5.

