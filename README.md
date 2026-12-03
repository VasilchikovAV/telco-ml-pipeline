# Telco Customer Churn

Модель оценивает риск оттока по сроку обслуживания, типу договора, услугам и платежам. Используется набор IBM Telco Customer Churn с данными о 7 043 клиентах.

## Результат

Итоговый HistGradientBoosting с весами классов оценен на **1 409 отложенных наблюдениях**.

| F1 класса оттока | ROC-AUC | Recall | Precision |
| ---: | ---: | ---: | ---: |
| **0,631** | 0,842 | 0,786 | 0,527 |

При пороге 0,5 модель обнаружила **294 из 374** случаев оттока. В группу риска также попали 264 клиента, которые остались. [Отчет контрольного запуска](reports/verification.md)

![ROC-кривая, PR-кривая и матрица ошибок на отложенной выборке](artifacts/test_quality.png)

## Как выбран пайплайн

1. В тестовую выборку выделено 20% данных с сохранением доли оттока. На остальных 5 634 клиентах сравнивались DummyClassifier, логистическая регрессия, случайный лес и HistGradientBoosting. Для трех последних гиперпараметры подбирались через GridSearchCV на пяти стратифицированных фолдах по F1 класса оттока.
2. Для выбранного бустинга средний F1 на фолдах составил **0,639** с весами классов, **0,627** со SMOTENC и **0,585** без балансировки. Добавление интервалов `tenure` снизило F1 до 0,633. В итоговой модели используются веса классов и исходные признаки.
3. Предобработка и модель объединены в одном пайплайне. Входной `TotalCharges` приводится к числу, а пропуск заполняется медианой обучающих данных. Преобразования обучаются внутри каждого обучающего фолда. Готовая модель принимает 19 исходных полей.

Оценка качества относится к случайному разбиению одного набора. Перенос во времени и эффект кампаний удержания требуют отдельных данных. [Исследовательский ноутбук](notebooks/research.ipynb)

## Быстрый прогноз

Готовая модель находится в `artifacts/model.joblib`. Для прогноза подходит CSV или JSON. Команды PowerShell выполняются из папки проекта. Проверено на Python 3.12.14.

~~~powershell
py -3.12 -m venv .venv
$pythonExe = '.\.venv\Scripts\python.exe'
& $pythonExe -m pip install -r requirements.txt

$runDir = Join-Path ([System.IO.Path]::GetTempPath()) 'telco-churn-ml-pipeline'
& $pythonExe -m telco_churn.predict --input examples/input.json --output (Join-Path $runDir 'predictions.json')
Get-Content -LiteralPath (Join-Path $runDir 'predictions.json')
~~~

Результат содержит поля `probability_churn` и `predicted_churn`. Для второй записи из примера модель возвращает значение около 0,90639 и класс 1. При готовом окружении укажите путь к его интерпретатору в `$pythonExe`. [Формат входа](data/README.md) · [Пример результата](artifacts/example_predictions.json)

Пример с пробелом в `TotalCharges` можно проверить отдельной командой в том же окне.

~~~powershell
& $pythonExe -m telco_churn.predict --input examples/input_missing_total_charges.json --output (Join-Path $runDir 'predictions_blank.json')
~~~

## Повторное обучение

Команда использует локальный `data/raw/Telco-Customer-Churn.csv` или скачивает его при первом запуске. Результаты записываются в папку запуска, заданную в `--out`.

~~~powershell
& $pythonExe -m telco_churn.train --download --out (Join-Path $runDir 'retrain\artifacts')
& $pythonExe -m unittest discover -s tests -v
~~~

`train` повторяет обучение выбранного бустинга. Качество оценивается на пяти фолдах обучающей выборки и на отложенной тестовой выборке. Ключ `--search` запускает подбор для трех семейств моделей. Эксперименты со SMOTENC и интервалами `tenure` сохранены в ноутбуке. Ноутбук выполнен со scikit-learn 1.6.1, а CLI и готовая модель проверены со scikit-learn 1.8.0. [Сверка результатов](reports/verification.md)

## Запуск исследовательского ноутбука

Откройте [ноутбук](notebooks/research.ipynb) в отдельном сеансе Colab. Первая кодовая ячейка устанавливает версии библиотек эксперимента, включая scikit-learn 1.6.1 и imbalanced-learn для SMOTENC. После установки запустите остальные ячейки по порядку. Ноутбук читает CSV из репозитория IBM и сохраняет результаты в `/content/telco_churn_artifacts`.

Данные опубликованы IBM. [Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
