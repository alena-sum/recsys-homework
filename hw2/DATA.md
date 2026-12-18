Бобровская Алёна Сергеевна

Датасет: https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0

Файл `zen_dataset.tar.gz` содержит `user_ratings.gz` (CSV с ID пользователей
и словарями trainRatings, testRatings) и `item_meta.gz` (CSV с ID материалов,
заголовками и текстами). Оценки 0 и 1 берём из архива. Исходный testRatings
остаётся для итоговой оценки, trainRatings делится по хешу. Детали в ноутбуке.

Из корня репозитория:

```bash
cd hw2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook experiments.ipynb
```

Можно скачать архив вручную в `data/zen_dataset.tar.gz` или положить в папку
загрузок под исходным именем. Тогда ноутбук использует локальный файл,
иначе попробует скачать архив по ссылке из задания. Извлечённые файлы
лежат в `data/raw/`. Данные, кеши, окружение и веса моделей не публикуются.
