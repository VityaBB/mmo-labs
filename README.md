# MMO Labs — методы машинного обучения

Лабораторные работы по дисциплине **«Методы машинного обучения»** (БГУИР, ФКСиС, «Программная инженерия», 4 курс, 2026).

В репозитории — **8 лабораторных работ (10 ноутбуков)**: все выполнены, содержат код, выводы, графики и отчёты PDF. Работы покрывают путь от подготовки данных и классического ML до нейронных сетей и оптимизаторов, часть алгоритмов реализована с нуля.

**Стек:** Python 3.9+, NumPy, Pandas, Matplotlib, Seaborn, SciPy, scikit-learn, TensorFlow/Keras, Jupyter Notebook.

## Лабораторные работы

| № | Тема | Что сделано | Ключевой результат |
|---|------|-------------|--------------------|
| 1 | Основы Python (3 части) | Строки, списки, словари, кортежи, множества; функции и рекурсия; ООП, классы, исключения | 3 ноутбука с 17+ решёнными задачами и отчётами |
| 2 | EDA и подготовка данных | Датасет Car Price (205 × 26): пропуски, выбросы по IQR, 5 новых признаков, OHE + бинаризация, StandardScaler / MinMaxScaler, 6 графиков | 186 наблюдений, 42 признака, 0 пропусков и выбросов; анализ корреляций (curbweight—price r = 0.835) |
| 3 | Градиентный спуск | Свои пакетный GD и SGD для линейной регрессии, подбор learning rate, проверка границы η < 2/L, L2-регуляризация (20 значений λ) | Совпадение с OLS/sklearn до 1.6e-8; GD — 52 итерации; лучшее λ = 0.695 (MSE test 0.01817); совпадение с Ridge до 7e-8 |
| 4 | Бинарная классификация | Bank Loan Defaulter (1150 → 700 строк), исключена утечка `debtinc`, логистическая регрессия, SVM (RBF), CART, GridSearchCV + 5-fold stratified CV | Лучшая модель — логистическая регрессия: accuracy 0.824, F1 0.641, ROC-AUC 0.861 |
| 5 | Дерево решений CART с нуля | Критерий Джини, прирост информации, 4 критерия остановки, поиск порога, accuracy; сверка с `DecisionTreeClassifier` | Полное совпадение со sklearn: 15 узлов, глубина 3, 0 различий в прогнозах; accuracy test 0.7476 |
| 6 | Ансамбли: градиентный бустинг | Базовая модель, GridSearchCV (27 комбинаций), анализ `learning_rate` × `n_estimators`, важность признаков | Default: accuracy 0.8143 / F1 0.6389 → tuned: 0.8286 / 0.6571; топ-признаки: debtinc (0.248), employ (0.204) |
| 7 | Кластеризация | Penguins (344 → 340), стандартизация, PCA (88.45% дисперсии), k-means, Ward, DBSCAN, подбор k и eps | Silhouette: k-means 0.451, Ward 0.456, DBSCAN 0.497 (шум 12.6%); ARI k-means/Ward 0.795, k-means/DBSCAN 0.878 |
| 8 | CNN для CIFAR-10 + оптимизаторы | Базовая и улучшенная CNN (BatchNorm, 3 свёрточных блока, Dropout), матрица путаницы, фильтры первого слоя; с нуля на NumPy: Adam, AdamW, AMSGrad, Adamax, AdaDelta | Базовая CNN 77.51% → улучшенная 79.17% (macro-F1 0.7888) при 668k параметров против 1.12M |

## Структура

```
mmo-labs/
├── lab1/                 # Основы Python (3 части)
│   ├── part1/            # notebook.ipynb + report.pdf
│   ├── part2/
│   └── part3/
├── lab2/                 # EDA и подготовка данных
│   ├── notebook.ipynb
│   ├── main.py           # скрипт с GUI-просмотрщиком графиков
│   ├── scrap price.csv
│   ├── figures/
│   └── report.pdf
├── lab3/                 # Градиентный спуск (GD, SGD, L2)
├── lab4/                 # Бинарная классификация
├── lab5/                 # Дерево решений CART с нуля
├── lab6/                 # Градиентный бустинг
├── lab7/                 # Кластеризация (k-means, Ward, DBSCAN)
├── lab8/                 # CNN для CIFAR-10 + оптимизаторы на NumPy
├── LICENSE
└── README.md
```

В каждой папке `lab*` лежат `notebook.ipynb` (выполненный ноутбук с выводами), `report.pdf` (отчёт) и README с описанием работы. В lab3–lab7 также сохранены графики в `figures/`, в lab4–lab7 — используемые CSV-датасеты (Bankloan.csv, penguins.csv).

## Запуск

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install numpy pandas matplotlib seaborn scipy scikit-learn jupyter
jupyter notebook
```

- **lab2:** `python main.py` (рядом лежит `scrap price.csv`, графики сохраняются в `figures/`), либо `notebook.ipynb`.
- **lab3–lab7:** открыть `notebook.ipynb` в Jupyter; данные лежат рядом.
- **lab8:** нужен TensorFlow (`pip install tensorflow`); ноутбук рассчитан на Google Colab (обучение CNN на CPU занимает ~7–13 минут на модель).

## Примечания

- Датасеты lab2–lab7 небольшие и включены в репозиторий; CIFAR-10 для lab8 загружается автоматически через `keras.datasets.cifar10`.
- Лекционные материалы и архивы не включены.
- Отчёты PDF — итоговые версии, ноутбуки — с выполненными ячейками и сохранёнными выводами.

## Автор

**Бубич Виктор Александрович**  
БГУИР, ФКСиС, «Программная инженерия», 2023–2027  
GitHub: [@VityaBB](https://github.com/VityaBB) · Email: bubichviktor@gmail.com
