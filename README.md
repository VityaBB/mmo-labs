# MLM Labs — методы машинного обучения

Лабораторные работы по дисциплине **«Методы машинного обучения»** (БГУИР, ФКСиС, «Программная инженерия», 4 курс, 2026).

В репозитории — **9 лабораторных работ (11 ноутбуков)**: все выполнены, содержат код, выводы, графики и отчёты PDF. Работы покрывают путь от подготовки данных и классического ML до нейронных сетей, генеративно-состязательных сетей и оптимизаторов, часть алгоритмов реализована с нуля.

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
| 9 | GAN: генерация MNIST (DCGAN) | Генератор (Conv2DTranspose, BatchNorm, ReLU, tanh) и дискриминатор (Conv2D stride 2, LeakyReLU, Dropout), два GradientTape, BCE(from_logits) + Adam; IS и FID (InceptionV3), сетки real vs fake, гистограммы яркости и попиксельного среднего; 26 конфигураций: архитектура, LSGAN/WGAN/WGAN-GP/Hinge, гиперпараметры и G:D | Базовый DCGAN (30 эпох): IS 2.301 ± 0.067 (реальные 2.486 ± 0.066), FID 38.24, mode collapse к 1/4/7/9; лучший FID 19.22 у G:D = 2:1, Hinge 22.35, LSGAN 22.56; лучший IS 2.461 у WGAN (FID 150.84) |

## Структура

```
mmo-labs/
├── lab1/                 # Основы Python (3 части)
│   ├── part1/            # notebook.ipynb + report.pdf
│   ├── part2/
│   ├── part3/
│   └── README.md
├── lab2/                 # EDA и подготовка данных
├── lab3/                 # Градиентный спуск (GD, SGD, L2)
├── lab4/                 # Бинарная классификация
├── lab5/                 # Дерево решений CART с нуля
├── lab6/                 # Градиентный бустинг
├── lab7/                 # Кластеризация (k-means, Ward, DBSCAN)
├── lab8/                 # CNN для CIFAR-10 + оптимизаторы на NumPy
├── lab9/                 # GAN (MNIST, DCGAN): IS/FID и эксперименты
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

В каждой папке `lab*` лежат только `notebook.ipynb` (выполненный ноутбук с выводами), `report.pdf` (отчёт) и `README.md` с описанием работы; в `lab1` ноутбуки и отчёты разложены по подпапкам `part1`–`part3`.

## Запуск

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

- **lab1–lab7:** открыть `notebook.ipynb` в Jupyter; ноутбуки сохранены с выполненными ячейками и выводами.
- **lab8:** нужен TensorFlow (`pip install tensorflow`); ноутбук рассчитан на Google Colab (обучение CNN на CPU занимает ~7–13 минут на модель).
- **lab9:** нужен TensorFlow (`pip install tensorflow`, желательно GPU); ноутбук выполнен в Google Colab на GPU T4 (полный прогон — около 2 часов: 30 эпох базового DCGAN + 26 конфигураций экспериментов). Для быстрой проверки кода предусмотрен режим `QUICK_RUN = True`.

## Примечания

- В репозитории хранятся только ноутбуки, отчёты и README. Датасеты lab2–lab7 (`scrap price.csv`, `Bankloan.csv`, `penguins.csv`) в репозиторий не входят — для повторного запуска ноутбуков их нужно положить рядом с ноутбуком. CIFAR-10 для lab8 и MNIST для lab9 загружаются автоматически через `keras.datasets`; веса `InceptionV3` для IS/FID в lab9 также скачиваются автоматически при первом запуске.
- Лекционные материалы и архивы не включены.
- Отчёты PDF — итоговые версии, ноутбуки — с выполненными ячейками и сохранёнными выводами.

## Автор

**Бубич Виктор Александрович**  
БГУИР, ФКСиС, «Программная инженерия», 2023–2027  
GitHub: [@VityaBB](https://github.com/VityaBB) · Email: bubichviktor@gmail.com
