# -*- coding: utf-8 -*-
"""
Лабораторная работа 2
Разведочный и предиктивный анализ данных:
импорт и подготовка данных, обработка пропусков и выбросов,
генерация признаков, кодирование, масштабирование.
GUI-просмотрщик графиков (tkinter + matplotlib) + сохранение в PNG.
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# ============================================================
# 1. ИМПОРТ И ПОДГОТОВКА ДАННЫХ
# ============================================================

# Папка, где лежит этот скрипт
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / 'scrap price.csv'

print(f"Рабочая директория: {os.getcwd()}")
print(f"Ищу файл: {CSV_PATH}")

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Файл 'scrap price.csv' не найден.\n"
        f"Ожидался по пути: {CSV_PATH}\n"
        f"Положите CSV рядом с main.py."
    )

df = pd.read_csv(CSV_PATH)

# ID и name — идентификаторы, а не признаки: убираем их из анализа
df = df.drop(columns=[c for c in ('ID', 'name') if c in df.columns])
print(f"Исходные данные: {df.shape[0]} строк, {df.shape[1]} столбцов")

# --- Проверка и заполнение пропусков ---
missing_before = df.isna().sum()
print(f"Пропуски до обработки: {int(missing_before.sum())}")


def fill_missing(frame):
    """Числовые пропуски — медианой, категориальные — модой."""
    frame = frame.copy()
    for col in frame.select_dtypes(include=[np.number]).columns:
        if frame[col].isna().any():
            frame[col] = frame[col].fillna(frame[col].median())
    for col in frame.select_dtypes(include=['object']).columns:
        if frame[col].isna().any():
            frame[col] = frame[col].fillna(frame[col].mode().iloc[0])
    return frame


df = fill_missing(df)
print(f"Пропуски после обработки: {int(df.isna().sum().sum())}")

# --- Очистка от выбросов (метод IQR) ---
# Ключевые признаки: строки-выбросы удаляем.
outlier_drop_cols = ['price', 'horsepower', 'enginesize', 'curbweight']
# Вторичные непрерывные признаки: значения ограничиваем границами IQR,
# чтобы не терять строки целиком.
outlier_clip_cols = ['wheelbase', 'carlength', 'carwidth', 'carheight',
                     'boreratio', 'stroke', 'compressionratio', 'peakrpm',
                     'citympg', 'highwaympg']
outlier_check_cols = outlier_drop_cols + outlier_clip_cols


def iqr_bounds(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def count_outliers(frame, col):
    lower, upper = iqr_bounds(frame[col])
    return int(((frame[col] < lower) | (frame[col] > upper)).sum())


df_clean = df.copy()

# Удаляем строки, пока выбросы по ключевым признакам не исчезнут:
# после удаления квартили пересчитываются, поэтому одного прохода мало.
removed_total = 0
for _ in range(10):
    rows_before = len(df_clean)
    mask = pd.Series(False, index=df_clean.index)
    for col in outlier_drop_cols:
        lower, upper = iqr_bounds(df_clean[col])
        mask |= (df_clean[col] < lower) | (df_clean[col] > upper)
    df_clean = df_clean[~mask].copy()
    if len(df_clean) == rows_before:
        break
    removed_total += rows_before - len(df_clean)

# Ограничиваем (winsorization) значения вторичных непрерывных признаков
for _ in range(10):
    changed = False
    for col in outlier_clip_cols:
        lower, upper = iqr_bounds(df_clean[col])
        clipped = df_clean[col].clip(lower, upper)
        if not clipped.equals(df_clean[col]):
            df_clean[col] = clipped
            changed = True
    if not changed:
        break

remaining_outliers = {col: count_outliers(df_clean, col) for col in outlier_check_cols}
print(f"Удалено строк с выбросами: {removed_total} (осталось {len(df_clean)})")
print(f"Осталось выбросов (IQR): {sum(remaining_outliers.values())}")
assert sum(remaining_outliers.values()) == 0, "Выбросы не устранены"
assert df_clean.isna().sum().sum() == 0, "После очистки остались пропуски"

# --- Генерация признаков ---
CYLINDERS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
             'six': 6, 'eight': 8, 'twelve': 12}

df_feat = df_clean.copy()
df_feat['cylinders'] = df_feat['cylindernumber'].map(CYLINDERS)
if df_feat['cylinders'].isna().any():
    unknown = sorted(df_feat.loc[df_feat['cylinders'].isna(), 'cylindernumber'].unique())
    raise ValueError(f"Неизвестное число цилиндров: {unknown}")
df_feat = df_feat.drop(columns=['cylindernumber'])

df_feat['power_to_weight'] = df_feat['horsepower'] / df_feat['curbweight']
df_feat['engine_per_cylinder'] = df_feat['enginesize'] / df_feat['cylinders']
df_feat['avg_mpg'] = (df_feat['citympg'] + df_feat['highwaympg']) / 2
df_feat['car_volume'] = df_feat['carlength'] * df_feat['carwidth'] * df_feat['carheight']
df_feat['hp_per_liter'] = df_feat['horsepower'] / df_feat['enginesize']

new_features = ['power_to_weight', 'engine_per_cylinder', 'avg_mpg',
                'car_volume', 'hp_per_liter']
print(f"Сгенерировано новых признаков: {len(new_features)} -> {new_features}")

# --- Кодирование категориальных признаков ---
nominal_cols = ['fueltypes', 'aspiration', 'doornumbers', 'carbody',
                'drivewheels', 'enginelocation', 'enginetype', 'fuelsystem']
# dtype=float: иначе pandas 2.x создаёт bool-колонки, которые выпадают
# из select_dtypes(include=[np.number]) при масштабировании.
df_encoded = pd.get_dummies(df_feat, columns=nominal_cols,
                            drop_first=True, dtype=float)
print(f"После OHE-кодирования: {df_encoded.shape[1]} признаков")

# --- Бинаризация ---
median_hp = df_encoded['horsepower'].median()
df_encoded['high_power'] = (df_encoded['horsepower'] > median_hp).astype(int)
median_price = df_encoded['price'].median()
# expensive_car — метка, производная от целевой переменной:
# оставляем её для анализа, но в матрицу признаков X не включаем.
df_encoded['expensive_car'] = (df_encoded['price'] > median_price).astype(int)

# --- Матрица признаков ---
# price — целевая переменная, expensive_car — производная от неё (утечка).
target_related = ['price', 'expensive_car']
X = df_encoded.drop(columns=target_related)
X_numeric = X.select_dtypes(include=[np.number, 'bool']).astype(float)
assert X_numeric.isna().sum().sum() == 0, "В матрице признаков есть пропуски"
print(f"Матрица признаков: {X_numeric.shape[0]} строк, {X_numeric.shape[1]} признаков")

# --- Масштабирование ---
X_standardized = pd.DataFrame(
    StandardScaler().fit_transform(X_numeric),
    columns=X_numeric.columns,
    index=X_numeric.index,
)
X_normalized = pd.DataFrame(
    MinMaxScaler().fit_transform(X_numeric),
    columns=X_numeric.columns,
    index=X_numeric.index,
)
print("Данные готовы.\n")


# ============================================================
# 2. КЛЮЧЕВЫЕ ГРАФИКИ
# ============================================================
FIG_W, FIG_H = 10.0, 7.0


def plot_boxplots_comparison():
    """1. BoxPlot: ключевые признаки до и после устранения выбросов."""
    fig, axes = plt.subplots(2, 4, figsize=(FIG_W, FIG_H))
    for i, col in enumerate(outlier_drop_cols):
        axes[0, i].boxplot(df[col].dropna())
        axes[0, i].set_title(f'{col}\nДО очистки', fontsize=9)
        axes[1, i].boxplot(df_clean[col].dropna())
        axes[1, i].set_title(f'{col}\nПОСЛЕ', fontsize=9)
    fig.suptitle('BoxPlot: устранение выбросов (IQR)', fontsize=12)
    fig.tight_layout()
    return fig


def plot_boxplots_after():
    """2. BoxPlot всех непрерывных признаков после очистки."""
    fig, axes = plt.subplots(4, 4, figsize=(FIG_W, FIG_H))
    axes = axes.flatten()
    for ax in axes:
        ax.set_visible(False)
    for ax, col in zip(axes, outlier_check_cols):
        ax.set_visible(True)
        ax.boxplot(df_clean[col])
        ax.set_title(col, fontsize=9)
    fig.suptitle('BoxPlot после очистки: выбросов не обнаружено (IQR)',
                 fontsize=12)
    fig.tight_layout()
    return fig


def plot_distributions():
    """3. Графики распределения ключевых числовых признаков."""
    dist_cols = ['price', 'horsepower', 'enginesize',
                 'curbweight', 'citympg', 'highwaympg']
    fig, axes = plt.subplots(2, 3, figsize=(FIG_W, FIG_H))
    axes = axes.flatten()
    for i, col in enumerate(dist_cols):
        axes[i].hist(df_clean[col].dropna(), bins=20, color='steelblue',
                     edgecolor='black', alpha=0.7)
        axes[i].set_title(f'Распределение {col}', fontsize=9)
        axes[i].set_ylabel('Частота', fontsize=8)
        axes[i].set_xlabel(col, fontsize=8)
    fig.suptitle('Распределения числовых признаков', fontsize=12)
    fig.tight_layout()
    return fig


def plot_correlation():
    """4. Тепловая карта корреляций числовых признаков."""
    corr = df_clean.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(FIG_W, 8.0))
    im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=9)
    ax.set_yticklabels(corr.columns, fontsize=9)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f'{corr.values[i, j]:.2f}',
                    ha='center', va='center', fontsize=9.5, color='black')
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title('Тепловая карта корреляций (после очистки)')
    fig.tight_layout()
    return fig


def plot_scaling_comparison():
    """5. Сравнение распределений до/после масштабирования."""
    sample_cols = ['horsepower', 'enginesize', 'curbweight']
    fig, axes = plt.subplots(3, 3, figsize=(FIG_W, FIG_H))
    for i, col in enumerate(sample_cols):
        axes[i, 0].hist(X_numeric[col], bins=15, color='blue',
                        alpha=0.7, edgecolor='black')
        axes[i, 0].set_title(f'{col} — исходные', fontsize=8)
        axes[i, 1].hist(X_standardized[col], bins=15, color='green',
                        alpha=0.7, edgecolor='black')
        axes[i, 1].set_title(f'{col} — StandardScaler', fontsize=8)
        axes[i, 2].hist(X_normalized[col], bins=15, color='red',
                        alpha=0.7, edgecolor='black')
        axes[i, 2].set_title(f'{col} — MinMaxScaler', fontsize=8)
    fig.suptitle('Сравнение масштабирования', fontsize=12)
    fig.tight_layout()
    return fig


def plot_missing_values():
    """6. Пропуски в данных до и после обработки."""
    missing_after = df_clean.isna().sum().reindex(missing_before.index).fillna(0)
    labels = list(missing_before.index)
    x = np.arange(len(labels))
    width = 0.4

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.bar(x - width / 2, missing_before.values, width,
           label='До обработки', color='indianred')
    ax.bar(x + width / 2, missing_after.values, width,
           label='После обработки', color='seagreen')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel('Количество пропусков')
    ax.set_ylim(0, max(1.0, float(missing_before.max()) * 1.2))
    ax.legend()

    total_before = int(missing_before.sum())
    total_after = int(missing_after.sum())
    ax.set_title(f'Пропуски в данных: до — {total_before}, '
                 f'после — {total_after}', fontsize=12)
    if total_before == 0 and total_after == 0:
        ax.text(0.5, 0.5, 'Пропусков не обнаружено',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=14, color='#2e7d32')
    fig.tight_layout()
    return fig


# Реестр графиков (имя, функция, имя_файла_по_умолчанию)
PLOTS = [
    ("1. BoxPlot: выбросы (до/после)",         plot_boxplots_comparison, "01_boxplots.png"),
    ("2. BoxPlot: все признаки после очистки", plot_boxplots_after,      "02_boxplots_after.png"),
    ("3. Распределения признаков",             plot_distributions,       "03_distributions.png"),
    ("4. Тепловая карта корреляций",           plot_correlation,         "04_correlation.png"),
    ("5. Сравнение масштабирования",           plot_scaling_comparison,  "05_scaling.png"),
    ("6. Пропуски данных (до/после)",          plot_missing_values,      "06_missing.png"),
]


# ============================================================
# 3. GUI
# ============================================================
class PlotViewer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ЛР2 — разведочный анализ данных")
        self.geometry("1280x820")
        self.minsize(1000, 650)

        self.current_index = 0
        self.canvas = None
        self.toolbar = None
        self.current_fig = None

        # Каталог по умолчанию для сохранения
        self.save_dir = str(BASE_DIR)

        # Корректное завершение
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_ui()
        self.show_plot(0)

    def _build_ui(self):
        # Статус-бар пакуем первым, иначе правая панель (expand=True)
        # перекрывает его и горизонтальный скроллбар.
        self.status = tk.Label(self, text="", anchor='w',
                               bg='#e0e0e0', font=('Arial', 9))
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

        # ---------------- Левая панель ----------------
        left = tk.Frame(self, width=280, bg='#f0f0f0')
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        tk.Label(left, text="Графики", bg='#f0f0f0',
                 font=('Arial', 12, 'bold')).pack(side=tk.TOP, pady=(10, 5))

        # --- Навигация ---
        nav = tk.Frame(left, bg='#f0f0f0')
        nav.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(6, 2))
        tk.Button(nav, text="← Назад", command=self.prev_plot,
                  width=12).pack(side=tk.LEFT)
        tk.Button(nav, text="Вперёд →", command=self.next_plot,
                  width=12).pack(side=tk.RIGHT)

        # --- Сохранение ---
        tk.Label(left, text="Сохранение", bg='#f0f0f0',
                 font=('Arial', 10, 'bold')).pack(side=tk.TOP, pady=(12, 2))

        tk.Button(left, text="Сохранить график (Ctrl+S)",
                  command=self.save_current_plot,
                  bg='#5cb85c', fg='white',
                  font=('Arial', 10)).pack(side=tk.TOP, fill=tk.X, padx=8, pady=3)

        tk.Button(left, text="Сохранить все (Ctrl+Shift+S)",
                  command=self.save_all_plots,
                  bg='#0275d8', fg='white',
                  font=('Arial', 10)).pack(side=tk.TOP, fill=tk.X, padx=8, pady=3)

        tk.Button(left, text="Выбрать папку...",
                  command=self.choose_save_dir,
                  font=('Arial', 10)).pack(side=tk.TOP, fill=tk.X, padx=8, pady=3)

        self.dir_label = tk.Label(left, text=f"Папка: {self.save_dir}",
                                  bg='#f0f0f0', fg='#555',
                                  font=('Arial', 8), wraplength=260,
                                  justify='left')
        self.dir_label.pack(side=tk.TOP, fill=tk.X, padx=8, pady=(2, 10))

        tk.Button(left, text="Закрыть", command=self.on_close,
                  bg='#d9534f', fg='white',
                  font=('Arial', 10, 'bold')
                  ).pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(0, 10))

        # Список графиков пакуем последним: он занимает оставшееся место
        # между заголовком и блоком кнопок.
        self.listbox = tk.Listbox(left, font=('Arial', 10),
                                  selectmode=tk.SINGLE, activestyle='none')
        for name, _, _ in PLOTS:
            self.listbox.insert(tk.END, name)
        self.listbox.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=5)
        self.listbox.bind('<<ListboxSelect>>', self._on_select)
        self.listbox.selection_set(0)

        # ---------------- Правая панель ----------------
        right = tk.Frame(self, bg='white')
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.title_label = tk.Label(right, text="", bg='white',
                                    font=('Arial', 12, 'bold'))
        self.title_label.pack(side=tk.TOP, fill=tk.X, pady=6)

        # Панель инструментов matplotlib — отдельный фрейм внизу
        self.toolbar_frame = tk.Frame(right, bg='white')
        self.toolbar_frame.pack(side=tk.BOTTOM, fill=tk.X)

        container = tk.Frame(right, bg='white')
        container.pack(fill=tk.BOTH, expand=True)

        self.canvas_frame = tk.Frame(container, bg='white')
        self.canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ---------------- Горячие клавиши ----------------
        self.bind('<Left>',  lambda e: self.prev_plot())
        self.bind('<Right>', lambda e: self.next_plot())
        self.bind('<Escape>', lambda e: self.on_close())
        self.bind('<Control-s>',       lambda e: self.save_current_plot())
        self.bind('<Control-Shift-S>', lambda e: self.save_all_plots())
        self.bind('<Control-Shift-s>', lambda e: self.save_all_plots())

    # --------------------------------------------------------
    # Навигация
    # --------------------------------------------------------
    def _on_select(self, event):
        sel = self.listbox.curselection()
        if sel:
            self.show_plot(sel[0])

    def prev_plot(self):
        self.show_plot((self.current_index - 1) % len(PLOTS))

    def next_plot(self):
        self.show_plot((self.current_index + 1) % len(PLOTS))

    def show_plot(self, index):
        self.current_index = index
        name, func, _ = PLOTS[index]

        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(index)
        self.listbox.see(index)

        self.title_label.config(text=name)
        self.status.config(text=f"График {index + 1} из {len(PLOTS)}: {name}")

        # Очистка предыдущего графика
        if self.toolbar is not None:
            self.toolbar.destroy()
            self.toolbar = None
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        if self.current_fig is not None:
            plt.close(self.current_fig)
            self.current_fig = None

        # Построение
        fig = func()
        self.current_fig = fig

        self.update_idletasks()
        w = max(self.canvas_frame.winfo_width(), 600)
        h = max(self.canvas_frame.winfo_height(), 400)

        dpi = fig.get_dpi()
        fig.set_size_inches(w / dpi, h / dpi)
        fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.draw()

        # Toolbar
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.toolbar_frame)
        self.toolbar.update()

    # --------------------------------------------------------
    # СОХРАНЕНИЕ
    # --------------------------------------------------------
    def choose_save_dir(self):
        """Выбор папки для сохранения графиков."""
        d = filedialog.askdirectory(
            title="Выберите папку для сохранения графиков",
            initialdir=self.save_dir
        )
        if d:
            self.save_dir = d
            self.dir_label.config(text=f"Папка: {self.save_dir}")
            self.status.config(text=f"Папка сохранения: {self.save_dir}")

    def _default_filename(self, index):
        """Имя файла по умолчанию для графика с данным индексом."""
        _, _, default_name = PLOTS[index]
        return os.path.join(self.save_dir, default_name)

    def save_current_plot(self):
        """Сохранить текущий график в файл."""
        if self.current_fig is None:
            messagebox.showwarning("Сохранение", "Нет графика для сохранения.")
            return

        default_path = self._default_filename(self.current_index)
        path = filedialog.asksaveasfilename(
            title="Сохранить текущий график",
            initialdir=self.save_dir,
            initialfile=os.path.basename(default_path),
            defaultextension=".png",
            filetypes=[
                ("PNG изображение", "*.png"),
                ("JPEG изображение", "*.jpg"),
                ("PDF документ",    "*.pdf"),
                ("SVG вектор",      "*.svg"),
                ("Все файлы",       "*.*"),
            ]
        )
        if not path:
            return  # пользователь отменил

        try:
            # Сохраняем в высоком качестве
            self.current_fig.savefig(path, dpi=200, bbox_inches='tight',
                                     facecolor='white')
            self.status.config(text=f"Сохранено: {path}")
            print(f"Сохранено: {path}")
            messagebox.showinfo("Сохранение",
                                f"График сохранён:\n{path}")
        except Exception as e:
            messagebox.showerror("Ошибка сохранения",
                                 f"Не удалось сохранить файл:\n{e}")

    def save_all_plots(self):
        """Сохранить все графики в выбранную папку."""
        d = filedialog.askdirectory(
            title="Папка для сохранения всех графиков",
            initialdir=self.save_dir
        )
        if not d:
            return
        self.save_dir = d
        self.dir_label.config(text=f"Папка: {self.save_dir}")

        saved = []
        errors = []
        for name, func, default_name in PLOTS:
            try:
                # Строим фигуру отдельно (не трогая текущий canvas)
                fig = func()
                out_path = os.path.join(self.save_dir, default_name)
                fig.savefig(out_path, dpi=200, bbox_inches='tight',
                            facecolor='white')
                plt.close(fig)
                saved.append(out_path)
                print(f"Сохранено: {out_path}")
            except Exception as e:
                errors.append(f"{name}: {e}")

        if saved:
            msg = "Сохранены файлы:\n" + "\n".join(
                os.path.basename(p) for p in saved)
            if errors:
                msg += "\n\nОшибки:\n" + "\n".join(errors)
            self.status.config(
                text=f"Сохранено {len(saved)} из {len(PLOTS)} графиков "
                     f"в {self.save_dir}")
            messagebox.showinfo("Сохранение всех графиков", msg)
        else:
            messagebox.showerror("Ошибка",
                                 "Не удалось сохранить ни одного графика.")

    # --------------------------------------------------------
    # ЗАКРЫТИЕ
    # --------------------------------------------------------
    def on_close(self):
        """Корректное завершение приложения."""
        print("Закрытие приложения...")
        try:
            if self.current_fig is not None:
                plt.close(self.current_fig)
            plt.close('all')
        except Exception:
            pass
        self.destroy()


# ============================================================
# 4. ЗАПУСК
# ============================================================
if __name__ == '__main__':
    app = PlotViewer()
    app.mainloop()
