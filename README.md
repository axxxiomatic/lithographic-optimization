# lithographic-optimization

Вычислительная модель фотолитографии (скалярная Аббе/SOCS в канонических
координатах, Дилл, Мак, fast-marching) + цифровой двойник участка ПП.
Валидация по шкале L1–L4: L1 тождества, L2 опубликованные агрегаты,
L3 самосогласованность/сходимость. **L4 (своя линия) отсутствует** —
утверждения о привязке к нашему процессу заблокированы.

## Запуск
    pip install -r requirements.txt
    python run_v2.py --only L2
    python run_v2.py --quick --out results/quick.json
    python run_v2.py --fine-grid --out results/fine.json --viz results/figs
    python tools/visualize.py results/fine.json results/figs
    python -m pytest -q

`run_v2.py` — единственная точка входа; `--out` пишет машинно-читаемый
снимок (config, версии, все проверки). Точные версии зависимостей
фиксируются по первому прогону: `python tools/make_lock.py`.

## Консольный протокол
stdout run_v2 — только числа (TAB): row_type, level, check_seq, leaf_seq,
kind_code, passed_code, value, reference, tol. Текстовых утверждений нет:
интерпретация по JSON-снимку и этому протоколу — оператор.
row_type: 0 лист проверки, 7 число файлов --viz, 8 код ошибки уровня, 9 сводка уровня.
kind_code: 0 identity, 1 reference, 2 convergence, 3 hypothesis, 4 observation, 5 info.
passed_code: 1 pass, 0 fail, −1 info. inf записывается как 1e300.

Графики (--viz / tools/visualize.py): level_counts.png,
tolerance_margins.png, imax_convergence.png, dose_convergence.png,
window_map_a.png, window_map_b.png (при наличии данных в снимке).

## Структура
src/core (оптика, резист, аналитика) · src/process (пресеты, стек,
источник, стенд) · src/methods (VT5, DOE, статистика, NSGA-II,
суррогат, цели, MRC, векторная чувствительность) ·
src/experiment (проверки L1/L2/L3, единый Check, отчёт, визуализация) ·
tests/ · tools/

Бэклог и реестр отозванных утверждений: BACKLOG.md (без изменений).