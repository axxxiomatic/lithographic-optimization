"""Единый источник процессных констант. Раньше литералы Дилла/Мака были
размазаны по нескольким модулям, а IPC-пороги существовали в трёх копиях."""

# Дилл (65 нм): A, B в 1/мкм; C в см2/мДж
DILL_A, DILL_B, DILL_C = 0.0292, 1.3859, 0.2008

# Мак: спецификация 65 нм (пределы R(0)=Rmax+Rmin, R(1)=Rmin)
MACK_PARAMS = dict(Rmax=2704.1, Rmin=0.001, Mth=0.5, n=17.26)
EXPON_PARAMS = dict(E1=4.0, E2=-8.0, E3=3.0)

# IPC-A-600G п.2.10.1.1 (ширина) / 2.10.1.2 (зазор): k = допуск к номиналу
IPC_K = {1: 0.30, 2: 0.20, 3: 0.20}


def ipc_thresholds(ipc_class: int = 3) -> dict:
    k = IPC_K[ipc_class]
    return dict(gap_frac=1.0 - k, line_frac=1.0 - k, count_frac=1.0,
                k=k, ipc_class=ipc_class,
                source="IPC-A-600G 2.10.1.1 (width), 2.10.1.2 (spacing)")