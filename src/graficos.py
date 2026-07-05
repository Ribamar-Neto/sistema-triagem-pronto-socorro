import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def gerar_graficos(resultados, pasta="graficos"):
    os.makedirs(pasta, exist_ok=True)
    estrategias = ['FIFO', 'Gulosa', 'A*']
    cores = ['#c0392b', '#f39c12', '#27ae60']

    fig, eixos = plt.subplots(1, len(resultados), figsize=(6 * len(resultados), 5))
    for eixo, (nome, (riscos, _series)) in zip(eixos, resultados.items()):
        valores = [riscos[e] for e in estrategias]
        barras = eixo.bar(estrategias, valores, color=cores)
        eixo.bar_label(barras, fmt='%.3g', padding=3)
        eixo.set_title(nome)
        eixo.set_ylabel("Risco acumulado total")
    fig.suptitle("Risco acumulado total por estrategia")
    fig.tight_layout()
    caminho_total = os.path.join(pasta, "comparacao_risco_total.png")
    fig.savefig(caminho_total, dpi=120)
    plt.close(fig)

    fig, eixos = plt.subplots(1, len(resultados), figsize=(6 * len(resultados), 5))
    for eixo, (nome, (_riscos, series)) in zip(eixos, resultados.items()):
        for estrategia, cor in zip(estrategias, cores):
            serie = series[estrategia]
            eixo.plot(range(len(serie)), serie, marker='o', markersize=3,
                      label=estrategia, color=cor)
        eixo.set_title(nome)
        eixo.set_xlabel("Pacientes atendidos")
        eixo.set_ylabel("Risco acumulado")
        eixo.legend()
    fig.suptitle("Evolucao do risco acumulado ao longo do atendimento")
    fig.tight_layout()
    caminho_passos = os.path.join(pasta, "risco_acumulado_por_atendimento.png")
    fig.savefig(caminho_passos, dpi=120)
    plt.close(fig)

    print(f"Graficos salvos em:\n  {caminho_total}\n  {caminho_passos}")
