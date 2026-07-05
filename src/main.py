import random

from rede_bayesiana import inferencia_condicao_paciente, ESTADOS
from a_star_search import TriagemProblem, a_star_search

VARIAVEIS = [
    'Febre',
    'Saturacao de O^2',
    'Pressao Arterial',
    'Frequencia Cardiaca',
    'Nivel de Dor',
    'Idade + Doenca Cronica'
]

# Funções auxiliares para o problema de triagem
def p_gravidade_alta(evidencia):
    resultado = inferencia_condicao_paciente.query(
        ['Gravidade'], evidence=evidencia, show_progress=False)
    return resultado.get_value(Gravidade='alta')


def criar_paciente(id, evidencia):
    return (id, p_gravidade_alta(evidencia), 0)


def risco_acumulado(problem, ordem):
    estado = problem.initial_state
    total = 0.0
    for acao in ordem:
        prox = problem.result(estado, acao)
        total += problem.action_cost(estado, acao, prox)
        estado = prox
    return total


def ordem_fifo(pacientes):
    return [id for (id, p_alta, tempo_espera) in pacientes]


def ordem_gulosa(pacientes):
    return [id for (id, p_alta, tempo_espera)
            in sorted(pacientes, key=lambda p: p[1], reverse=True)]


# Função principal para comparar as estratégias
def comparar(nome, pacientes):
    problem = TriagemProblem(pacientes)
    ordem_otima, _ = a_star_search(problem, problem.h_func)
    estrategias = {
        'FIFO': ordem_fifo(pacientes),
        'Gulosa': ordem_gulosa(pacientes),
        'A*': ordem_otima
    }
    print(f"=== {nome} ({len(pacientes)} pacientes) ===")
    riscos = {}
    for estrategia, ordem in estrategias.items():
        riscos[estrategia] = risco_acumulado(problem, ordem)
        print(f"{estrategia:8s} risco acumulado = {riscos[estrategia]:.4g}")
    minimo = min(riscos.values())
    if abs(riscos['A*'] - minimo) < 1e-6:
        print("A* produziu o menor risco acumulado.\n")
    else:
        print("ATENCAO: A* nao produziu o menor risco - revisar modelagem.\n")


# Cenários de teste
def cenario_pequeno():
    perfis = [
        {'Febre': 'Nao', 'Saturacao de O^2': 'Nao', 'Pressao Arterial': 'Nao',
         'Frequencia Cardiaca': 'Nao', 'Nivel de Dor': 'Nao', 'Idade + Doenca Cronica': 'Nao'},
        {'Febre': 'Sim', 'Saturacao de O^2': 'Nao', 'Pressao Arterial': 'Nao',
         'Frequencia Cardiaca': 'Nao', 'Nivel de Dor': 'Sim', 'Idade + Doenca Cronica': 'Nao'},
        {'Febre': 'Nao', 'Saturacao de O^2': 'Nao', 'Pressao Arterial': 'Sim',
         'Frequencia Cardiaca': 'Sim', 'Nivel de Dor': 'Nao', 'Idade + Doenca Cronica': 'Nao'},
        {'Febre': 'Sim', 'Saturacao de O^2': 'Sim', 'Pressao Arterial': 'Nao',
         'Frequencia Cardiaca': 'Nao', 'Nivel de Dor': 'Nao', 'Idade + Doenca Cronica': 'Sim'},
        {'Febre': 'Nao', 'Saturacao de O^2': 'Sim', 'Pressao Arterial': 'Sim',
         'Frequencia Cardiaca': 'Sim', 'Nivel de Dor': 'Nao', 'Idade + Doenca Cronica': 'Sim'},
        {'Febre': 'Sim', 'Saturacao de O^2': 'Sim', 'Pressao Arterial': 'Sim',
         'Frequencia Cardiaca': 'Sim', 'Nivel de Dor': 'Sim', 'Idade + Doenca Cronica': 'Sim'}
    ]
    return [criar_paciente(id, evidencia) for id, evidencia in enumerate(perfis)]


def cenario_medio(quantidade=25):
    rng = random.Random(42)
    pacientes = []
    for id in range(quantidade):
        evidencia = {variavel: rng.choice(ESTADOS) for variavel in VARIAVEIS}
        pacientes.append(criar_paciente(id, evidencia))
    return pacientes


if __name__ == "__main__":
    comparar("Cenario pequeno", cenario_pequeno())
    comparar("Cenario medio", cenario_medio())
