# Importação das bibliotecas necessárias
import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Definicao dos estados possiveis para as variaveis
ESTADOS = ['Nao', 'Sim']
ESTADOS_GRAVIDADE = ['baixa', 'media', 'alta']

# Definicao do modelo de rede bayesiana para a condicao do paciente
modelo_condicao_paciente = DiscreteBayesianNetwork([
    ('Febre', 'Gravidade'),
    ('Saturacao de O^2', 'Gravidade'),
    ('Pressao Arterial', 'Gravidade'),
    ('Frequencia Cardiaca', 'Gravidade'),
    ('Nivel de Dor', 'Gravidade'),
    ('Idade + Doenca Cronica', 'Gravidade')
])


# Definiçao das distribuicoes de probabilidade condicional (CPDs) para cada variavel
# Obs.: Lembre-se de que a ordem e dada por P(variavel=Nao) e P(variavel=Sim)

# Fonte:
# Fiocruz – "Principais questões sobre abordagem da febre na emergência pediátrica".
# A febre está presente em aproximadamente 20–30% dos atendimentos pediátricos.
# https://portaldeboaspraticas.iff.fiocruz.br/atencao-crianca/principais-questoes-sobre-abordagem-da-febre-na-emergencia-pediatrica/
cpd_febre = TabularCPD(
    variable='Febre',
    variable_card=2,
    values=[[0.70], [0.30]],
    state_names={'Febre': ESTADOS}
)

# Fonte:
# Dasa Saúde – Saturação normal ≥95%; SpO2 ≤94% é considerada reduzida.
# A literatura utilizada apenas define o ponto de corte; a prevalência (~10%)
# foi adotada como calibração para uma população geral de pronto-socorro.
# https://nav.dasa.com.br/blog/saturacao-baixa
cpd_saturacao = TabularCPD(
    variable='Saturacao de O^2',
    variable_card=2,
    values=[[0.90], [0.10]],
    state_names={'Saturacao de O^2': ESTADOS}
)

# Fonte:
# CDC/NCHS Data Brief 72 (2011).
# 27.2% apresentaram PA moderadamente elevada e 16.3% severamente elevada
# nas visitas ao pronto-socorro (43.5% no total).
# https://www.cdc.gov/nchs/products/databriefs/db72.htm
cpd_pressao_arterial = TabularCPD(
    variable='Pressao Arterial',
    variable_card=2,
    values=[[0.565], [0.435]],
    state_names={'Pressao Arterial': ESTADOS}
)

# Fonte:
# ACEP Now – "Discharge Tachycardia: Remember the Big 4".
# Estudos mostram que aproximadamente 20–25% dos pacientes do PS apresentam
# FC >100 bpm.
# https://www.acepnow.com/article/discharge-tachycardia-remember-the-big-4-and-dont-play-with-fire/
cpd_frequencia_cardiaca = TabularCPD(
    variable='Frequencia Cardiaca',
    variable_card=2,
    values=[[0.78], [0.22]],
    state_names={'Frequencia Cardiaca': ESTADOS}
)

# Fonte:
# Todd KH et al.
# Aproximadamente 78% dos pacientes do PS apresentam alguma dor.
# Como o estudo não informa a prevalência de dor intensa,
# utilizou-se 15% como calibração para dor intensa.
# https://pubmed.ncbi.nlm.nih.gov/20825782/
cpd_nivel_dor = TabularCPD(
    variable='Nivel de Dor',
    variable_card=2,
    values=[[0.85], [0.15]],
    state_names={'Nivel de Dor': ESTADOS}
)

# Fonte:
# CDC MMWR (2022).
# 61.5% das visitas ao PS foram de pacientes com pelo menos uma doença crônica.
# Como a variável agrupa "idoso OU doença crônica",
# utilizou-se 45% para representar a categoria de maior risco.
# https://www.cdc.gov/mmwr/volumes/71/wr/mm7101a6.htm
cpd_idade_e_doenca_cronica = TabularCPD(
    variable='Idade + Doenca Cronica',
    variable_card=2,
    values=[[0.55], [0.45]],
    state_names={'Idade + Doenca Cronica': ESTADOS}
)

# A partir daqui, não temos uma literatura clínica que dê um
# resultado pronto para as probabilidades condicionais da variável Gravidade.
# Por isso, organizamos uma tabela baseada em pesos, segundo a importância
# clínica de cada variável para a gravidade do paciente.
# O procedimento é uma ADAPTAÇÃO do NEWS2 (National Early Warning Score 2),
# sistema de pontuação usado para identificar pacientes em risco de deterioração
# clínica. O NEWS2 pontua cada parâmetro de forma igual (0-3); aqui usamos pesos
# diferenciados por importância clínica, mantendo a mesma lógica de agregação.
# Fonte: NEWS2, Royal College of Physicians (2017), docs/news2-final-report_0_0.pdf.
# Pontuação/pesos por parâmetro: Chart 1, p. 29. Saturação como parâmetro de
# maior prioridade: Section 4, pp. 15-17.
# Seguimos a tabela abaixo com as justificativas apresentadas:

# | Variável             |  Peso | Justificativa                                                          |
# | -------------------- | ----- | ---------------------------------------------------------------------- |
# | Saturação alterada   |   3   | Principal marcador de insuficiência respiratória (NEWS2 e Manchester). |
# | Pressão alterada     |   2   | Instabilidade hemodinâmica aumenta significativamente o risco.         |
# | FC alterada          |   2   | Taquicardia é marcador precoce de choque/sepse.                        |
# | Idoso/Doença crônica |   2   | Maior risco de deterioração e mortalidade.                             |
# | Febre                |   1   | Isoladamente raramente define gravidade.                               |
# | Dor intensa          |   1   | Importante para triagem, mas pouco específica para risco vital.        |

# E, com esses pesos, montamos uma tabela que relaciona a soma dos pesos (0 a 11)
# com a distribuição de probabilidade sobre os três níveis de Gravidade.
# As faixas seguem os limiares de risco do NEWS2 (Chart 2, p. 30):
# 0-4 = risco baixo, 5-6 = risco médio, >=7 = risco alto.

# | Pontos | P(baixa) | P(media) | P(alta) | Faixa NEWS2   |
# | ------ | -------- | -------- | ------- | ------------- |
# |      0 |     0.95 |     0.04 |    0.01 | baixo (0-4)   |
# |      1 |     0.90 |     0.08 |    0.02 | baixo         |
# |      2 |     0.82 |     0.14 |    0.04 | baixo         |
# |      3 |     0.70 |     0.22 |    0.08 | baixo         |
# |      4 |     0.55 |     0.32 |    0.13 | baixo (limite)|
# |      5 |     0.35 |     0.42 |    0.23 | medio (5-6)   |
# |      6 |     0.20 |     0.45 |    0.35 | medio         |
# |      7 |     0.10 |     0.35 |    0.55 | alto (>=7)    |
# |      8 |     0.05 |     0.25 |    0.70 | alto          |
# |      9 |     0.03 |     0.15 |    0.82 | alto          |
# |     10 |     0.02 |     0.08 |    0.90 | alto          |
# |     11 |     0.01 |     0.04 |    0.95 | alto          |

PESOS = {
    'Febre': 1,
    'Saturacao de O^2': 3,
    'Pressao Arterial': 2,
    'Frequencia Cardiaca': 2,
    'Nivel de Dor': 1,
    'Idade + Doenca Cronica': 2
}

GRAVIDADE_POR_PONTOS = {
    0:  (0.95, 0.04, 0.01),
    1:  (0.90, 0.08, 0.02),
    2:  (0.82, 0.14, 0.04),
    3:  (0.70, 0.22, 0.08),
    4:  (0.55, 0.32, 0.13),
    5:  (0.35, 0.42, 0.23),
    6:  (0.20, 0.45, 0.35),
    7:  (0.10, 0.35, 0.55),
    8:  (0.05, 0.25, 0.70),
    9:  (0.03, 0.15, 0.82),
    10: (0.02, 0.08, 0.90),
    11: (0.01, 0.04, 0.95)
}

# Ordem das evidencias: a primeira variavel e a mais significativa e os estados
# seguem ESTADOS (Nao=0, Sim=1), conforme a convencao de colunas do pgmpy.
evidencias_gravidade = [
    'Febre',
    'Saturacao de O^2',
    'Pressao Arterial',
    'Frequencia Cardiaca',
    'Nivel de Dor',
    'Idade + Doenca Cronica'
]

valores_gravidade = [[], [], []]
for combinacao in itertools.product([0, 1], repeat=len(evidencias_gravidade)):
    pontos = sum(PESOS[var] for var, alterado in zip(evidencias_gravidade, combinacao) if alterado)
    p_baixa, p_media, p_alta = GRAVIDADE_POR_PONTOS[pontos]
    valores_gravidade[0].append(p_baixa)
    valores_gravidade[1].append(p_media)
    valores_gravidade[2].append(p_alta)

cpd_gravidade = TabularCPD(
    variable='Gravidade',
    variable_card=3,
    values=valores_gravidade,
    evidence=evidencias_gravidade,
    evidence_card=[2, 2, 2, 2, 2, 2],
    state_names={
        'Gravidade': ESTADOS_GRAVIDADE,
        'Febre': ESTADOS,
        'Saturacao de O^2': ESTADOS,
        'Pressao Arterial': ESTADOS,
        'Frequencia Cardiaca': ESTADOS,
        'Nivel de Dor': ESTADOS,
        'Idade + Doenca Cronica': ESTADOS
    }
)

modelo_condicao_paciente.add_cpds(
    cpd_febre,
    cpd_saturacao,
    cpd_pressao_arterial,
    cpd_frequencia_cardiaca,
    cpd_nivel_dor,
    cpd_idade_e_doenca_cronica,
    cpd_gravidade
)

inferencia_condicao_paciente = VariableElimination(modelo_condicao_paciente)

def rede_bayesiana_valida():
    """
    Função para verificar se a rede bayesiana é válida.
    Retorna True se a rede for válida, caso contrário, retorna False.
    """
    return modelo_condicao_paciente.check_model()

if __name__ == "__main__":
    # Verifica se a rede bayesiana é válida
    if rede_bayesiana_valida():
        print("A rede bayesiana é válida.")
    else:
        print("A rede bayesiana não é válida.")

    # Exemplo de inferência para um paciente com febre, saturação e pressão
    # alteradas, dor intensa e idoso/doença crônica.
    paciente = {
        'Febre': 'Sim',
        'Saturacao de O^2': 'Sim',
        'Pressao Arterial': 'Sim',
        'Frequencia Cardiaca': 'Nao',
        'Nivel de Dor': 'Sim',
        'Idade + Doenca Cronica': 'Sim'
    }
    resultado = inferencia_condicao_paciente.query(
        ['Gravidade'], evidence=paciente, show_progress=False)
    print("\nExemplo de inferência para o paciente:")
    for variavel, estado in paciente.items():
        print(f"  {variavel}: {estado}")
    print(resultado)
