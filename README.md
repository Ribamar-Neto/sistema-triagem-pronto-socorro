# Trabalho Final IA — Triagem de Pacientes

Sistema de triagem de pronto-socorro que integra dois módulos de Inteligência
Artificial:

1. **Rede Bayesiana** estima a gravidade de cada paciente a partir de sinais
   clínicos.
2. **Busca A\*** define a ordem de atendimento que minimiza o risco acumulado
   da fila.

A conexão central: a probabilidade de gravidade alta produzida pela rede
bayesiana alimenta diretamente a função de custo do A\*.

## Estrutura do código

### `src/rede_bayesiana.py`
Modela uma `DiscreteBayesianNetwork` (pgmpy) em que seis variáveis clínicas
binárias (Febre, Saturação de O₂, Pressão Arterial, Frequência Cardíaca, Nível
de Dor, Idade + Doença Crônica) apontam para o nó **Gravidade**, que tem três
estados: `baixa`, `media`, `alta`.

- As CPDs das variáveis clínicas usam prevalências de literatura médica (citadas
  em comentários no arquivo).
- A CPD de `Gravidade` é gerada a partir de uma tabela de pesos adaptada do
  **NEWS2** (National Early Warning Score 2): cada variável alterada soma pontos
  e a soma (0 a 11) é mapeada para uma distribuição sobre `baixa/media/alta`,
  seguindo as faixas de risco do NEWS2 (0-4 baixo, 5-6 médio, ≥7 alto).
- Expõe `inferencia_condicao_paciente` (`VariableElimination`) para consultar
  `P(Gravidade)` dada a evidência de um paciente.

### `src/a_star_search.py`
Framework genérico de busca A\* (`Node`, `Problem`, `expand`, `a_star_search`)
especializado para a triagem pela classe **`TriagemProblem`**:

- **Estado:** pacientes ainda aguardando, cada um com sua gravidade e tempo de
  espera.
- **Ação:** escolher o próximo paciente a atender (remove-o da fila).
- **Custo da ação:** risco acumulado de todos os pacientes que continuam
  esperando.
- **Risco de um paciente:** `risco = P(gravidade_alta) × e^(tempo_espera / τ)`
  (τ = 1 por padrão).
- **Heurística `h_func`:** custo mínimo restante exato (admissível), o que garante
  que o A\* encontra a ordem ótima e roda de forma instantânea mesmo com dezenas
  de pacientes.

### `src/main.py`
Compara três estratégias de ordenação medindo o **risco acumulado total** ao
final do atendimento:

| Estratégia | Descrição                                                        |
| ---------- | ---------------------------------------------------------------- |
| FIFO       | Atende na ordem de chegada, ignora a gravidade.                  |
| Gulosa     | Atende sempre o de maior `P(gravidade alta)`, ignora a espera.   |
| A\*        | Minimiza o risco acumulado considerando gravidade e tempo.       |

Os pacientes de cada cenário têm sua `P(gravidade_alta)` calculada pela rede
bayesiana. São simulados dois cenários: **pequeno** (6 pacientes) e **médio**
(25 pacientes). Em ambos o A\* produz o menor risco acumulado.

## Requisitos

- Python ≥ 3.14
- [uv](https://docs.astral.sh/uv/) para gerenciamento de dependências

## Execução

Instale as dependências:

```
uv sync
```

Rode a comparação das estratégias (saída principal do trabalho):

```
uv run python src/main.py
```

Valide a rede bayesiana isoladamente:

```
uv run python src/rede_bayesiana.py
```
