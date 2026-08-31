#  NBA Draft Prediction — Random Forest

Projeto de Machine Learning desenvolvido para prever em qual rodada
(**Round 1 ou Round 2**) um jogador será selecionado no NBA Draft,
utilizando dados históricos de 2004 a 2025.

O modelo utilizado é o **Random Forest Classifier**, treinado com
estatísticas físicas e de desempenho dos jogadores.

---

## Objetivo

O objetivo do projeto é investigar se características físicas e
estatísticas de desempenho dos jogadores podem ser utilizadas para
prever se um jogador será selecionado na primeira ou segunda rodada
do NBA Draft.

O problema é tratado como uma tarefa de **classificação binária**:

- **Round 1** — Picks 1 a 30
- **Round 2** — Picks 31 a 60

---

## 📊 Dados

Foram utilizados arquivos CSV contendo dados históricos dos NBA Drafts
entre **2004 e 2025**.

Cada arquivo corresponde a um ano:

```text
2004.csv
2005.csv
2006.csv
...
2024.csv
2025.csv
