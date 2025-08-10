import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os
import time

# ___________________________________________________________________________________________________________
# Primeira etapa: Carregar e combinar os dados de todos os arquivos CSV
# ___________________________________________________________________________________________________________
arquivos_csv = [f'{year}.csv' for year in range(2004, 2026)] #listar todos os arquivos, de 2004 a 2025

#lista dos nossos dataFrames
dataframes = [] 
start_load_time = time.time() #apenas pra podermos calcular o tempo do porgrama (iniciando o cronometro)

#Lendo nossos arquivos CSV
for arquivo in arquivos_csv:
    try:
        df_ano = pd.read_csv(arquivo, on_bad_lines='skip')#le o arquivo e pula linhas se tiver problema
        ano = int(arquivo.split('.')[0]) #estamos estraindo o ano do nome do arquivo
        df_ano['Year'] = ano # Colocando uma coluna 'Year' ao DataFrame
        dataframes.append(df_ano) #agora poe o dataframe  na lista
    except FileNotFoundError:
        print(f"Aviso: O arquivo {arquivo} não foi encontrado. Ele será ignorado.")
    except Exception as e:
        print(f"Erro ao ler o arquivo {arquivo}: {e}. O arquivo será ignorado.")
#verifica se o aquivo foi carregado
if not dataframes:
    print("Nenhum arquivo CSV válido foi lido. Não é possível prosseguir.")
    exit()

#Combina todos os DataFrames em um único DataFrame
df_completo = pd.concat(dataframes, ignore_index=True)
# Filtrar apenas jogadores com escolhas de 1 a 60, 
#aqui estamos apenas tratando os dados,jogando os dados pra um tipo numerico, 
df_completo = df_completo[df_completo["Pick"].apply(lambda x: isinstance(x, (int, float)) and 1 <= x <= 60)]
df_completo["Pick"] = df_completo["Pick"].astype(int)
load_time = time.time() - start_load_time  # Calcula tempo de carregamento 
memory_usage_bytes = df_completo.memory_usage(deep=True).sum()
memory_usage_kb = memory_usage_bytes / 1024

# ___________________________________________________________________________________________________________
# Segunda etapa: Preparar os dados para o treinamento e teste
# ___________________________________________________________________________________________________________
df_completo.replace('?', np.nan, inplace=True) #pois ha alguns jogadores(prinipalmente internacionais que não tinha dados) ai no CSV jogamos como ?, e agora estamos tratando isso
df_completo['Pick'] = pd.to_numeric(df_completo['Pick'], errors='coerce')#converter pick para numerico
df_completo.drop(columns=['Weight'], errors='ignore', inplace=True) #ignorar caso tenha essa coluna de peso dos jogadores no arquivo CSV
df_completo['Height_cm'] = pd.to_numeric(df_completo['Height'], errors='coerce') #colocar a altura dos jogadores em cemtimetros
df_completo.fillna(0, inplace=True)

#Listando colunas para a limpeza
features_to_clean = ['PTS', 'REB', 'AST', 'BLK', 'STL']
for col in features_to_clean:
    df_completo[col] = pd.to_numeric(df_completo[col], errors='coerce').fillna(0)

# Função para determinar a rodada do draft baseada no número do pick
#essa função é importantissima, pois no arquivo CSV, não declaramos se o jogador foi de preimeiro ou segundo round e isso é tratado agora
def get_draft_round(pick):
    if 1 <= pick <= 30:
        return 'Round 1'
    else:   # Já que filtramos, a única opção restante é 31-60
        return 'Round 2'
    
#Aqui vamos criar essa coluna, nos arquivos
df_completo['Draft_Round'] = df_completo['Pick'].apply(get_draft_round)


# ___________________________________________________________________________________________________________
# Passo 3: Loop para treinar e avaliar o modelo a cada ano
# ___________________________________________________________________________________________________________
#Define as features (variáveis independentes) e o target (variável dependente)
features = ['Height_cm', 'PTS', 'REB', 'AST', 'BLK', 'STL'] 
target = 'Draft_Round'

anos_para_teste = range(2004, 2026)
resultados = {} #armazenar os resultados da acuracia
start_processing_time = time.time()

#isso escolhe um ano pra deixar de fora, 
for test_year in anos_para_teste:
    print(f"\n--- Processando ano: {test_year} ---")
    # Divide os dados - todos os anos exceto o atual são treino, o atual é teste
    train_df = df_completo[df_completo['Year'] != test_year]
    test_df = df_completo[df_completo['Year'] == test_year]
    #verifica se tem dados
    if train_df.empty or test_df.empty:
        print(f"Aviso: Dados insuficientes para o ano {test_year}. Pulando.")
        continue
    # Separa features e target
    X_train = train_df[features]
    y_train = train_df[target]
    X_test = test_df[features]
    y_test = test_df[target]

      #Criando e treinando o modelo Random Forest
    modelo_random_forest = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    modelo_random_forest.fit(X_train, y_train)
    # Aqui chamamos a biblioteca para fazer as previsões
    y_pred = modelo_random_forest.predict(X_test)

    #Aqui vamos estar analizando as nossas metricas, de precisão, acuracia, recall
    #chama as bibliotecas responsaveis (calculando o falsos positivos/fp,fn,vp,vn e etc)
    acuracia = accuracy_score(y_test, y_pred)
    precisao_r1_r2 = precision_score(y_test, y_pred, labels=['Round 1', 'Round 2'], average=None, zero_division=0)
    recall_r1_r2 = recall_score(y_test, y_pred, labels=['Round 1', 'Round 2'], average=None, zero_division=0)
    f1_r1_r2 = f1_score(y_test, y_pred, labels=['Round 1', 'Round 2'], average=None, zero_division=0)
    
    #printando as metricas
    print("--- Métricas de Avaliação ---")
    print(f"Acurácia geral: {acuracia:.2f}")
    print("---")
    print("Métricas para a Rodada 1:")
    print(f"Precisão: {precisao_r1_r2[0]:.2f}")
    print(f"Recall: {recall_r1_r2[0]:.2f}")
    print(f"F1-Score: {f1_r1_r2[0]:.2f}")
    print("---")
    print("Métricas para a Rodada 2:")
    print(f"Precisão: {precisao_r1_r2[1]:.2f}")
    print(f"Recall: {recall_r1_r2[1]:.2f}")
    print(f"F1-Score: {f1_r1_r2[1]:.2f}")
    
    resultados[test_year] = acuracia #armazenando a curacia

     # Gerando o arquivo CSV com as previsão pro ano atual
    previsoes_df = test_df[['Player']].copy()
    previsoes_df['Predicted_Draft_Round'] = y_pred
    #salvando em arquivo
    output_filename = f'previsao_random_forest_{test_year}.csv'
    previsoes_df.to_csv(output_filename, index=False)
    print(f"\nPrevisões para o draft de {test_year} salvas em '{output_filename}'")

# Finaliza medição de tempo e calcula métricas finais
end_processing_time = time.time()
tempo_total_processamento = end_processing_time - start_processing_time
media_acuracia = sum(resultados.values()) / len(resultados) if resultados else 0

#Apenas um resumo final 
print("\n--- Análise Final ---")
print(f"Custo de Espaço: {memory_usage_kb:.2f} KB (medida aproximada do DataFrame)")
print(f"Custo de Tempo: {tempo_total_processamento:.2f} segundos")
print(f"Média de acurácia calculada: {media_acuracia:.2f}")