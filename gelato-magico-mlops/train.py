import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import mlflow
import mlflow.sklearn

# 1. Configurando o MLflow para rastrear nosso experimento
mlflow.set_experiment("Previsao_Vendas_Gelato")

# Ativando o log automático (MLOps)
mlflow.sklearn.autolog()

with mlflow.start_run(run_name="Regressao_Linear_Base"):
    print("Iniciando o pipeline de treinamento...")
    
    # 2. Gerando Dados Simulados (Amostragem)
    np.random.seed(42)
    dias = 200
    temperatura = np.random.uniform(15, 40, dias) 
    # Vendas = Base + (Peso * Temperatura) + Ruído do mundo real
    vendas = 15 + (10 * temperatura) + np.random.normal(0, 20, dias)
    
    df = pd.DataFrame({'Temperatura': temperatura, 'Vendas': vendas})

    # 3. Preparação dos Dados (Features e Target)
    X = df[['Temperatura']]
    y = df['Vendas']
    
    # Separando 20% dos dados para testar se a IA aprendeu de verdade
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Treinamento do Modelo
    print("Treinando o modelo de Regressão Linear...")
    modelo = LinearRegression()
    modelo.fit(X_train, y_train)

    # 5. Avaliação
    previsoes = modelo.predict(X_test)
    r2 = r2_score(y_test, previsoes)
    
    print(f"Treinamento concluído! R² Score: {r2:.4f}")
    print(f"A cada 1°C a mais, vendemos aprox. {modelo.coef_[0]:.0f} sorvetes a mais.")

    # 6. Gerando o Gráfico de Resultados
    plt.figure(figsize=(8, 5))
    plt.scatter(X, y, color='skyblue', alpha=0.6, label='Dados Reais')
    plt.plot(X_test, previsoes, color='red', linewidth=2, label='Previsão da IA')
    plt.title('Regressão Linear: Temperatura vs Vendas de Sorvete')
    plt.xlabel('Temperatura (°C)')
    plt.ylabel('Quantidade de Vendas')
    plt.legend()
    
    # Salvando o gráfico localmente e registrando no MLflow
    plt.savefig('grafico_regressao.png')
    mlflow.log_artifact('grafico_regressao.png')

print("Finalizado! Digite 'mlflow ui' no terminal para ver os resultados profissionais.")