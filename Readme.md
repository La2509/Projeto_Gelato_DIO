# 🍦 Gelato Mágico - Previsão de Vendas com Machine Learning & MLOps

## 🎯 O Desafio do Negócio
Projeto desenvolvido para otimizar a cadeia de suprimentos da sorveteria "Gelato Mágico". A superprodução em dias frios gera desperdício, enquanto a falta de estoque em dias quentes gera perda de receita. 
O objetivo deste projeto foi desenvolver um modelo preditivo capaz de prever a demanda diária de sorvetes com base na previsão do tempo (temperatura).

## 🚀 Arquitetura e Diferencial Técnico (MLOps)
Este projeto vai além do treinamento de um modelo padrão, implementando o **MLflow** para o rastreamento do ciclo de vida do experimento (Experiment Tracking). Esta prática garante:
- Reprodutibilidade do modelo.
- Versionamento automático de parâmetros e métricas.
- Registro de artefatos (gráficos e relatórios) para auditoria.
- Facilidade de futura integração com ambientes Cloud (ex: Azure Machine Learning).

## 🛠️ Stack Tecnológico
- **Linguagem:** Python 3.13
- **Machine Learning:** Scikit-Learn (Regressão Linear)
- **Manipulação de Dados:** Pandas & NumPy
- **MLOps & Tracking:** MLflow
- **Visualização:** Matplotlib

## 📊 Resultados e Performance
O modelo provou a forte correlação positiva entre temperatura e vendas, alcançando uma precisão formidável:
- **R² Score:** 0.938 (Aproximadamente 94% de variância explicada).
- **Insight de Negócio:** A cada 1°C de aumento na temperatura, a sorveteria vende, em média, 10 sorvetes a mais.

### Evidências do Rastreamento (MLflow)
*Dashboard de métricas capturadas automaticamente:*
![Métricas MLflow](evidencia_metricas.png)

*Gráfico de Dispersão e Reta de Regressão:*
![Gráfico de Regressão](evidencia_grafico.png)

## 📂 Como Executar Localmente
1. Clone o repositório.
2. Crie e ative um ambiente virtual: `python -m venv venv` e `.\venv\Scripts\activate`
3. Instale as dependências: `pip install pandas numpy scikit-learn matplotlib mlflow`
4. Execute o script de treino: `python train.py`
5. Visualize os resultados no painel: `mlflow ui`