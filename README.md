# House Prices: pipeline de pré-processamento, engenharia de atributos e modelagem

Trabalho G2 da disciplina **Ciência dos Dados** (Prof. Dr. Marcelo Bortoluzzi Diaz). Entrega: 26/11/2026.

Base: [House Prices - Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), com 1.460 casas de Ames (Iowa) e 79 variáveis. O objetivo é prever `SalePrice` (regressão).

## Arquivo principal

**[`house_prices_pipeline_g2.ipynb`](house_prices_pipeline_g2.ipynb)**: notebook já executado, com todas as saídas e gráficos.

| Requisito da entrega | Onde está no notebook |
|---|---|
| Pipeline de pré-processamento: ausentes (mediana, KNN, MICE, indicador), outliers (IQR, Tukey, z-score, MAD, Isolation Forest, LOF, Mahalanobis), variância quase nula, multicolinearidade | Seções 3, 4 e 5 |
| Técnicas demonstradas mesmo sem uso no modelo final: discretização (cut, qcut, log, K-means, KBinsDiscretizer), One-Hot, Ordinal, TargetEncoder, cíclica sen/cos, Log, Box-Cox, Yeo-Johnson, Standard, MinMax, Robust, PCA, PolynomialFeatures, SelectKBest | Seção 6 |
| Engenharia de atributos com transformador próprio (`FeatureEngineer`): temporais, somas, razões, interações, binárias, cíclicas | Seção 7 |
| `Pipeline` + `ColumnTransformer` + `TransformedTargetRegressor` e demonstração de *data leakage* | Seção 8 |
| Validação cruzada (K-Fold 5) comparando 12 modelos e ablação das decisões de pré-processamento | Seção 9 |
| Ajuste de hiperparâmetros: GridSearchCV, RandomizedSearchCV, curva de validação, validação aninhada, ensemble, curva de aprendizado | Seção 10 |
| Avaliação no teste, análise de resíduos, domínio do modelo e interpretação (permutação, coeficientes) | Seções 11 e 12 |

## Resultado

O modelo final é um ensemble de Ridge, Gradient Boosting e SVR, com o alvo em log.

| | RMSLE | R² | MAPE |
|---|---|---|---|
| Validação cruzada (treino, 5 dobras) | 0,105 | 0,93 | ~8% |
| Teste (casas dentro do domínio do treino) | 0,123 | 0,935 | 8,2% |

Uma única casa do teste, maior que qualquer casa do treino, distorce as métricas globais. Isso é discutido na Seção 11.

## Como executar

**Google Colab:** abra o notebook e execute tudo. Se o `train.csv` não estiver disponível, o notebook pede o upload do `.zip` do Kaggle ou baixa a mesma base do OpenML automaticamente.

**Localmente:**

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt jupyter
.venv/bin/jupyter notebook house_prices_pipeline_g2.ipynb
```

A execução completa leva cerca de 3 minutos.

## Estrutura

```
house_prices_pipeline_g2.ipynb   notebook completo, já executado
G2_slides_apresentacao.pdf       slides da apresentação
data/                            train.csv, test.csv e data_description.txt (Kaggle)
outputs/submission.csv           previsões para o test.csv do Kaggle
_build/criar_notebook.py         script que gera o notebook (fonte das células)
```

O modelo treinado (`outputs/modelo_house_prices.joblib`) não vai para o repositório. Ele é recriado ao executar o notebook.
