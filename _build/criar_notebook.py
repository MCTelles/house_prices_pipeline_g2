"""Gera o notebook da entrega G2 (House Prices) a partir de células definidas aqui.

Uso:  .venv/bin/python _build/criar_notebook.py
Saída: house_prices_pipeline_g2.ipynb (na raiz do projeto)
"""
import re
import sys
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
VARIANTE = sys.argv[1] if len(sys.argv) > 1 else 'completo'   # 'completo' ou 'g2'
G2 = VARIANTE == 'g2'
cells = []
PULAR = False


def md(s):
    if not PULAR:
        cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    if not PULAR:
        cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# =====================================================================
# 0. CAPA
# =====================================================================
md(r'''
# House Prices (Ames, Iowa): pipeline de pré-processamento, engenharia de atributos e modelagem

**Disciplina:** Ciência dos Dados (G2) · **Professor:** Dr. Marcelo Bortoluzzi Diaz
**Aluno:** Marcelo da Costa Telles · **Entrega:** 26/11/2026

**Base de dados:** [House Prices - Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), 1.460 casas vendidas em Ames entre 2006 e 2010, com 79 variáveis explicativas. **Objetivo:** prever o preço de venda (`SalePrice`), um problema de **regressão**.

### O que este notebook entrega

| Requisito | Seções |
|---|---|
| Pipeline de pré-processamento (limpeza, imputação, outliers, codificação, transformação, escalonamento, redução de dimensionalidade) | 4, 5, 6, 8 |
| Engenharia de atributos (variáveis temporais, somas, razões, interações, binárias, cíclicas, ordinais) | 7 |
| Técnicas demonstradas mesmo quando o modelo final não precisa delas (discretização, Box-Cox, MinMax, PCA, polinômios, seleção de atributos...) | 6 |
| Validação cruzada e comparação de modelos | 9 |
| Ajuste de hiperparâmetros (GridSearchCV, RandomizedSearchCV, curva de validação, validação cruzada aninhada) | 10 |
| Avaliação no conjunto de teste e interpretação | 11, 12 |

### Roteiro
1. Configuração e carga dos dados
2. Divisão treino/teste (antes de tudo, para evitar vazamento de dados)
3. Análise exploratória (AED) orientada a decisões
4. Qualidade dos dados: ausentes, outliers, variância quase nula e multicolinearidade
5. Decisões de limpeza aplicadas ao treino
6. Vitrine de transformações (demonstração didática)
7. Engenharia de atributos com um transformador próprio (`FeatureEngineer`)
8. Pipeline completo (`Pipeline` + `ColumnTransformer` + `TransformedTargetRegressor`)
9. Validação cruzada: comparação das "tribos" de modelos
10. Ajuste de hiperparâmetros
11. Avaliação final no conjunto de teste
12. Interpretação do modelo
13. Modelo final, previsão do `test.csv` do Kaggle e conclusões
''')

# =====================================================================
# 1. SETUP
# =====================================================================
md(r'''
## 1. Configuração e carga dos dados

O notebook roda localmente ou no Google Colab. A célula de carga procura o `train.csv` nesta ordem:
1. Pasta local `data/` (repositório) ou a pasta atual;
2. Se estiver no Colab e o arquivo não existir, abre um seletor para enviar o `.zip` ou o `train.csv` do Kaggle;
3. Como último recurso, baixa a mesma base do OpenML (`house_prices`, idêntica ao `train.csv` do Kaggle).
''')

code(r'''
# Bibliotecas essenciais
import warnings, os, zipfile, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import (train_test_split, KFold, cross_validate, cross_val_score,
                                     GridSearchCV, RandomizedSearchCV, learning_curve, cross_val_predict)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # necessário para habilitar o IterativeImputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, OrdinalEncoder,
                                   TargetEncoder, PowerTransformer, KBinsDiscretizer, PolynomialFeatures)
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression, mutual_info_regression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import (IsolationForest, RandomForestRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, VotingRegressor)
from sklearn.neighbors import LocalOutlierFactor, KNeighborsRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             mean_absolute_percentage_error, make_scorer)
from sklearn.inspection import permutation_importance

# Configurações de visualização
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('viridis')
plt.rcParams['figure.figsize'] = (10, 5)
pd.set_option('display.max_columns', 100)
warnings.filterwarnings('ignore')

SEED = 42           # semente única para reprodutibilidade
np.random.seed(SEED)
print('scikit-learn', sklearn.__version__, '| pandas', pd.__version__, '| numpy', np.__version__)
''')

code(r'''
def localizar_train_csv():
    """Procura o train.csv (ou o zip do Kaggle) em locais comuns."""
    candidatos = [Path('data/train.csv'), Path('train.csv'), Path('/content/train.csv'),
                  Path('/content/data/train.csv')]
    for c in candidatos:
        if c.exists():
            return c
    for z in list(Path('.').glob('*.zip')) + list(Path('data').glob('*.zip')):
        with zipfile.ZipFile(z) as zf:
            if 'train.csv' in zf.namelist():
                zf.extractall('data')
                return Path('data/train.csv')
    return None

caminho = localizar_train_csv()
if caminho is None:
    try:  # No Colab: permite enviar o arquivo
        from google.colab import files
        print('Envie o train.csv ou o house-prices-advanced-regression-techniques.zip')
        enviados = files.upload()
        caminho = localizar_train_csv()
    except ImportError:
        pass

if caminho is not None:
    df_original = pd.read_csv(caminho)
    print(f'Dados carregados de: {caminho}')
else:  # Último recurso: mesma base no OpenML
    from sklearn.datasets import fetch_openml
    df_original = fetch_openml(name='house_prices', version=1, as_frame=True).frame
    print('Dados carregados do OpenML (house_prices)')

TARGET = 'SalePrice'
print('Formato:', df_original.shape)
df_original.head()
''')

# =====================================================================
# 2. SPLIT
# =====================================================================
md(r'''
## 2. Divisão treino/teste antes de qualquer análise

Seguindo o que vimos sobre **vazamento de dados (data leakage)**: tudo que o modelo "aprende" (medianas, médias, lambdas, categorias, outliers, seleção de variáveis) deve vir **só do treino**. Por isso separo agora 20% das casas como **conjunto de teste**, que fica "trancado" até a Seção 11.

A divisão é **estratificada por faixas de preço** (quintis de `SalePrice` com `pd.qcut`), para que treino e teste tenham a mesma distribuição do alvo. O `test.csv` do Kaggle não tem `SalePrice`, então não serve para avaliar; ele só será usado na Seção 13 para gerar uma submissão.
''')

code(r'''
faixas_preco = pd.qcut(df_original[TARGET], q=5, labels=False)  # discretização por frequência (estratos)

df_train, df_test = train_test_split(df_original, test_size=0.2, random_state=SEED, stratify=faixas_preco)
df_train = df_train.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

print(f'Treino: {df_train.shape} | Teste: {df_test.shape}')
pd.DataFrame({'treino': df_train[TARGET].describe(), 'teste': df_test[TARGET].describe()}).round(0)
''')

# =====================================================================
# 3. AED
# =====================================================================
PULAR = G2
md(r'''
## 3. Análise exploratória (AED) orientada a decisões

A AED funciona como diagnóstico: cada achado abaixo vira uma decisão de pré-processamento. Toda a análise usa **apenas o treino**.

### 3.1 Estrutura e resumo das variáveis
''')

code(r'''
def resumo_variaveis(df):
    """Resumo por coluna: tipo, ausentes, únicos, zeros, moda e sua frequência."""
    linhas = []
    for c in df.columns:
        s = df[c]
        vc = s.value_counts(dropna=False)   # NaN conta como categoria (ex.: PoolQC ausente = sem piscina)
        linhas.append({
            'coluna': c,
            'tipo': 'numérica' if pd.api.types.is_numeric_dtype(s) else 'categórica',
            'ausentes_%': round(s.isna().mean() * 100, 1),
            'unicos': s.nunique(),
            'zeros_%': round((s == 0).mean() * 100, 1) if pd.api.types.is_numeric_dtype(s) else np.nan,
            'moda': vc.index[0] if len(vc) else None,
            'moda_%': round(vc.iloc[0] / len(s) * 100, 1) if len(vc) else np.nan,
        })
    return pd.DataFrame(linhas).set_index('coluna')

resumo = resumo_variaveis(df_train.drop(columns='Id'))
print(resumo['tipo'].value_counts().to_string())
resumo.sort_values('ausentes_%', ascending=False).head(20)
''')

md(r'''
**Leitura:** são 36 numéricas explicativas (mais o alvo) e 43 categóricas. Algumas "numéricas" são, na verdade, **códigos de categoria** (`MSSubClass`: tipo de moradia) ou **escalas ordinais** (`OverallQual`, `OverallCond`). Várias categóricas também são ordinais (qualidades `Po < Fa < TA < Gd < Ex`). Essa distinção define qual codificação cada coluna recebe.

### 3.2 Valores ausentes
''')

code(r'''
ausentes = df_train.isna().mean().sort_values(ascending=False)
ausentes = ausentes[ausentes > 0] * 100

fig, ax = plt.subplots(1, 2, figsize=(16, 5))
ausentes.plot(kind='barh', ax=ax[0], color='teal')
ax[0].invert_yaxis(); ax[0].set_xlabel('% ausente'); ax[0].set_title('Percentual de ausentes por coluna (treino)')
sns.heatmap(df_train[ausentes.index].isna(), cbar=False, cmap='viridis', ax=ax[1])
ax[1].set_title('Padrão dos ausentes (linhas = casas)')
plt.tight_layout(); plt.show()
''')

md(r'''
O heatmap mostra que os ausentes de garagem (`GarageType`, `GarageFinish`, `GarageQual`...) ocorrem **nas mesmas linhas**, e o mesmo vale para porão (`Bsmt*`). Lendo o `data_description.txt`, `NA` nessas colunas significa **"não possui"** (sem garagem, sem porão, sem piscina). São **ausentes estruturais**, não perda de informação. A Seção 4.1 trata disso com detalhe.

### 3.3 Variável alvo (`SalePrice`)
''')

code(r'''
y_log = np.log1p(df_train[TARGET])
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
sns.histplot(df_train[TARGET], kde=True, ax=ax[0], color='steelblue')
ax[0].set_title(f'SalePrice original | skew={df_train[TARGET].skew():.2f}')
sns.histplot(y_log, kde=True, ax=ax[1], color='seagreen')
ax[1].set_title(f'log1p(SalePrice) | skew={y_log.skew():.2f}')
stats.probplot(y_log, dist='norm', plot=ax[2]); ax[2].set_title('QQ-plot do log(SalePrice)')
plt.tight_layout(); plt.show()

print('Shapiro-Wilk (original): p = %.2e' % stats.shapiro(df_train[TARGET])[1])
print('Shapiro-Wilk (log):      p = %.2e' % stats.shapiro(y_log)[1])
''')

md(r'''
O preço tem **assimetria positiva** (cauda longa de casas caras). Com `log1p` a distribuição fica quase simétrica. O Shapiro-Wilk ainda rejeita a normalidade estrita, o que é esperado com n > 1.000 porque o teste fica muito sensível. **Decisão:** modelar `log(SalePrice)` com `TransformedTargetRegressor`. Isso também casa com a métrica oficial do Kaggle (RMSE do log), que penaliza erros **relativos** e não absolutos.

### 3.4 Variáveis numéricas: correlação com o alvo e assimetria
''')

code(r'''
num_cols = df_train.drop(columns=['Id', TARGET]).select_dtypes('number').columns
corr_alvo = df_train[num_cols].corrwith(df_train[TARGET], method='spearman').sort_values()
assim = df_train[num_cols].skew().sort_values()

fig, ax = plt.subplots(1, 2, figsize=(16, 9))
corr_alvo.plot(kind='barh', ax=ax[0], color=np.where(corr_alvo > 0, 'seagreen', 'indianred'))
ax[0].set_title('Correlação de Spearman com SalePrice')
assim.plot(kind='barh', ax=ax[1], color='slateblue')
ax[1].axvline(0.75, color='red', ls='--', label='|skew| = 0.75'); ax[1].axvline(-0.75, color='red', ls='--')
ax[1].set_title('Assimetria (skewness) das numéricas'); ax[1].legend()
plt.tight_layout(); plt.show()
''')

code(r'''
# Relações mais fortes com o preço
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
sns.boxplot(data=df_train, x='OverallQual', y=TARGET, ax=ax[0], palette='viridis')
ax[0].set_title('Qualidade geral x Preço')
sns.scatterplot(data=df_train, x='GrLivArea', y=TARGET, hue='OverallQual', palette='viridis', alpha=.7, ax=ax[1])
ax[1].set_title('Área habitável x Preço')
ordem = df_train.groupby('Neighborhood')[TARGET].median().sort_values(ascending=False).index
sns.boxplot(data=df_train, y='Neighborhood', x=TARGET, order=ordem, ax=ax[2], palette='viridis')
ax[2].set_title('Preço por bairro (ordenado pela mediana)')
plt.tight_layout(); plt.show()
''')

md(r'''
**Achados:**
- `OverallQual` tem relação **monotônica e exponencial** com o preço, o que reforça o uso do log no alvo.
- `GrLivArea` tem relação forte, mas no treino há **1 casa enorme (> 4.000 pés²) com preço baixo** que foge do padrão. A base completa tem 2 casos assim; o outro caiu no conjunto de teste, o que terá consequências na Seção 11.
- `Neighborhood` tem **25 categorias** com medianas bem diferentes. O One-Hot geraria muitas colunas, então ela é candidata ao **TargetEncoder**.

### 3.5 Variáveis categóricas: cardinalidade e relação com o preço (teste de Kruskal-Wallis)
''')

code(r'''
cat_cols = df_train.select_dtypes(exclude='number').columns
linhas = []
for c in cat_cols:
    grupos = [g[TARGET].values for _, g in df_train.fillna({c: 'None'}).groupby(c) if len(g) >= 5]
    p = stats.kruskal(*grupos).pvalue if len(grupos) > 1 else np.nan
    linhas.append({'coluna': c, 'categorias': df_train[c].nunique(),
                   'freq_classe_dominante_%': round(df_train[c].value_counts(normalize=True, dropna=False).iloc[0]*100, 1),
                   'kruskal_p': p})
cat_resumo = pd.DataFrame(linhas).set_index('coluna').sort_values('kruskal_p')
print('Categóricas SEM evidência de relação com o preço (p >= 0.05):',
      cat_resumo.query('kruskal_p >= 0.05').index.tolist())
cat_resumo.head(12)
''')

md(r'''
O Kruskal-Wallis (não paramétrico, comparação de distribuições entre grupos) mostra que **41 das 43 categóricas** têm relação significativa com o preço. Só `MiscFeature` (que também tem variância quase nula, Seção 4.3) e `LandSlope` não mostram evidência. Ainda assim, mantenho `LandSlope`: a regularização e a validação cruzada decidem se ela ajuda.

## 4. Qualidade dos dados

### 4.1 Dados ausentes: mecanismos e imputação

| Grupo | Exemplos | Mecanismo | Tratamento |
|---|---|---|---|
| **Ausência estrutural** (NA = "não possui") | `PoolQC`, `Alley`, `Fence`, `FireplaceQu`, `Garage*`, `Bsmt*`, `MasVnrType` | Não é ausência de verdade | Preencher com a categoria `'None'` e áreas com 0 |
| **Ausência real** | `LotFrontage` (17,7%), `MasVnrArea`, `Electrical` | MCAR/MAR | Imputação estatística ou multivariada |
| `GarageYrBlt` | Ano de construção da garagem | MNAR (só falta quando não há garagem) | Removida: redundante com `YearBuilt` (Seção 4.4) |

Para `LotFrontage` (testada do lote) comparo várias técnicas com um **experimento controlado**: escondo 20% dos valores conhecidos do treino, imputo com cada método e meço o erro (MAE) contra o valor real.
''')

code(r'''
base = df_train[['LotFrontage', 'LotArea', 'GrLivArea', '1stFlrSF', 'Neighborhood', 'BldgType', 'MSZoning']].copy()
conhecidos = base[base['LotFrontage'].notna()].copy()

rng = np.random.default_rng(SEED)
mascara = rng.random(len(conhecidos)) < 0.20          # 20% dos valores conhecidos serão "escondidos"
verdade = conhecidos.loc[mascara, 'LotFrontage'].copy()
corrompido = conhecidos.copy()
corrompido.loc[mascara, 'LotFrontage'] = np.nan

numericas_imp = ['LotFrontage', 'LotArea', 'GrLivArea', '1stFlrSF']
# Transformação log antes dos imputadores multivariados (áreas são muito assimétricas)
X_imp = np.log1p(corrompido[numericas_imp])

resultados = {}
# 1) Univariados
resultados['Média'] = SimpleImputer(strategy='mean').fit_transform(corrompido[['LotFrontage']])[mascara, 0]
resultados['Mediana'] = SimpleImputer(strategy='median').fit_transform(corrompido[['LotFrontage']])[mascara, 0]
# 2) Conhecimento do domínio: mediana do bairro (lotes do mesmo bairro tendem a ter frentes parecidas)
med_bairro = corrompido.groupby('Neighborhood')['LotFrontage'].transform('median')
resultados['Mediana por bairro'] = med_bairro[mascara].values
# 3) Multivariados (os valores imputados voltam da escala log)
resultados['KNNImputer (k=7)'] = np.expm1(KNNImputer(n_neighbors=7).fit_transform(X_imp)[mascara, 0])
resultados['MICE (BayesianRidge)'] = np.expm1(IterativeImputer(random_state=SEED, max_iter=20)
                                             .fit_transform(X_imp)[mascara, 0])
resultados['MICE (RandomForest)'] = np.expm1(IterativeImputer(
    estimator=RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
    random_state=SEED, max_iter=10).fit_transform(X_imp)[mascara, 0])

tabela_imp = pd.Series({k: mean_absolute_error(verdade, v) for k, v in resultados.items()},
                       name='MAE (pés)').sort_values().to_frame()
display(tabela_imp.round(2))

plt.figure(figsize=(10, 4))
for nome in ['Mediana', 'Mediana por bairro', 'MICE (RandomForest)']:
    sns.kdeplot(resultados[nome], label=nome, fill=True, alpha=.2)
sns.kdeplot(verdade, label='Valor real', color='black', lw=2)
plt.title('Distribuição dos valores imputados x reais (LotFrontage)'); plt.legend(); plt.show()
''')

md(r'''
**Leitura:** imputar pela média ou mediana "achata" a distribuição, porque todos os ausentes recebem o mesmo valor. A mediana por bairro (conhecimento do domínio) e os métodos multivariados recuperam parte da variabilidade e erram menos.

**Decisão para o pipeline:** as três estratégias ficam disponíveis como opção do pipeline:
- `'bairro'`: mediana por bairro, aprendida **só no treino** dentro do `FeatureEngineer`;
- `'mediana'`: `SimpleImputer` com coluna indicadora (`add_indicator=True`, visto em aula para MNAR);
- `'mice'`: `IterativeImputer` com coluna indicadora.

A escolha final é feita com **validação cruzada do modelo completo** (Seção 9.3), não só pelo MAE da imputação.

### 4.2 Outliers

#### Univariados: quantis, IQR (Tukey), z-score e MAD em `GrLivArea`
''')

code(r'''
x = df_train['GrLivArea']
q1, q3 = x.quantile([.25, .75]); iqr = q3 - q1
mad = stats.median_abs_deviation(x, scale='normal')
limites = {
    'Quantil 99%': x.quantile(.99),
    'IQR (1,5×)': q3 + 1.5 * iqr,
    'Tukey (3×IQR)': q3 + 3 * iqr,
    'z-score (média+3σ)': x.mean() + 3 * x.std(),
    'MAD (mediana+3·MAD)': x.median() + 3 * mad,
}
tab = pd.DataFrame({'limite_superior': limites,
                    'n_outliers': {k: int((x > v).sum()) for k, v in limites.items()}}).round(0)
display(tab)

fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
sns.histplot(x, bins=50, ax=ax[0])
for (k, v), cor in zip(limites.items(), ['red', 'orange', 'purple', 'green', 'brown']):
    ax[0].axvline(v, color=cor, ls='--', label=k)
ax[0].legend(); ax[0].set_title('GrLivArea com os limites de cada critério')
sns.boxplot(x=x, ax=ax[1]); ax[1].set_title('Boxplot (critério IQR)')
plt.tight_layout(); plt.show()
''')

md(r'''
Cada critério marca uma quantidade bem diferente de pontos (de 3 a 26), e todos marcam principalmente casas grandes **e caras**, que são legítimas. Nenhum isola o caso realmente problemático: uma casa grande **e barata**. Isso é um **outlier multivariado**, que só aparece olhando a combinação área x preço.

#### Multivariados: Isolation Forest, LOF e distância de Mahalanobis em (log área, log preço)
''')

code(r'''
Z = np.log1p(df_train[['GrLivArea', TARGET]])
Z_esc = StandardScaler().fit_transform(Z)

iso = IsolationForest(contamination=0.005, random_state=SEED).fit(Z_esc)
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.005)
rot_lof = lof.fit_predict(Z_esc)

# Mahalanobis: distância que considera a covariância (forma da nuvem de pontos)
cov_inv = np.linalg.inv(np.cov(Z_esc, rowvar=False))
centro = Z_esc.mean(axis=0)
d2 = np.einsum('ij,jk,ik->i', Z_esc - centro, cov_inv, Z_esc - centro)
corte_maha = stats.chi2.ppf(0.999, df=2)   # p < 0,001 numa qui-quadrado com 2 g.l.

flags = pd.DataFrame({
    'IsolationForest': iso.predict(Z_esc) == -1,
    'LOF': rot_lof == -1,
    'Mahalanobis': d2 > corte_maha,
    # Regra recomendada pelo autor da base (De Cock, 2011): casas > 4000 pés² vendidas de forma atípica
    'Regra do domínio': (df_train['GrLivArea'] > 4000) & (df_train[TARGET] < 300000),
})
print(flags.sum().to_string())
print('\nPontos marcados por algum método:')
display(df_train.loc[flags.any(axis=1), ['GrLivArea', TARGET, 'SaleCondition']].join(flags[flags.any(axis=1)]))

fig, axes = plt.subplots(1, 4, figsize=(22, 4.5), sharey=True)
for ax, col in zip(axes, flags.columns):
    ax.scatter(df_train['GrLivArea'], df_train[TARGET], s=8, alpha=.4, c='gray')
    sel = flags[col]
    ax.scatter(df_train.loc[sel, 'GrLivArea'], df_train.loc[sel, TARGET], s=90, facecolors='none',
               edgecolors='red', linewidths=2)
    ax.set_title(f'{col} ({sel.sum()} pontos)'); ax.set_xlabel('GrLivArea')
axes[0].set_ylabel('SalePrice'); plt.tight_layout(); plt.show()

display(df_train.loc[flags['Regra do domínio'],
                     ['GrLivArea', 'OverallQual', 'SaleCondition', 'Neighborhood', TARGET]])
''')

md(r'''
**Comparação dos métodos:**
- **LOF** e **Mahalanobis** detectam a casa de 4.676 pés² vendida por US$ 184.750. O **Isolation Forest** não detecta, porque isola primeiro os pontos dos extremos da nuvem.
- Os outros pontos marcados são casas muito grandes e caras ou muito pequenas e baratas: extremos **coerentes com a tendência**, ou seja, reais.

**Decisão (seguindo a pergunta-guia da aula: "o outlier é real ou erro?"):** a casa marcada pela regra do domínio é uma venda **parcial** (`SaleCondition = Partial`, bairro Edwards) de um imóvel de qualidade máxima por um preço de casa comum. O autor da base (De Cock, 2011) recomenda remover esses casos, porque não representam o mercado. É menos de 0,1% das casas, bem abaixo da regra prática de "até 2% pode remover".

- A remoção é feita **apenas no treino**: o teste fica intacto, para refletir dados reais.
- Os demais extremos ficam no conjunto, e o efeito deles é reduzido pelo log e pelas transformações de potência.

### 4.3 Variância quase nula (Near-Zero Variance)
''')

code(r'''
limiar = 95  # % da classe dominante
nzv = resumo[resumo['moda_%'] >= limiar].sort_values('moda_%', ascending=False)
display(nzv[['tipo', 'unicos', 'moda', 'moda_%']])

# Demonstração com o VarianceThreshold (aula): em binárias, var = p(1-p)
dummies = pd.get_dummies(df_train[['Street', 'Utilities', 'CentralAir', 'PavedDrive']], dtype=int)
vt = VarianceThreshold(threshold=0.01).fit(dummies)
print('Removidas pelo VarianceThreshold(0.01):', dummies.columns[~vt.get_support()].tolist())

# A rua realmente não importa? (atividade da aula)
print(df_train.groupby('Street')[TARGET].agg(['count', 'median']))
''')

md(r'''
**Decisão:** remover `Alley`, `Utilities`, `Street`, `Condition2`, `RoofMatl`, `Heating`, `PoolQC`, `PoolArea`, `MiscFeature`, `MiscVal`, `3SsnPorch` e `LowQualFinSF`. A informação de piscina não some: vira a variável binária `TemPiscina` na engenharia de atributos. `KitchenAbvGr` e as qualidades de garagem, embora concentradas, entram nas variáveis ordinais e não são removidas.

### 4.4 Multicolinearidade
''')

code(r'''
top = df_train[num_cols].corrwith(df_train[TARGET]).abs().sort_values(ascending=False).head(16).index
corr = df_train[list(top) + [TARGET]].corr()
plt.figure(figsize=(13, 10))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, mask=np.triu(np.ones_like(corr, bool)))
plt.title('Correlação (Pearson): as 16 numéricas mais ligadas ao preço'); plt.show()

# Pares de preditores com |r| > 0.8 e qual deles correlaciona mais com o alvo
c = df_train[num_cols].corr().abs()
pares = [(a, b, round(c.loc[a, b], 2),
          round(abs(df_train[a].corr(df_train[TARGET])), 2), round(abs(df_train[b].corr(df_train[TARGET])), 2))
         for i, a in enumerate(c.columns) for b in c.columns[i+1:] if c.loc[a, b] > 0.8]
pd.DataFrame(pares, columns=['var_A', 'var_B', 'r(A,B)', 'r(A,alvo)', 'r(B,alvo)'])
''')

md(r'''
**Decisões** (fica a variável mais correlacionada com o alvo):
- `GarageCars` x `GarageArea` (r≈0,88): fica `GarageCars`.
- `GrLivArea` x `TotRmsAbvGrd` (r≈0,83): fica `GrLivArea`. O número de cômodos é reaproveitado na razão `AreaPorComodo` antes de ser removido.
- `YearBuilt` x `GarageYrBlt` (r≈0,83): fica `YearBuilt`, porque `GarageYrBlt` tem ausentes MNAR.
- `TotalBsmtSF` x `1stFlrSF` (r≈0,82): ambas viram a soma `AreaTotal` (engenharia de atributos) e são mantidas. Os modelos regularizados (Ridge/Lasso) lidam bem com o que sobrar de colinearidade.
''')

# =====================================================================
# 5. LIMPEZA APLICADA AO TREINO
# =====================================================================
md(r'''
## 5. Aplicando as decisões de limpeza ao treino

A remoção de linhas (outliers) não pode ficar dentro de um `Pipeline` do scikit-learn, porque transformadores não removem amostras. Por isso ela é feita aqui, **só no treino**. Todo o resto (imputação, codificação, escala, remoção de colunas) fica **dentro do pipeline**, aprendido em cada dobra da validação cruzada.
''')

code(r'''
outliers_idx = df_train.index[flags['Regra do domínio']]
df_train_limpo = df_train.drop(index=outliers_idx).reset_index(drop=True)

X_train = df_train_limpo.drop(columns=[TARGET])
y_train = df_train_limpo[TARGET]
X_test = df_test.drop(columns=[TARGET])
y_test = df_test[TARGET]

print(f'Treino: {X_train.shape} (removido(s) {len(outliers_idx)} outlier(s)) | Teste: {X_test.shape}')
''')

# =====================================================================
# Variante G2: resumo das decisões no lugar da AED e das comparações
# =====================================================================
PULAR = False
if G2:
    md(r'''
## 3. Decisões de limpeza (resumo da análise exploratória)

A análise exploratória e as comparações de qualidade dos dados foram feitas **antes desta etapa, só com o treino**. Abaixo estão as decisões que vieram delas. Elas viram etapas do pipeline (Seções 5 e 6) ou parâmetros testados na validação cruzada (Seção 7).

| Diagnóstico | Técnicas comparadas | Decisão |
|---|---|---|
| `NA` em garagem, porão, piscina, lareira, cerca e `MasVnrType` significa **"não possui"** (`data_description.txt`) | Leitura da documentação | Categoria `'None'` e área `0`, no `FeatureEngineer` |
| `LotFrontage` com ~18% ausente | Média, mediana, KNN, MICE (BayesianRidge e Random Forest) e mediana por bairro | Três estratégias viram opção do pipeline, e a validação cruzada decide (Seção 7.3) |
| Casa de 4.676 pés² vendida por US$ 184.750 (venda parcial) | IQR, Tukey, z-score, MAD, Isolation Forest, LOF e Mahalanobis | Removida **só do treino** (regra do autor da base: > 4.000 pés² e < US$ 300 mil) |
| Preço com assimetria positiva (skew ≈ 1,9) | Log, Box-Cox, Yeo-Johnson | Log no alvo (`TransformedTargetRegressor`); Yeo-Johnson nas numéricas assimétricas |
| Variância quase nula (> 95% em uma classe) | `VarianceThreshold`, frequência da classe dominante | Removidas: `Alley`, `Utilities`, `Street`, `Condition2`, `RoofMatl`, `Heating`, `PoolQC`, `PoolArea`, `MiscFeature`, `MiscVal`, `3SsnPorch`, `LowQualFinSF` |
| Multicolinearidade (\|r\| > 0,8) | Matriz de correlação | Saem `GarageArea`, `GarageYrBlt` e `TotRmsAbvGrd`; fica a variável mais correlacionada com o preço |

A remoção de linhas (outlier) não pode ficar dentro de um `Pipeline`, porque transformadores do scikit-learn não removem amostras. Por isso ela é feita aqui, **só no treino**. Todo o resto fica **dentro do pipeline**.
''')
    code(r'''
regra_outlier = (df_train['GrLivArea'] > 4000) & (df_train[TARGET] < 300000)
display(df_train.loc[regra_outlier, ['GrLivArea', 'OverallQual', 'SaleCondition', 'Neighborhood', TARGET]])

df_train_limpo = df_train[~regra_outlier].reset_index(drop=True)
X_train = df_train_limpo.drop(columns=[TARGET])
y_train = df_train_limpo[TARGET]
X_test = df_test.drop(columns=[TARGET])
y_test = df_test[TARGET]
print(f'Treino: {X_train.shape} (removido(s) {int(regra_outlier.sum())} outlier(s)) | Teste: {X_test.shape}')
''')

# =====================================================================
# 6. VITRINE DE TRANSFORMAÇÕES
# =====================================================================
md(r'''
## 6. Vitrine de transformações (demonstração)

Como pede o enunciado, demonstro as técnicas da disciplina **mesmo que o modelo final não use todas**. No fim de cada bloco indico se a técnica entra no pipeline final e por quê. Tudo é calculado **só com o treino**.

### 6.1 Discretização (binning)
''')

code(r'''
area = X_train['GrLivArea']
log_bins = np.logspace(np.log10(area.min()), np.log10(area.max()), num=5)
kmeans = KMeans(n_clusters=4, n_init='auto', random_state=SEED).fit(area.values.reshape(-1, 1))
# Reordena os rótulos do KMeans pelo centro do cluster (0 = menor área)
ordem_k = np.argsort(np.argsort(kmeans.cluster_centers_.ravel()))

disc = pd.DataFrame({
    'Larguras iguais (cut)': pd.cut(area, bins=4, labels=False),
    'Frequências iguais (qcut)': pd.qcut(area, q=4, labels=False),
    'Logarítmica': pd.cut(area, bins=log_bins, labels=False, include_lowest=True),
    'K-means': ordem_k[kmeans.labels_],
})
fig, axes = plt.subplots(1, 4, figsize=(20, 3.8), sharey=True)
for ax, col in zip(axes, disc.columns):
    cont = disc[col].value_counts().sort_index()
    ax.bar(cont.index.astype(str), cont.values, color='teal'); ax.set_title(col); ax.set_xlabel('faixa')
axes[0].set_ylabel('nº de casas'); plt.suptitle('GrLivArea discretizada em 4 faixas', y=1.03); plt.show()

# Mesma ideia com o KBinsDiscretizer (pode ser usado dentro de um Pipeline)
kb = {s: KBinsDiscretizer(n_bins=4, encode='ordinal', strategy=s).fit(X_train[['GrLivArea']])
      for s in ['uniform', 'quantile', 'kmeans']}
pd.DataFrame({s: np.round(k.bin_edges_[0], 0) for s, k in kb.items()}).rename_axis('limites')
''')

md(r'''
- **Larguras iguais** cria uma faixa quase vazia por causa da cauda longa (sensível a outliers).
- **Frequências iguais** distribui as casas por igual (robusto a outliers).
- **Logarítmica** funciona bem para a assimetria positiva da área.
- **K-means** acha cortes "naturais" quando não conhecemos o padrão.

**No pipeline final?** Não para as áreas. Modelos lineares e de árvore aproveitam melhor a variável contínua, e discretizar perderia informação. A ideia aparece de outra forma: o `pd.qcut` estratificou a divisão treino/teste (Seção 2).

### 6.2 Codificação de categóricas: One-Hot, Ordinal, Target Encoding e fatorização
''')

code(r'''
amostra = X_train[['BldgType', 'KitchenQual', 'Neighborhood']].head(6)

# One-Hot (nominais, sem ordem). drop='first' gera o "dummy encoding" (n-1 colunas)
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(X_train[['BldgType']])
print('One-Hot de BldgType:', ohe.get_feature_names_out().tolist())

# Ordinal (categorias com ordem intrínseca)
ordem_qualidade = ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex']
oe = OrdinalEncoder(categories=[ordem_qualidade]).fit(X_train[['KitchenQual']])

# Target Encoding (alta cardinalidade): troca a categoria pela média suavizada do alvo (log do preço)
te = TargetEncoder(target_type='continuous', smooth='auto', random_state=SEED)
te.fit(X_train[['Neighborhood']], np.log1p(y_train))

demo = amostra.copy()
demo[ohe.get_feature_names_out()] = ohe.transform(amostra[['BldgType']]).astype(int)
demo['KitchenQual_ord'] = oe.transform(amostra[['KitchenQual']]).ravel()
demo['Neighborhood_TE'] = te.transform(amostra[['Neighborhood']]).ravel().round(3)
demo['Neighborhood_factorize'] = pd.factorize(X_train['Neighborhood'])[0][:6]   # só curiosidade: cria ordem falsa
demo
''')

code(r'''
# Efeito da suavização do TargetEncoder: bairros com poucas casas são "puxados" para a média geral
cont = X_train['Neighborhood'].value_counts()
med_log = np.log1p(y_train).groupby(X_train['Neighborhood']).mean()
viz = pd.DataFrame({'n_casas': cont, 'média_bruta': med_log})
for s in [1.0, 'auto', 100.0]:
    enc = TargetEncoder(target_type='continuous', smooth=s).fit(X_train[['Neighborhood']], np.log1p(y_train))
    viz[f'smooth={s}'] = enc.encodings_[0][pd.Index(enc.categories_[0]).get_indexer(viz.index)]
viz.sort_values('n_casas').head(6).round(3)
''')

md(r'''
**No pipeline final?**
- **One-Hot** para as nominais de baixa cardinalidade, com `min_frequency=0.01` para agrupar categorias raras (menos de 1% das casas) em uma classe "infrequente", que é o "agrupar em Outros" da aula.
- **Ordinal** para as 15 escalas de qualidade e acabamento.
- **TargetEncoder** para as nominais de alta cardinalidade (`Neighborhood`, `Exterior1st/2nd`, `MSSubClass`). Dentro do `fit_transform` ele usa *cross-fitting* interno, o que evita vazamento do alvo.

### 6.3 Variáveis cíclicas (mês da venda)
''')

code(r'''
mes = X_train['MoSold']
ciclo = pd.DataFrame({'MoSold': mes,
                      'Mes_sin': np.sin(2 * np.pi * (mes - 1) / 12),
                      'Mes_cos': np.cos(2 * np.pi * (mes - 1) / 12)})
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
X_train['MoSold'].value_counts().sort_index().plot(kind='bar', ax=ax[0], color='teal')
ax[0].set_title('Vendas por mês: pico no verão americano')
sc = ax[1].scatter(ciclo['Mes_sin'], ciclo['Mes_cos'], c=ciclo['MoSold'], cmap='twilight', s=60)
plt.colorbar(sc, ax=ax[1], label='mês'); ax[1].set_aspect('equal')
ax[1].set_title('Codificação cíclica: dezembro fica ao lado de janeiro')
plt.tight_layout(); plt.show()
''')

md(r'''
**No pipeline final?** Sim. `Mes_sin` e `Mes_cos` são criados no `FeatureEngineer` e substituem `MoSold`.

### 6.4 Correção de assimetria: Log, Box-Cox e Yeo-Johnson
''')

code(r'''
skew_cols = ['LotArea', 'GrLivArea', 'MasVnrArea', 'OpenPorchSF', 'WoodDeckSF', 'BsmtFinSF1', '1stFlrSF']
linhas = []
for c in skew_cols:
    v = X_train[c].fillna(0)
    linha = {'variável': c, 'original': v.skew(), 'log1p': np.log1p(v).skew()}
    linha['Box-Cox'] = pd.Series(stats.boxcox(v)[0]).skew() if (v > 0).all() else np.nan  # exige x > 0
    linha['Yeo-Johnson'] = pd.Series(PowerTransformer(method='yeo-johnson').fit_transform(v.to_frame()).ravel()).skew()
    linhas.append(linha)
tab_skew = pd.DataFrame(linhas).set_index('variável').round(2)
display(tab_skew)

fig, ax = plt.subplots(1, 4, figsize=(20, 3.8))
v = X_train['LotArea']
for a, (nome, dados) in zip(ax, [('original', v), ('log1p', np.log1p(v)), ('Box-Cox', stats.boxcox(v)[0]),
                                 ('Yeo-Johnson', PowerTransformer().fit_transform(v.to_frame()).ravel())]):
    sns.histplot(dados, kde=True, ax=a, bins=40); a.set_title(f'LotArea | {nome} | skew={pd.Series(dados).skew():.2f}')
plt.tight_layout(); plt.show()
''')

md(r'''
O Box-Cox só aceita valores > 0 (não funciona com áreas zeradas, como varanda ou porão inexistentes). O **Yeo-Johnson** aceita zeros e negativos e é o mais robusto. **No pipeline final:** `PowerTransformer(method='yeo-johnson')` nas numéricas com |skew| > 0,75, com os lambdas aprendidos **só no treino**.

### 6.5 Escalonamento: StandardScaler, MinMaxScaler e RobustScaler
''')

code(r'''
duas = X_train[['LotArea', 'GrLivArea']]
escalas = {'Original': duas.values,
           'StandardScaler': StandardScaler().fit_transform(duas),
           'MinMaxScaler': MinMaxScaler().fit_transform(duas),
           'RobustScaler': RobustScaler().fit_transform(duas)}
fig, axes = plt.subplots(1, 4, figsize=(22, 3.8))
for ax, (nome, arr) in zip(axes, escalas.items()):
    for i, col in enumerate(duas.columns):
        sns.kdeplot(arr[:, i], ax=ax, fill=True, label=col, clip=(np.percentile(arr[:, i], .5), np.percentile(arr[:, i], 99.5)))
    ax.set_title(nome); ax.legend()
plt.tight_layout(); plt.show()
pd.DataFrame({k: [v[:, 0].mean(), v[:, 0].std(), np.median(v[:, 0]), v[:, 0].min(), v[:, 0].max()]
              for k, v in escalas.items()}, index=['média', 'desvio', 'mediana', 'mín', 'máx']).round(2).T
''')

md(r'''
**No pipeline final:** `StandardScaler` como padrão. A escolha **entre Standard e Robust** vira um **hiperparâmetro** testado na Seção 10. O MinMax é sensível a outliers (uma única casa enorme comprime todas as outras perto de 0), por isso não é usado.

### 6.6 Redução de dimensionalidade com PCA
''')

code(r'''
num_treino = X_train.select_dtypes('number').drop(columns=['Id'])
pca_prep = Pipeline([('imp', SimpleImputer(strategy='median')), ('pt', PowerTransformer())])
Z_pca = pca_prep.fit_transform(num_treino)
pca = PCA().fit(Z_pca)
acum = np.cumsum(pca.explained_variance_ratio_)
n90 = int(np.argmax(acum >= 0.90) + 1)

fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
ax[0].plot(range(1, len(acum)+1), acum, marker='o', ms=3)
ax[0].axhline(.9, color='r', ls='--'); ax[0].axvline(n90, color='r', ls=':')
ax[0].set_title(f'Variância acumulada: {n90} de {len(acum)} componentes explicam 90%')
ax[0].set_xlabel('nº de componentes')
pcs = pca.transform(Z_pca)[:, :2]
sc = ax[1].scatter(pcs[:, 0], pcs[:, 1], c=np.log1p(y_train), cmap='viridis', s=10)
plt.colorbar(sc, ax=ax[1], label='log(preço)'); ax[1].set_title('Casas projetadas nas 2 primeiras componentes')
ax[1].set_xlabel('PC1'); ax[1].set_ylabel('PC2'); plt.tight_layout(); plt.show()
''')

md(r'''
A PC1 sozinha já ordena as casas por preço (gradiente de cor), porque resume "tamanho e qualidade". Mas, como vimos em aula, **variância não é a mesma coisa que poder preditivo**: o PCA não olha o alvo. **No pipeline final:** o PCA entra como **opção de hiperparâmetro** na Seção 10 (`'passthrough'` x `PCA` x `SelectKBest`), e a validação cruzada decide.

### 6.7 Interações polinomiais e seleção automática de atributos
''')

code(r'''
sub = X_train[['GrLivArea', 'OverallQual', 'YearBuilt']]
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
P = pd.DataFrame(poly.fit_transform(sub), columns=poly.get_feature_names_out())
print('Colunas geradas:', P.columns.tolist())

# Qual interação mais "explica" o preço? (informação mútua, seleção não linear)
mi = pd.Series(mutual_info_regression(StandardScaler().fit_transform(P), np.log1p(y_train), random_state=SEED),
               index=P.columns).sort_values(ascending=False)
sel = SelectKBest(f_regression, k=3).fit(P, np.log1p(y_train))
pd.DataFrame({'informação_mútua': mi.round(3), 'SelectKBest(k=3)': pd.Series(sel.get_support(), index=P.columns)})
''')

md(r'''
A interação `GrLivArea × OverallQual` tem a maior informação mútua com o preço: tamanho sozinho não basta, precisa de qualidade. **No pipeline final:** em vez de gerar todas as interações com `PolynomialFeatures` (o que explode o número de colunas: seriam centenas), crio à mão as interações com sentido de negócio (Seção 7). `SelectKBest` entra como opção de hiperparâmetro.
''')

# =====================================================================
# 7. FEATURE ENGINEERING
# =====================================================================
md(r'''
## 7. Engenharia de atributos

"O diferencial do cientista de dados está em agregar informação ao conjunto de dados." Encapsulo toda a engenharia de atributos em um **transformador próprio do scikit-learn** (`BaseEstimator` + `TransformerMixin`). Vantagens:
- Ele roda **dentro do Pipeline**, então é reaplicado igualzinho no teste e em dados novos.
- O que precisa ser aprendido (medianas de `LotFrontage` por bairro) é aprendido no `fit`, **só com os dados de treino de cada dobra**, sem vazamento.

| Tipo | Novas variáveis |
|---|---|
| Ausentes estruturais | `NA` → `'None'` nas categóricas de "não possui" e `0` nas áreas correspondentes |
| Imputação por domínio | `LotFrontage` ← mediana do bairro (aprendida no `fit`) |
| Temporais | `IdadeCasa`, `AnosDesdeReforma`, `FoiReformada`, `CasaNova` (vendida no ano da construção) |
| Somas (agregação) | `AreaTotal` (porão + 1º + 2º andar), `BanheirosTotais`, `AreaVarandas` |
| Razões | `AreaPorComodo`, `LoteConstruido` (área habitável / área do lote) |
| Interações | `QualidadeXArea` (OverallQual × GrLivArea), `QualidadeXCondicao`, `QualidadeXIdade` |
| Binárias (presença) | `TemPiscina`, `Tem2oAndar`, `TemGaragem`, `TemPorao`, `TemLareira` |
| Cíclicas | `Mes_sin`, `Mes_cos` (substituem `MoSold`) |
| Tipos | `MSSubClass`, `YrSold` → categóricas (são códigos, não grandezas) |
| Remoções | `Id`, variância quase nula, multicolinearidade (Seções 4.3 e 4.4) |
''')

code(r'''
# Colunas em que NA significa "não possui" (data_description.txt)
COLS_NA_NONE = ['Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
                'FireplaceQu', 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                'PoolQC', 'Fence', 'MiscFeature', 'MasVnrType']
COLS_NA_ZERO = ['MasVnrArea', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                'BsmtFullBath', 'BsmtHalfBath', 'GarageCars', 'GarageArea']
# Decisões das Seções 4.3 (variância quase nula) e 4.4 (multicolinearidade)
COLS_REMOVER = ['Id', 'Alley', 'Utilities', 'Street', 'Condition2', 'RoofMatl', 'Heating', 'PoolQC', 'PoolArea',
                'MiscFeature', 'MiscVal', '3SsnPorch', 'LowQualFinSF',
                'GarageArea', 'GarageYrBlt', 'TotRmsAbvGrd', 'MoSold']


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Limpeza estrutural + engenharia de atributos para a base House Prices.

    Parâmetros
    ----------
    criar_atributos : bool
        Se False, faz só a limpeza (útil para medir o ganho da engenharia de atributos).
    imputar_frente_bairro : bool
        Se True, imputa LotFrontage pela mediana do bairro; se False, deixa para o imputador do pipeline.
    remover : list
        Colunas a remover ao final.
    """

    def __init__(self, criar_atributos=True, imputar_frente_bairro=True, remover=COLS_REMOVER):
        self.criar_atributos = criar_atributos
        self.imputar_frente_bairro = imputar_frente_bairro
        self.remover = remover

    def fit(self, X, y=None):
        X = X.copy()
        # Aprende (só no treino) a mediana da testada do lote por bairro, mais a mediana geral como reserva
        self.mediana_frente_bairro_ = X.groupby('Neighborhood')['LotFrontage'].median()
        self.mediana_frente_geral_ = X['LotFrontage'].median()
        return self

    def transform(self, X):
        X = X.copy()
        # ---------- 1. Ausentes estruturais ----------
        for c in COLS_NA_NONE:
            if c in X:
                X[c] = X[c].fillna('None')
        for c in COLS_NA_ZERO:
            if c in X:
                X[c] = X[c].fillna(0)
        X['Functional'] = X['Functional'].fillna('Typ')  # data_description: assumir "típico"

        # ---------- 2. Imputação por conhecimento do domínio ----------
        if self.imputar_frente_bairro:
            frente_bairro = X['Neighborhood'].map(self.mediana_frente_bairro_).astype(float)
            X['LotFrontage'] = X['LotFrontage'].fillna(frente_bairro).fillna(self.mediana_frente_geral_)

        # ---------- 3. Tipos: códigos numéricos que são categorias ----------
        X['MSSubClass'] = 'SC' + X['MSSubClass'].astype(str)
        X['YrSold'] = X['YrSold'].astype(int)

        if self.criar_atributos:
            # ---------- 4. Temporais ----------
            X['IdadeCasa'] = (X['YrSold'] - X['YearBuilt']).clip(lower=0)
            X['AnosDesdeReforma'] = (X['YrSold'] - X['YearRemodAdd']).clip(lower=0)
            X['FoiReformada'] = (X['YearRemodAdd'] != X['YearBuilt']).astype(int)
            X['CasaNova'] = (X['YrSold'] == X['YearBuilt']).astype(int)
            # ---------- 5. Somas ----------
            X['AreaTotal'] = X['TotalBsmtSF'] + X['1stFlrSF'] + X['2ndFlrSF']
            X['BanheirosTotais'] = (X['FullBath'] + 0.5 * X['HalfBath']
                                    + X['BsmtFullBath'] + 0.5 * X['BsmtHalfBath'])
            X['AreaVarandas'] = (X['OpenPorchSF'] + X['EnclosedPorch'] + X['3SsnPorch']
                                 + X['ScreenPorch'] + X['WoodDeckSF'])
            # ---------- 6. Razões ----------
            X['AreaPorComodo'] = X['GrLivArea'] / X['TotRmsAbvGrd'].replace(0, np.nan)
            X['LoteConstruido'] = X['GrLivArea'] / X['LotArea']
            # ---------- 7. Interações ----------
            X['QualidadeXArea'] = X['OverallQual'] * X['GrLivArea']
            X['QualidadeXCondicao'] = X['OverallQual'] * X['OverallCond']
            X['QualidadeXIdade'] = X['OverallQual'] / (1 + X['IdadeCasa'])
            # ---------- 8. Binárias de presença ----------
            X['TemPiscina'] = (X['PoolArea'] > 0).astype(int)
            X['Tem2oAndar'] = (X['2ndFlrSF'] > 0).astype(int)
            X['TemGaragem'] = (X['GarageCars'] > 0).astype(int)
            X['TemPorao'] = (X['TotalBsmtSF'] > 0).astype(int)
            X['TemLareira'] = (X['Fireplaces'] > 0).astype(int)
            # ---------- 9. Cíclicas ----------
            X['Mes_sin'] = np.sin(2 * np.pi * (X['MoSold'] - 1) / 12)
            X['Mes_cos'] = np.cos(2 * np.pi * (X['MoSold'] - 1) / 12)

        X['YrSold'] = 'Y' + X['YrSold'].astype(str)   # ano da venda como categoria (efeito crise 2008)
        return X.drop(columns=[c for c in self.remover if c in X.columns])


fe = FeatureEngineer().fit(X_train)
X_train_fe = fe.transform(X_train)
print('Antes:', X_train.shape, '| Depois:', X_train_fe.shape)
print('Ausentes restantes:', X_train_fe.isna().sum()[lambda s: s > 0].to_dict())
''')

code(r'''
# As novas variáveis ajudam? Correlação de Spearman com o preço, comparada às originais mais fortes
novas = ['QualidadeXArea', 'AreaTotal', 'BanheirosTotais', 'IdadeCasa', 'AnosDesdeReforma', 'QualidadeXIdade',
         'AreaVarandas', 'AreaPorComodo', 'TemLareira', 'TemGaragem', 'Tem2oAndar', 'CasaNova',
         'LoteConstruido', 'QualidadeXCondicao', 'Mes_cos', 'Mes_sin']
originais = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'YearBuilt', 'FullBath']
cmp = X_train_fe[novas + originais].corrwith(y_train, method='spearman').rename('spearman').to_frame()
cmp['origem'] = np.where(cmp.index.isin(novas), 'nova', 'original')
cmp = cmp.reindex(cmp['spearman'].abs().sort_values().index)

plt.figure(figsize=(10, 7))
plt.barh(cmp.index, cmp['spearman'], color=np.where(cmp['origem'] == 'nova', 'darkorange', 'steelblue'))
plt.axvline(0, color='k', lw=.8)
plt.title('Correlação com SalePrice: novas (laranja) x originais (azul)'); plt.show()
''')

md(r'''
`QualidadeXArea`, `AreaTotal` e `BanheirosTotais` correlacionam com o preço **mais do que qualquer variável original**. As temporais (`IdadeCasa`, `AnosDesdeReforma`) têm relação negativa forte, como esperado. A codificação cíclica do mês quase não se relaciona com o preço, e tudo bem: a demonstração é válida e a seleção/regularização decide se ela fica. O ganho real da engenharia de atributos é medido **com validação cruzada** na Seção 9.3.
''')

# =====================================================================
# 8. PIPELINE
# =====================================================================
md(r'''
## 8. Pipeline completo de pré-processamento

As colunas são agrupadas **por tipo de tratamento**, não por tipo de variável:

| Bloco | Colunas | Etapas |
|---|---|---|
| `num_assim` | numéricas com \|skew\| > 0,75 | MICE (`IterativeImputer`) + indicador → Yeo-Johnson → escala |
| `num` | demais numéricas contínuas/discretas | MICE + indicador → escala |
| `bin` | binárias 0/1 criadas | passam direto |
| `ord` | 15 escalas de qualidade/acabamento | `'None'` → `OrdinalEncoder` com ordem explícita → escala |
| `nom` | nominais de baixa cardinalidade | moda → `OneHotEncoder(min_frequency=1%)` |
| `alta_card` | nominais com > 10 categorias | moda → `TargetEncoder` |

Depois vêm a etapa opcional de **seleção/redução** (`'passthrough'`, `PCA` ou `SelectKBest`, escolhida pela validação cruzada) e o **modelo**. Por fora de tudo, o `TransformedTargetRegressor` aplica `log1p` no alvo para o treino e `expm1` na previsão, de modo que as previsões saem em dólares.
''')

code(r'''
ORDINAIS = {
    'ExterQual': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'], 'ExterCond': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'BsmtQual': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'], 'BsmtCond': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'HeatingQC': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'], 'KitchenQual': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'FireplaceQu': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'], 'GarageQual': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'GarageCond': ['None', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],
    'BsmtExposure': ['None', 'No', 'Mn', 'Av', 'Gd'],
    'BsmtFinType1': ['None', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'],
    'BsmtFinType2': ['None', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'],
    'GarageFinish': ['None', 'Unf', 'RFn', 'Fin'],
    'Functional': ['Sal', 'Sev', 'Maj2', 'Maj1', 'Mod', 'Min2', 'Min1', 'Typ'],
    'CentralAir': ['N', 'Y'],
}

# Grupos de colunas definidos a partir do TREINO já com a engenharia de atributos
num_fe = X_train_fe.select_dtypes('number').columns
BINARIAS = [c for c in num_fe if set(X_train_fe[c].dropna().unique()) <= {0, 1}]
continuas = [c for c in num_fe if c not in BINARIAS]
skew_fe = X_train_fe[continuas].skew().abs()
NUM_ASSIM = skew_fe[skew_fe > 0.75].index.tolist()
NUM_SIM = [c for c in continuas if c not in NUM_ASSIM]
cat_fe = [c for c in X_train_fe.columns if c not in num_fe and c not in ORDINAIS]
ALTA_CARD = [c for c in cat_fe if X_train_fe[c].nunique() > 10]
NOMINAIS = [c for c in cat_fe if c not in ALTA_CARD]

for nome, cols in [('NUM_ASSIM', NUM_ASSIM), ('NUM_SIM', NUM_SIM), ('BINARIAS', BINARIAS),
                   ('ORDINAIS', list(ORDINAIS)), ('NOMINAIS', NOMINAIS), ('ALTA_CARD', ALTA_CARD)]:
    print(f'{nome:10s} ({len(cols):2d}): {cols}')
''')

code(r'''
class ColunasPresentes:
    """Seletor de colunas para o ColumnTransformer: usa só as colunas da lista que existem no DataFrame.
    Permite desligar a engenharia de atributos sem quebrar o pipeline."""
    def __init__(self, colunas):
        self.colunas = list(colunas)
    def __call__(self, X):
        return [c for c in self.colunas if c in X.columns]


def construir_preprocessador(escala=StandardScaler, imputador='bairro'):
    """Monta o ColumnTransformer. `escala` e `imputador` viram hiperparâmetros (Seções 9.3 e 10)."""
    def imp():
        if imputador == 'mice':
            return IterativeImputer(random_state=SEED, max_iter=10, add_indicator=True)
        return SimpleImputer(strategy='median', add_indicator=True)
    ord_cols = list(ORDINAIS)

    return ColumnTransformer(transformers=[
        ('num_assim', Pipeline([('imp', imp()), ('yeo', PowerTransformer(method='yeo-johnson', standardize=False)),
                                ('esc', escala())]), ColunasPresentes(NUM_ASSIM)),
        ('num', Pipeline([('imp', imp()), ('esc', escala())]), ColunasPresentes(NUM_SIM)),
        ('bin', 'passthrough', ColunasPresentes(BINARIAS)),
        ('ord', Pipeline([('imp', SimpleImputer(strategy='constant', fill_value='None')),
                          ('enc', OrdinalEncoder(categories=list(ORDINAIS.values()),
                                                 handle_unknown='use_encoded_value', unknown_value=-1)),
                          ('esc', escala())]), ord_cols),
        ('nom', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('ohe', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=0.01,
                                                sparse_output=False))]), ColunasPresentes(NOMINAIS)),
        ('alta_card', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                                ('te', TargetEncoder(target_type='continuous', random_state=SEED)),
                                ('esc', escala())]), ColunasPresentes(ALTA_CARD)),
    ], remainder='drop', verbose_feature_names_out=True)


IMPUTADOR = 'bairro'   # padrão; a Seção 9.3 compara 'bairro', 'mediana' e 'mice' e escolhe o melhor


def construir_modelo(estimador, escala=StandardScaler, imputador=None, selecao='passthrough',
                     criar_atributos=True):
    """Pipeline completo: engenharia de atributos → pré-processamento → seleção → modelo, com alvo em log.

    imputador: 'bairro' (LotFrontage pela mediana do bairro, no FeatureEngineer), 'mediana' (SimpleImputer)
               ou 'mice' (IterativeImputer). Os dois últimos também criam colunas indicadoras de imputação.
    """
    imputador = imputador or IMPUTADOR
    pipe = Pipeline([
        ('fe', FeatureEngineer(criar_atributos=criar_atributos, imputar_frente_bairro=(imputador == 'bairro'))),
        ('prep', construir_preprocessador(escala, imputador)),
        ('selecao', selecao),
        ('modelo', estimador),
    ])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


modelo_exemplo = construir_modelo(Ridge(alpha=10))
modelo_exemplo.fit(X_train, y_train)
n_saida = modelo_exemplo.regressor_.named_steps['prep'].transform(
    modelo_exemplo.regressor_.named_steps['fe'].transform(X_train)).shape[1]
print(f'Colunas brutas: {X_train.shape[1]} → após engenharia: {X_train_fe.shape[1]} → entrando no modelo: {n_saida}')
modelo_exemplo   # diagrama interativo do pipeline
''')

md(r'''
### 8.1 Por que o pipeline importa: demonstração de vazamento de dados

Repito o experimento da aula com o exemplo de cruzamento de categorias que vimos (`Bairro_Condicao`). Crio a variável `Bairro × Qualidade × Tipo`, com centenas de categorias e muitas delas raras, e a codifico com `TargetEncoder`. Comparo duas versões:
- **Errada:** o encoder é ajustado no treino inteiro e só depois faço a validação cruzada. O encoder já "viu" o preço das casas de validação.
- **Certa:** o encoder fica dentro de um `Pipeline` e é reajustado em cada dobra.
''')

code(r'''
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

def rmsle(y_true, y_pred):
    """RMSE no log do preço, a métrica oficial da competição."""
    return np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(np.clip(y_pred, 0, None))))

def base_vazamento(X):
    return pd.DataFrame({'OverallQual': X['OverallQual'], 'logArea': np.log1p(X['GrLivArea']),
                         'Bairro_Qual_Tipo': X['Neighborhood'] + '_' + X['OverallQual'].astype(str)
                                             + '_' + X['MSSubClass'].astype(str)})

Xl, Xl_teste = base_vazamento(X_train), base_vazamento(X_test)
print('Categorias em Bairro_Qual_Tipo:', Xl['Bairro_Qual_Tipo'].nunique(), '| casas no treino:', len(Xl))
codificador = lambda: ColumnTransformer([('te', TargetEncoder(target_type='continuous', random_state=SEED),
                                          ['Bairro_Qual_Tipo'])], remainder='passthrough')

# ERRADO: o encoder aprende a média do preço de cada categoria usando TODAS as casas (inclusive as de validação)
X_vazado = codificador().fit(Xl, np.log1p(y_train)).transform(Xl)
erro_vazado = -cross_val_score(LinearRegression(), X_vazado, np.log1p(y_train), cv=kf,
                               scoring='neg_root_mean_squared_error').mean()

# CERTO: o encoder fica dentro do pipeline e é reajustado em cada dobra
pipe_certo = Pipeline([('te', codificador()), ('lr', LinearRegression())])
erro_certo = -cross_val_score(pipe_certo, Xl, np.log1p(y_train), cv=kf, scoring='neg_root_mean_squared_error').mean()

# A prova: desempenho real em casas nunca vistas (conjunto de teste, consultado só para esta demonstração)
erro_real = np.sqrt(mean_squared_error(np.log1p(y_test),
                                       pipe_certo.fit(Xl, np.log1p(y_train)).predict(Xl_teste)))
print(f'RMSLE na validação COM vazamento:  {erro_vazado:.4f}   <- otimista e falso')
print(f'RMSLE na validação SEM vazamento:  {erro_certo:.4f}')
print(f'RMSLE real em casas novas (teste): {erro_real:.4f}')
''')

md(r'''
Com vazamento, a validação promete um RMSLE de ~0,13, **cerca de 27% menor** do que o honesto (~0,18). O encoder "decorou" o preço médio de categorias com 1 ou 2 casas, e essas mesmas casas estavam na validação. O erro real em casas novas (~0,22) confirma que 0,13 era ilusão. A estimativa sem vazamento é bem mais realista; a diferença que sobra vem de uma casa anômala do teste, discutida na Seção 11.

**Observação:** esta demonstração consulta o teste uma única vez, para fins didáticos, com um modelo descartável que não é usado em nenhuma escolha posterior. A partir daqui **todas** as avaliações usam o pipeline completo, e o teste volta a ficar trancado até a Seção 11.
''')

# =====================================================================
# 9. CROSS-VALIDATION
# =====================================================================
md(r'''
## 9. Validação cruzada e comparação de modelos

### 9.1 Estratégia
- **K-Fold com k = 5, embaralhado e com semente fixa:** cada casa do treino é usada 4 vezes para treinar e 1 vez para validar. A mesma divisão (`kf`) é usada para **todos** os modelos, o que permite uma comparação pareada e justa.
- O **conjunto de teste continua trancado**.
- **Métricas:**
  - **RMSLE** (RMSE do log; principal, mede erro relativo e é a métrica do Kaggle);
  - **RMSE** e **MAE** em dólares (interpretáveis);
  - **R²** (proporção da variância explicada);
  - **MAPE** (erro percentual médio).

### 9.2 As "tribos" do aprendizado de máquina (Pedro Domingos, visto em aula)
Comparo um representante de cada tribo, todos com o **mesmo** pré-processamento. Os modelos sensíveis a distância e escala (KNN, SVR, redes neurais) se beneficiam diretamente da padronização feita no pipeline.
''')

code(r'''
SCORING = {
    'RMSLE': make_scorer(rmsle, greater_is_better=False),
    'RMSE': 'neg_root_mean_squared_error',
    'MAE': 'neg_mean_absolute_error',
    'R2': 'r2',
    'MAPE': 'neg_mean_absolute_percentage_error',
}

modelos = {
    'Baseline (mediana)':        ('Referência', DummyRegressor(strategy='median')),
    'Regressão Linear':          ('Estatística clássica', LinearRegression()),
    'Ridge':                     ('Estatística clássica', Ridge(alpha=10)),
    'Lasso':                     ('Estatística clássica', Lasso(alpha=0.0005, max_iter=50000)),
    'ElasticNet':                ('Estatística clássica', ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=50000)),
    'BayesianRidge':             ('Bayesianos', BayesianRidge()),
    'KNN (k=10)':                ('Analogistas', KNeighborsRegressor(n_neighbors=10, weights='distance')),
    'SVR (RBF)':                 ('Analogistas', SVR(C=1.0, epsilon=0.01, gamma='scale')),
    'Árvore de Decisão':         ('Simbolistas', DecisionTreeRegressor(max_depth=8, random_state=SEED)),
    'Random Forest':             ('Simbolistas', RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)),
    'Gradient Boosting':         ('Simbolistas', GradientBoostingRegressor(random_state=SEED)),
    'Rede Neural (MLP)':         ('Conexionistas', MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=2000,
                                                                early_stopping=True, random_state=SEED)),
}

def avaliar_cv(modelo, X=X_train, y=y_train, cv=kf):
    """Roda cross_validate e devolve médias e desvios (métricas positivas)."""
    r = cross_validate(modelo, X, y, cv=cv, scoring=SCORING, n_jobs=-1, return_train_score=True)
    saida = {}
    for m in SCORING:
        v = -r[f'test_{m}'] if m != 'R2' else r[f'test_{m}']
        saida[m] = v.mean(); saida[f'{m}_dp'] = v.std()
    saida['RMSLE_treino'] = -r['train_RMSLE'].mean()
    saida['tempo_s'] = r['fit_time'].mean()
    saida['_folds_RMSLE'] = -r['test_RMSLE']
    return saida

t0 = time.time()
resultados_cv = {}
for nome, (tribo, est) in modelos.items():
    resultados_cv[nome] = {'tribo': tribo, **avaliar_cv(construir_modelo(est))}
print(f'Validação cruzada concluída em {time.time()-t0:.0f}s')

tab_cv = pd.DataFrame(resultados_cv).T.drop(columns='_folds_RMSLE')
tab_cv = tab_cv.astype({c: float for c in tab_cv.columns if c != 'tribo'}).sort_values('RMSLE')
tab_cv['MAPE'] *= 100; tab_cv['MAPE_dp'] *= 100
(tab_cv[['tribo', 'RMSLE', 'RMSLE_dp', 'RMSLE_treino', 'RMSE', 'MAE', 'R2', 'MAPE', 'tempo_s']]
 .style.format({'RMSLE': '{:.4f}', 'RMSLE_dp': '{:.4f}', 'RMSLE_treino': '{:.4f}', 'RMSE': '${:,.0f}',
                'MAE': '${:,.0f}', 'R2': '{:.3f}', 'MAPE': '{:.1f}%', 'tempo_s': '{:.1f}'})
 .background_gradient(subset=['RMSLE'], cmap='RdYlGn_r'))
''')

code(r'''
folds = pd.DataFrame({k: v['_folds_RMSLE'] for k, v in resultados_cv.items()})
folds = folds[tab_cv.index.drop('Baseline (mediana)')]
plt.figure(figsize=(14, 5))
sns.boxplot(data=folds, orient='h', palette='viridis')
sns.stripplot(data=folds, orient='h', color='k', size=4)
plt.xlabel('RMSLE em cada uma das 5 dobras (menor = melhor)')
plt.title('Distribuição do erro na validação cruzada por modelo'); plt.show()
''')

md(r'''
**Leitura:**
- Todos os modelos ficam muito melhores que o **baseline**, que chuta a mediana para todo mundo.
- Os **modelos lineares regularizados** (BayesianRidge, Ridge, ElasticNet, Lasso) lideram, com RMSLE ≈ 0,111 (erro típico de ~8% no preço). Isso faz sentido: depois do log no alvo e de Yeo-Johnson nas áreas, a relação ficou aproximadamente **linear**.
- A **Regressão Linear sem regularização** tem o menor erro de treino entre os lineares, mas validação pior. Com ~150 colunas, a falta de regularização gera *overfitting*.
- **Gradient Boosting** é a melhor das árvores. A **Random Forest** e, principalmente, a **Árvore de Decisão** isolada ficam bem abaixo; a árvore isolada tem alta variância (maior desvio entre dobras).
- **SVR** sem ajuste fica no meio da tabela, e **KNN** sofre com a "maldição da dimensionalidade" (muitas colunas, tudo fica longe de tudo). Ambos são analogistas e dependem de bons hiperparâmetros (Seção 10).
- A **rede neural (MLP)** é a pior das tribos aqui: com só ~1.170 casas, ela não tem dados suficientes para competir.

### 9.3 Quanto a engenharia de atributos e a imputação multivariada ajudam? (ablação)
Mesma validação cruzada, ligando e desligando partes do pipeline. Uso o Ridge e repito a parte da engenharia de atributos com o Gradient Boosting:
''')

code(r'''
ablacao = {
    'Completo (imputação por bairro)':            construir_modelo(Ridge(alpha=10), imputador='bairro'),
    'Imputação pela mediana + indicador':         construir_modelo(Ridge(alpha=10), imputador='mediana'),
    'Imputação MICE + indicador':                 construir_modelo(Ridge(alpha=10), imputador='mice'),
    'Sem engenharia de atributos':                construir_modelo(Ridge(alpha=10), criar_atributos=False),
    'Sem log no alvo':                            construir_modelo(Ridge(alpha=10)).regressor,
    'Gradient Boosting: completo':                construir_modelo(GradientBoostingRegressor(random_state=SEED)),
    'Gradient Boosting: sem engenharia':          construir_modelo(GradientBoostingRegressor(random_state=SEED),
                                                                   criar_atributos=False),
}
tab_abl = pd.DataFrame({k: avaliar_cv(v) for k, v in ablacao.items()}).T[['RMSLE', 'RMSLE_dp', 'RMSE', 'R2']].astype(float)
display(tab_abl.style.format({'RMSLE': '{:.4f}', 'RMSLE_dp': '{:.4f}', 'RMSE': '${:,.0f}', 'R2': '{:.3f}'}))

# Decisão baseada em dados: a estratégia de imputação com menor RMSLE segue para o ajuste de hiperparâmetros
opcoes_imp = {'bairro': 'Completo (imputação por bairro)', 'mediana': 'Imputação pela mediana + indicador',
              'mice': 'Imputação MICE + indicador'}
IMPUTADOR = min(opcoes_imp, key=lambda k: tab_abl.loc[opcoes_imp[k], 'RMSLE'])
print('Estratégia de imputação escolhida:', IMPUTADOR)
''')

md(r'''
A ablação mede o **valor de cada decisão** com validação cruzada, em vez de "achismo":

- **Log no alvo: a decisão mais importante.** Sem ele, o RMSE em dólares sobe cerca de 35%. O RMSLE explode porque, em algumas dobras, o modelo linear chega a prever preços negativos, que viram zero no cálculo.
- **Estratégia de imputação: empate técnico.** Só `LotFrontage` tem muitos ausentes, e ela pesa pouco no preço. Mantive a imputação por bairro, que é a mais simples e interpretável.
- **Engenharia de atributos depende do modelo.**
  - Para o **Ridge**, o ganho é praticamente nulo. Uma soma como `AreaTotal` é uma combinação **linear** de colunas que o modelo linear já recebe, então ele mesmo "monta" essa soma ajustando os coeficientes.
  - Para o **Gradient Boosting**, as somas e razões ajudam um pouco mais (RMSLE 0,1218 → 0,1203, com menor variação entre dobras). Uma árvore só faz cortes em uma variável por vez e não consegue somar colunas sozinha, então recebê-las prontas facilita.

  Ou seja, a engenharia de atributos "conversa" com a tribo do modelo, como vimos na aula de pré-processamento.
''')

# =====================================================================
# 10. TUNING
# =====================================================================
md(r'''
## 10. Ajuste de hiperparâmetros

Hiperparâmetros são escolhas que **não** são aprendidas pelo `fit` (força da regularização, profundidade das árvores, tipo de escala...). Para escolhê-los sem "espiar" o teste, uso busca com **validação cruzada no treino**:
- **`GridSearchCV`:** testa todas as combinações de uma grade, para espaços pequenos (Ridge, SVR).
- **`RandomizedSearchCV`:** sorteia N combinações de distribuições, mais eficiente para espaços grandes (Gradient Boosting).

Como o modelo é um pipeline, os nomes dos parâmetros seguem o caminho `regressor__<etapa>__<parâmetro>`. Isso permite ajustar **também o pré-processamento** (tipo de escala, PCA ou seleção de atributos) junto com o modelo.

### 10.1 Ridge (GridSearchCV): regularização + escala + redução de dimensionalidade
''')

code(r'''
grid_ridge = {
    'regressor__modelo__alpha': np.logspace(-1, 2.5, 12),
    'regressor__prep__num__esc': [StandardScaler(), RobustScaler()],
    'regressor__selecao': ['passthrough', PCA(n_components=0.95), SelectKBest(f_regression, k=80)],
}
busca_ridge = GridSearchCV(construir_modelo(Ridge()), grid_ridge, cv=kf,
                           scoring=SCORING, refit='RMSLE', n_jobs=-1, return_train_score=True)
t0 = time.time(); busca_ridge.fit(X_train, y_train)
print(f'{len(busca_ridge.cv_results_["params"])} combinações x 5 dobras em {time.time()-t0:.0f}s')
print('Melhor RMSLE (CV):', round(-busca_ridge.best_score_, 4))
print('Melhores parâmetros:', {k.split('__')[-1]: v for k, v in busca_ridge.best_params_.items()})

# Melhor resultado de cada opção de seleção/redução
r_sel = pd.DataFrame(busca_ridge.cv_results_)
r_sel['selecao'] = r_sel['param_regressor__selecao'].astype(str).str.split('(').str[0]
print(-r_sel.groupby('selecao')['mean_test_RMSLE'].max().sort_values(ascending=False).rename('melhor RMSLE'))
''')

code(r'''
# Curva de validação: efeito do alpha para cada opção de seleção (escala = melhor encontrada)
res = pd.DataFrame(busca_ridge.cv_results_)
res['selecao'] = res['param_regressor__selecao'].astype(str).str.split('(').str[0]
res['escala'] = res['param_regressor__prep__num__esc'].astype(str).str.split('(').str[0]
res['alpha'] = res['param_regressor__modelo__alpha'].astype(float)
melhor_escala = str(busca_ridge.best_params_['regressor__prep__num__esc']).split('(')[0]
r = res[res['escala'] == melhor_escala]

fig, ax = plt.subplots(1, 2, figsize=(16, 4.5))
for sel, g in r.groupby('selecao'):
    ax[0].errorbar(g['alpha'], -g['mean_test_RMSLE'], yerr=g['std_test_RMSLE'], marker='o', capsize=3, label=sel)
ax[0].set_xscale('log'); ax[0].set_xlabel('alpha (força da regularização)'); ax[0].set_ylabel('RMSLE (CV)')
ax[0].set_title('Validação: alpha x seleção de atributos'); ax[0].legend()
g = r[r['selecao'] == 'passthrough']
ax[1].plot(g['alpha'], -g['mean_train_RMSLE'], 'o-', label='treino')
ax[1].plot(g['alpha'], -g['mean_test_RMSLE'], 'o-', label='validação')
ax[1].set_xscale('log'); ax[1].set_xlabel('alpha'); ax[1].legend()
ax[1].set_title('Viés x variância: alpha pequeno → overfitting; alpha grande → underfitting')
plt.tight_layout(); plt.show()
''')

md(r'''
A curva mostra o **trade-off viés x variância**. Com alpha pequeno, o erro de treino é baixo mas o de validação é maior (overfitting). Com alpha grande, os dois sobem (underfitting). O ponto ótimo fica em alpha ≈ 35.

A melhor opção de redução foi **não reduzir** (`passthrough`):
- O **PCA** fica ligeiramente pior. Ele descarta direções de pouca variância que ainda tinham poder preditivo, exatamente o "variância ≠ poder preditivo" visto em aula.
- O **SelectKBest(k=80)** é o pior. Ele escolhe as colunas olhando uma por vez, sem considerar a combinação entre elas.

A escala escolhida foi a **RobustScaler**, coerente com as numéricas que ainda têm valores extremos.

### 10.2 Gradient Boosting (RandomizedSearchCV)
''')

code(r'''
from scipy.stats import randint, uniform, loguniform

dist_gb = {
    'regressor__modelo__n_estimators': randint(300, 1500),
    'regressor__modelo__learning_rate': loguniform(0.01, 0.1),
    'regressor__modelo__max_depth': randint(2, 6),
    'regressor__modelo__min_samples_leaf': randint(3, 20),
    'regressor__modelo__subsample': uniform(0.6, 0.4),
    'regressor__modelo__max_features': ['sqrt', 0.3, 0.5],
}
busca_gb = RandomizedSearchCV(construir_modelo(GradientBoostingRegressor(loss='huber', random_state=SEED)),
                              dist_gb, n_iter=25, cv=kf, scoring=SCORING, refit='RMSLE',
                              n_jobs=-1, random_state=SEED, return_train_score=True)
t0 = time.time(); busca_gb.fit(X_train, y_train)
print(f'25 combinações sorteadas x 5 dobras em {time.time()-t0:.0f}s')
print('Melhor RMSLE (CV):', round(-busca_gb.best_score_, 4))
print('Melhores parâmetros:', {k.split('__')[-1]: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in busca_gb.best_params_.items()})
''')

md(r'''
### 10.3 SVR (GridSearchCV): modelo baseado em distância/kernels
''')

code(r'''
grid_svr = {
    'regressor__modelo__C': [0.3, 1, 3, 10],
    'regressor__modelo__epsilon': [0.005, 0.02, 0.05],
    'regressor__modelo__gamma': ['scale', 0.001, 0.003],
}
busca_svr = GridSearchCV(construir_modelo(SVR()), grid_svr, cv=kf, scoring=SCORING,
                         refit='RMSLE', n_jobs=-1)
t0 = time.time(); busca_svr.fit(X_train, y_train)
print(f'{len(busca_svr.cv_results_["params"])} combinações x 5 dobras em {time.time()-t0:.0f}s')
print('Melhor RMSLE (CV):', round(-busca_svr.best_score_, 4), '|', busca_svr.best_params_)
''')

md(r'''
### 10.4 Combinação (ensemble) dos modelos ajustados

Modelos de **tribos diferentes** erram de jeitos diferentes. O `VotingRegressor` faz a média das previsões (no log), o que costuma reduzir a variância. Os três membros compartilham o mesmo pré-processamento, então o ensemble é montado **dentro** do pipeline.
''')

code(r'''
def melhores_parametros_modelo(busca):
    return {k.split('regressor__modelo__')[1]: v for k, v in busca.best_params_.items() if 'regressor__modelo__' in k}

ridge_best = Ridge(**melhores_parametros_modelo(busca_ridge))
gb_best = GradientBoostingRegressor(loss='huber', random_state=SEED, **melhores_parametros_modelo(busca_gb))
svr_best = SVR(**melhores_parametros_modelo(busca_svr))

ensemble = construir_modelo(VotingRegressor([('ridge', ridge_best), ('gb', gb_best), ('svr', svr_best)]),
                            escala=type(busca_ridge.best_params_['regressor__prep__num__esc']))

candidatos = {
    'Ridge ajustado': busca_ridge.best_estimator_,
    'Gradient Boosting ajustado': busca_gb.best_estimator_,
    'SVR ajustado': busca_svr.best_estimator_,
    'Ensemble (Ridge + GB + SVR)': ensemble,
}
tab_final_cv = pd.DataFrame({k: avaliar_cv(v) for k, v in candidatos.items()}).T
tab_final_cv = tab_final_cv.drop(columns='_folds_RMSLE').astype(float).sort_values('RMSLE')
(tab_final_cv[['RMSLE', 'RMSLE_dp', 'RMSLE_treino', 'RMSE', 'MAE', 'R2']]
 .style.format({'RMSLE': '{:.4f}', 'RMSLE_dp': '{:.4f}', 'RMSLE_treino': '{:.4f}', 'RMSE': '${:,.0f}',
                'MAE': '${:,.0f}', 'R2': '{:.3f}'}).background_gradient(subset=['RMSLE'], cmap='RdYlGn_r'))
''')

md(r'''
### 10.5 Validação cruzada aninhada (nested CV)

O `best_score_` de uma busca é **levemente otimista**: os mesmos dados escolheram os hiperparâmetros **e** avaliaram o resultado. A validação cruzada aninhada resolve isso, com uma busca interna (3 dobras) dentro de cada dobra externa (5 dobras). Faço isso para o Ridge, que é rápido.
''')

code(r'''
busca_interna = GridSearchCV(construir_modelo(Ridge()),
                             {'regressor__modelo__alpha': np.logspace(-1, 2.5, 8)},
                             cv=KFold(3, shuffle=True, random_state=SEED),
                             scoring=make_scorer(rmsle, greater_is_better=False))
aninhada = -cross_val_score(busca_interna, X_train, y_train, cv=kf,
                            scoring=make_scorer(rmsle, greater_is_better=False), n_jobs=-1)
print(f'RMSLE nested CV: {aninhada.mean():.4f} ± {aninhada.std():.4f}')
print(f'RMSLE best_score_ da busca simples: {-busca_ridge.best_score_:.4f}')
''')

md(r'''
Os valores são próximos, o que mostra que a escolha de hiperparâmetros **não superajustou** a validação. É uma estimativa confiável do desempenho esperado em casas novas.

### 10.6 Escolha do modelo final e curva de aprendizado
''')

code(r'''
nome_final = tab_final_cv.index[0]
modelo_final = candidatos[nome_final]
print('Modelo escolhido pela validação cruzada:', nome_final)

tam, tr, va = learning_curve(modelo_final, X_train, y_train, cv=kf, n_jobs=-1,
                             train_sizes=np.linspace(0.15, 1.0, 7),
                             scoring=make_scorer(rmsle, greater_is_better=False))
tr, va = -tr, -va
plt.figure(figsize=(10, 4.5))
plt.plot(tam, tr.mean(1), 'o-', label='treino'); plt.fill_between(tam, tr.mean(1)-tr.std(1), tr.mean(1)+tr.std(1), alpha=.2)
plt.plot(tam, va.mean(1), 'o-', label='validação'); plt.fill_between(tam, va.mean(1)-va.std(1), va.mean(1)+va.std(1), alpha=.2)
plt.xlabel('nº de casas no treino'); plt.ylabel('RMSLE'); plt.legend()
plt.title(f'Curva de aprendizado: {nome_final}'); plt.show()
''')

md(r'''
A curva de validação ainda desce no fim, então **mais dados ajudariam**. A distância entre treino e validação é moderada, o que indica um modelo com boa generalização e sem overfitting grave.
''')

# =====================================================================
# 11. TEST EVALUATION
# =====================================================================
md(r'''
## 11. Avaliação final no conjunto de teste

Só agora o conjunto de teste (292 casas, 20%, intocado desde a Seção 2) é usado, **uma única vez**, para estimar o desempenho em dados novos. O modelo é treinado com **todo** o treino.
''')

code(r'''
def metricas(y_true, y_pred):
    return {'RMSLE': rmsle(y_true, y_pred),
            'RMSE ($)': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE ($)': mean_absolute_error(y_true, y_pred),
            'R²': r2_score(y_true, y_pred),
            'MAPE (%)': mean_absolute_percentage_error(y_true, y_pred) * 100}

linhas = {}
for nome, mod in {**candidatos, 'Baseline (mediana)': construir_modelo(DummyRegressor(strategy='median'))}.items():
    mod.fit(X_train, y_train)
    linhas[nome] = metricas(y_test, mod.predict(X_test))
tab_teste = pd.DataFrame(linhas).T.sort_values('RMSLE')
tab_teste['RMSLE (CV)'] = tab_final_cv['RMSLE'].reindex(tab_teste.index)
(tab_teste.style.format({'RMSLE': '{:.4f}', 'RMSLE (CV)': '{:.4f}', 'RMSE ($)': '${:,.0f}', 'MAE ($)': '${:,.0f}',
                         'R²': '{:.3f}', 'MAPE (%)': '{:.1f}%'}).background_gradient(subset=['RMSLE'], cmap='RdYlGn_r'))
''')

md(r'''
Os números do teste ficaram **bem piores que os da validação cruzada**, e o R² de alguns modelos despencou. Antes de concluir qualquer coisa, investigo **quais casas** causam o erro.
''')

code(r'''
modelo_final.fit(X_train, y_train)
pred_todos = pd.Series(modelo_final.predict(X_test), index=X_test.index)
erro_pct_todos = (y_test - pred_todos) / y_test * 100
print('Maior erro percentual:')
display(X_test.assign(real=y_test, previsto=pred_todos.round(0), erro_pct=erro_pct_todos.round(1))
        .loc[erro_pct_todos.abs().nlargest(3).index,
             ['Neighborhood', 'OverallQual', 'GrLivArea', 'SaleCondition', 'real', 'previsto', 'erro_pct']])

# Casas FORA do domínio do treino: maiores do que qualquer casa vista no treino (extrapolação)
limite_area = X_train['GrLivArea'].max()
fora = X_test['GrLivArea'] > limite_area
print(f'Maior área no treino: {limite_area} pés² | casas do teste acima disso: {int(fora.sum())}')

linhas = {}
for nome, mod in candidatos.items():
    p = mod.predict(X_test)
    linhas[(nome, 'todas as casas')] = metricas(y_test, p)
    linhas[(nome, 'dentro do domínio')] = metricas(y_test[~fora], p[~fora.values])
tab_dom = pd.DataFrame(linhas).T
tab_dom['RMSLE (CV)'] = [tab_final_cv.loc[n, 'RMSLE'] for n, _ in tab_dom.index]
tab_dom.style.format({'RMSLE': '{:.4f}', 'RMSLE (CV)': '{:.4f}', 'RMSE ($)': '${:,.0f}', 'MAE ($)': '${:,.0f}',
                      'R²': '{:.3f}', 'MAPE (%)': '{:.1f}%'})
''')

md(r'''
**O diagnóstico é uma única casa.** É a "irmã" do outlier removido do treino: 5.642 pés², qualidade 10, venda **parcial** no bairro Edwards, vendida por US$ 160 mil. Os modelos lineares e o SVR **extrapolam** a tendência "mais área × mais qualidade = mais caro" e preveem perto de US$ 1 milhão. Como o erro quadrático amplifica erros grandes, essa casa sozinha domina o RMSE e o R².

**Com a regra de domínio** (casas maiores que qualquer casa do treino ficam fora do escopo do modelo), as métricas de teste voltam ao patamar esperado: RMSLE ≈ 0,12, R² ≈ 0,93 e erro médio de ~8%. O RMSLE de teste ainda fica um pouco acima da validação cruzada (0,10 a 0,11). Isso é natural: o teste tem só 291 casas, a validação cruzada sozinha já varia ±0,007 entre dobras, e algumas vendas atípicas de casas baratas pesam bastante (veja abaixo). A regra usa **só uma variável de entrada** (`GrLivArea`), nunca o preço, e por isso pode ser aplicada na prática a casas novas.

**Lições:**
1. **Modelos baseados em árvores não extrapolam.** O Gradient Boosting nunca prevê acima do maior preço visto no treino, por isso "acertou mais" essa casa. Lineares e kernels extrapolam, o que é ótimo dentro do domínio e perigoso fora dele.
2. **Não troco o modelo escolhido por causa do teste.** Escolher o Gradient Boosting agora, por ter ido melhor no teste, seria usar o teste para seleção (vazamento) e invalidaria a estimativa. O modelo final continua sendo o escolhido pela validação cruzada.
3. **Recomendação prática:** em produção, casas fora do domínio do treino devem ser **sinalizadas para avaliação manual**, e não precificadas automaticamente.
''')

code(r'''
# Diagnóstico de resíduos nas casas dentro do domínio
X_dom, y_dom = X_test[~fora], y_test[~fora]
pred = modelo_final.predict(X_dom)
y_test_dom = y_dom
residuo = y_dom - pred
erro_pct = residuo / y_dom * 100

fig, ax = plt.subplots(1, 3, figsize=(21, 5.5))
ax[0].scatter(y_dom, pred, alpha=.6, s=20)
lim = [min(y_dom.min(), pred.min()), max(y_dom.max(), pred.max())]
ax[0].plot(lim, lim, 'r--', label='previsão perfeita')
ax[0].set_xlabel('Preço real ($)'); ax[0].set_ylabel('Preço previsto ($)'); ax[0].legend()
ax[0].set_title(f'{nome_final}: real x previsto (teste, dentro do domínio)')
ax[1].scatter(pred, erro_pct, alpha=.6, s=20); ax[1].axhline(0, color='r', ls='--')
ax[1].set_xlabel('Preço previsto ($)'); ax[1].set_ylabel('Erro (%)'); ax[1].set_title('Resíduos percentuais')
sns.histplot(np.log1p(y_dom) - np.log1p(pred), kde=True, ax=ax[2])
ax[2].set_title('Distribuição do resíduo no log (deve ser centrada em 0)')
plt.tight_layout(); plt.show()

faixa = pd.qcut(y_dom, 4, labels=['1º quartil (baratas)', '2º quartil', '3º quartil', '4º quartil (caras)'])
pd.DataFrame({'MAE ($)': residuo.abs().groupby(faixa).mean(), 'MAPE (%)': erro_pct.abs().groupby(faixa).mean(),
              'viés médio (%)': erro_pct.groupby(faixa).mean()}).round(1)
''')

md(r'''
**Leitura (casas dentro do domínio):**
- Os pontos seguem a diagonal e o resíduo no log é centrado em zero, sem viés sistemático global.
- **O erro depende da faixa de preço.**
  - Do 2º ao 4º quartil, o erro médio é de 5 a 7% e praticamente sem viés.
  - No **1º quartil** (as 25% mais baratas), o erro sobe para ~15% e o modelo **superestima** o preço em ~10% em média (viés negativo).
- **Por que as baratas são mais difíceis:**
  1. Em valores baixos, poucos milhares de dólares já representam um erro percentual grande.
  2. Nessa faixa se concentram as vendas **atípicas** (`SaleCondition` = Abnorml ou Family, como execuções de hipoteca e vendas entre parentes) e os imóveis muito antigos, que a ficha técnica da casa não explica.
  3. A regularização "puxa" as previsões extremas para a média.
''')

code(r'''
# As 5 casas com maior erro percentual no teste (dentro do domínio)
piores = X_dom.assign(real=y_dom, previsto=pred.round(0), erro_pct=erro_pct.round(1))
piores.reindex(erro_pct.abs().sort_values(ascending=False).index)[
    ['Neighborhood', 'OverallQual', 'GrLivArea', 'YearBuilt', 'SaleCondition', 'real', 'previsto', 'erro_pct']].head()
''')

# =====================================================================
# 12. INTERPRETATION
# =====================================================================
md(r'''
## 12. Interpretação do modelo

### 12.1 Importância por permutação (no conjunto de teste)
Embaralho uma coluna **original** de cada vez (no teste, dentro do domínio) e meço quanto o RMSLE do modelo final piora. A medida não depende do tipo de modelo e respeita todo o pipeline, então a importância de uma variável inclui as variáveis derivadas dela.
''')

code(r'''
imp = permutation_importance(modelo_final, X_dom, y_dom, n_repeats=5, random_state=SEED, n_jobs=-1,
                             scoring=make_scorer(rmsle, greater_is_better=False))
imp_s = pd.Series(imp.importances_mean, index=X_dom.columns).sort_values(ascending=False).head(15)
plt.figure(figsize=(10, 6))
plt.barh(imp_s.index[::-1], imp_s.values[::-1], xerr=imp.importances_std[X_dom.columns.get_indexer(imp_s.index)][::-1],
         color='teal')
plt.xlabel('Aumento do RMSLE ao embaralhar a variável'); plt.title('Importância por permutação (top 15)'); plt.show()
''')

md(r'''
### 12.2 Coeficientes do Ridge (modelo linear interpretável)
Como o alvo está em log, cada coeficiente indica uma variação **percentual aproximada** no preço:
- nas numéricas (padronizadas), para +1 unidade de escala;
- nas dummies do One-Hot, para a presença da categoria.

O Ridge é um dos membros do ensemble final e é o mais interpretável.
''')

code(r'''
ridge_fit = busca_ridge.best_estimator_.fit(X_train, y_train).regressor_
nomes = ridge_fit.named_steps['prep'].get_feature_names_out()
nomes = ridge_fit.named_steps['selecao'].get_feature_names_out(nomes) if ridge_fit.named_steps['selecao'] != 'passthrough' else nomes
coefs = pd.Series(ridge_fit.named_steps['modelo'].coef_, index=nomes)
top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(20)
plt.figure(figsize=(10, 7))
plt.barh(top_coefs.index[::-1], (np.exp(top_coefs.values[::-1]) - 1) * 100,
         color=np.where(top_coefs.values[::-1] > 0, 'seagreen', 'indianred'))
plt.xlabel('Efeito aproximado no preço (%)'); plt.title('Ridge: 20 maiores coeficientes'); plt.show()
''')

md(r'''
**Leitura dos dois gráficos:**
- **Permutação:** qualidade geral, área habitável, condição, bairro e ano de construção são as variáveis originais mais importantes. A importância de cada uma inclui as variáveis derivadas dela (por exemplo, `GrLivArea` também alimenta `AreaTotal` e `QualidadeXArea`).
- **Coeficientes do Ridge:**
  - Entre os maiores estão **`AreaTotal`**, **`QualidadeXArea`** e **`QualidadeXCondicao`**, variáveis criadas na engenharia de atributos.
  - Também aparecem o **bairro** (target encoding), a área do lote e a qualidade geral.
  - Os efeitos negativos têm sentido de negócio: zoneamento comercial raro (`MSZoning` agrupado em "infrequente"), venda anormal (`SaleCondition_Abnorml`) e proximidade de via arterial (`Condition1_Artery`).
''')

# =====================================================================
# 13. FINAL MODEL + SUBMISSION
# =====================================================================
PULAR = G2   # a variante G2 não traz a submissão ao Kaggle
md(r'''
## 13. Modelo final, previsão para o `test.csv` do Kaggle e conclusões

Com o modelo escolhido e avaliado, ele é **re-treinado com todas as casas rotuladas** (treino + teste, sem os outliers) para aproveitar o máximo de dados. Em seguida gero as previsões do `test.csv` do Kaggle (1.459 casas sem preço) e salvo o pipeline com `joblib`: ele recebe dados **brutos** e devolve o preço em dólares.
''')

code(r'''
import joblib

X_full = pd.concat([X_train, X_test], ignore_index=True)
y_full = pd.concat([y_train, y_test], ignore_index=True)
mask_out = (X_full['GrLivArea'] > 4000) & (y_full < 300000)   # mesma regra de outlier, agora em todas as casas
modelo_producao = clone(modelo_final).fit(X_full[~mask_out], y_full[~mask_out])

Path('outputs').mkdir(exist_ok=True)
joblib.dump(modelo_producao, 'outputs/modelo_house_prices.joblib')

caminho_teste = next((p for p in [Path('data/test.csv'), Path('test.csv'), Path('/content/test.csv')] if p.exists()), None)
if caminho_teste is not None:
    kaggle_test = pd.read_csv(caminho_teste)
    submissao = pd.DataFrame({'Id': kaggle_test['Id'], 'SalePrice': modelo_producao.predict(kaggle_test)})
    submissao.to_csv('outputs/submission.csv', index=False)
    print('Submissão salva em outputs/submission.csv'); display(submissao.head())
else:
    print('test.csv do Kaggle não encontrado: submissão não gerada (opcional).')

# Exemplo de uso: o pipeline recebe a linha BRUTA (com ausentes, textos etc.) e devolve o preço
casa = X_test.iloc[[0]]
print(f'Casa de exemplo | previsto: ${modelo_producao.predict(casa)[0]:,.0f} | real: ${y_test.iloc[0]:,.0f}')
''')

PULAR = False
md(r'''
### Conclusões

1. **Pré-processamento guiado pela AED.** Cada transformação partiu de um diagnóstico:
   - ausentes estruturais × reais;
   - assimetria do alvo e das áreas;
   - outliers multivariados;
   - variância quase nula;
   - multicolinearidade.
2. **O pipeline evita vazamento de dados.** Na demonstração da Seção 8.1, o target encoding fora do pipeline prometia um RMSLE de 0,13 quando o real era ~0,18 a 0,22. Todas as estatísticas (medianas, lambdas, categorias, médias por bairro) são aprendidas **só no treino de cada dobra**.
3. **Medi o valor de cada decisão com ablação.**
   - O **log no alvo** é a decisão mais importante: sem ele, o RMSE sobe ~35%.
   - A engenharia de atributos ajuda pouco os modelos lineares, porque somas são combinações lineares que eles já conseguem montar. Ajuda um pouco mais as árvores, que não somam colunas sozinhas.
   - Mesmo assim, as variáveis criadas (`AreaTotal`, `QualidadeXArea`) estão entre os maiores coeficientes do Ridge.
4. **Validação cruzada (K-Fold, k = 5)** comparou 12 modelos de todas as "tribos" com o mesmo pré-processamento. Lineares regularizados e Gradient Boosting foram os melhores; a rede neural, com poucos dados, foi a pior.
5. **Ajuste de hiperparâmetros** (Grid e Randomized Search) também escolheu partes do pré-processamento:
   - RobustScaler;
   - sem PCA e sem SelectKBest.

   Melhorou especialmente o SVR (0,127 → 0,106). A **validação aninhada** (0,1113 contra 0,1111) mostrou que a busca não foi otimista. O **ensemble Ridge + Gradient Boosting + SVR** teve o menor erro na validação cruzada (RMSLE 0,105).
6. **Avaliação no teste** (usado uma vez): dentro do domínio do treino, **RMSLE 0,123, R² 0,935 e erro médio de 8,2%** (~US$ 12 mil por casa).
   - Uma única casa **fora do domínio** (maior que qualquer casa do treino, venda parcial atípica) foi superestimada em 6 vezes e distorceu as métricas globais. É a principal lição prática do trabalho: modelos lineares e de kernel extrapolam, árvores não.
   - Em produção, casas fora do domínio devem ser sinalizadas para avaliação manual.

**Limitações e próximos passos:**
- melhorar a previsão das casas baratas e das vendas atípicas (`SaleCondition`), onde está o maior erro percentual;
- testar `XGBoost`/`LightGBM`/`CatBoost` e *stacking*;
- validação temporal (vendas de 2006 a 2010, atravessando a crise de 2008);
- variáveis geográficas (bairros vizinhos).
''')

# =====================================================================
# Ajustes finais da variante G2: capa, numeração das seções e referências
# =====================================================================
if G2:
    cells[0] = nbf.v4.new_markdown_cell(r'''
# House Prices (Ames, Iowa): pipeline de pré-processamento, validação cruzada e ajuste de hiperparâmetros

**Disciplina:** Ciência dos Dados (G2) · **Professor:** Dr. Marcelo Bortoluzzi Diaz
**Aluno:** Marcelo da Costa Telles · **Entrega:** 26/11/2026

**Base de dados:** [House Prices - Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), 1.460 casas vendidas em Ames entre 2006 e 2010, com 79 variáveis explicativas. **Objetivo:** prever o preço de venda (`SalePrice`), um problema de **regressão**.

### Requisitos da G2 e onde estão

| Requisito do enunciado | Seções |
|---|---|
| **1. Pipeline de pré-processamento com engenharia de recursos**, demonstrando as técnicas mesmo que o modelo final não use todas | 3 (decisões de limpeza), 4 (vitrine de técnicas), 5 (engenharia de atributos), 6 (pipeline e vazamento de dados) |
| **2. Rotina de processamento com validação cruzada, ajuste de hiperparâmetros e avaliação do modelo** | 7 (validação cruzada), 8 (ajuste de hiperparâmetros), 9 (avaliação no teste), 10 (interpretação) |

### Roteiro
1. Configuração e carga dos dados
2. Divisão treino/teste (antes de tudo, para evitar vazamento de dados)
3. Decisões de limpeza (resumo da análise exploratória)
4. Vitrine de transformações (demonstração didática)
5. Engenharia de atributos com um transformador próprio (`FeatureEngineer`)
6. Pipeline completo (`Pipeline` + `ColumnTransformer` + `TransformedTargetRegressor`)
7. Validação cruzada: comparação das "tribos" de modelos
8. Ajuste de hiperparâmetros
9. Avaliação final no conjunto de teste
10. Interpretação do modelo
11. Conclusões
'''.strip('\n'))

    MAPA = {3: 3, 4: 3, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8, 11: 9, 12: 10, 13: 11}

    def renumerar_ref(m):
        """'Seção 9.3' -> 'Seção 7.3'; referências à AED (3.x, 4.x) viram a Seção 3 de resumo."""
        num = m.group(0)
        partes = num.split('.')
        principal = int(partes[0])
        if principal in (3, 4):
            return '3'
        return '.'.join([str(MAPA.get(principal, principal))] + partes[1:])

    for c in cells:
        if c.cell_type != 'markdown':
            # comentários de código que citam seções
            c.source = re.sub(r'(Seç(?:ão|ões) )(\d+(?:\.\d+)?)(?: e (\d+(?:\.\d+)?))?',
                              lambda m: m.group(1) + renumerar_ref(re.match(r'[\d.]+', m.group(2)))
                              + (' e ' + renumerar_ref(re.match(r'[\d.]+', m.group(3))) if m.group(3) else ''),
                              c.source)
            continue
        if c is cells[0] or c.source.startswith('## 3. Decisões de limpeza'):
            continue   # capa e resumo já usam a numeração nova
        src = c.source
        src = re.sub(r'^(#{2,3} )(\d+)((?:\.\d+)?)',
                     lambda m: m.group(1) + str(MAPA.get(int(m.group(2)), int(m.group(2)))) + m.group(3),
                     src, flags=re.M)
        src = re.sub(r'(Seç(?:ão|ões) )(\d+(?:\.\d+)?)(?: e (\d+(?:\.\d+)?))?',
                     lambda m: m.group(1) + renumerar_ref(re.match(r'[\d.]+', m.group(2)))
                     + (' e ' + renumerar_ref(re.match(r'[\d.]+', m.group(3))) if m.group(3) else ''),
                     src)
        src = src.replace('Seções 3 e 3', 'Seção 3')
        src = src.replace(' O `test.csv` do Kaggle não tem `SalePrice`, então não serve para avaliar; ele só será usado na Seção 11 para gerar uma submissão.', '')
        src = src.replace('### Conclusões', '## 11. Conclusões')
        src = src.replace('1. **Pré-processamento guiado pela AED.**', '1. **Pré-processamento guiado pelo diagnóstico dos dados.**')
        c.source = src

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
    'colab': {'provenance': [], 'toc_visible': True},
}
saida = ROOT / ('Entrega_G2' if G2 else '.') / 'house_prices_pipeline_g2.ipynb'
nbf.write(nb, saida)
print(f'Notebook gerado: {saida} ({len(cells)} células)')
