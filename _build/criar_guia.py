"""Gera o guia de estudo em PDF do trabalho G2 (House Prices).

Uso:  .venv/bin/python _build/criar_guia.py
Saída: G2_guia_de_estudo.pdf (raiz do projeto)
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether, ListFlowable, ListItem, CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents
from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / '_build' / 'figs'
SAIDA = ROOT / 'G2_guia_de_estudo.pdf'

# ---------------------------------------------------------------- fontes
F = '/System/Library/Fonts/Supplemental/'
pdfmetrics.registerFont(TTFont('Arial', F + 'Arial.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Bold', F + 'Arial Bold.ttf'))
pdfmetrics.registerFont(TTFont('Arial-Italic', F + 'Arial Italic.ttf'))
pdfmetrics.registerFont(TTFont('Arial-BoldItalic', F + 'Arial Bold Italic.ttf'))
addMapping('Arial', 0, 0, 'Arial'); addMapping('Arial', 1, 0, 'Arial-Bold')
addMapping('Arial', 0, 1, 'Arial-Italic'); addMapping('Arial', 1, 1, 'Arial-BoldItalic')
pdfmetrics.registerFont(TTFont('Mono', F + 'Courier New.ttf'))

# ---------------------------------------------------------------- cores e estilos
NAVY = colors.HexColor('#14213D'); LARANJA = colors.HexColor('#C75F16'); CINZA = colors.HexColor('#4A5568')
FUNDO = colors.HexColor('#F3F1EC'); AZUL_CL = colors.HexColor('#E7EDF6'); LAR_CL = colors.HexColor('#FBE9DA')
LINHA = colors.HexColor('#C9CED8')

base = ParagraphStyle('base', fontName='Arial', fontSize=10.5, leading=15, textColor=colors.HexColor('#1F2937'),
                      spaceAfter=6)
S = {
    'capa_t': ParagraphStyle('capa_t', parent=base, fontName='Arial-Bold', fontSize=30, leading=36, textColor=NAVY),
    'capa_s': ParagraphStyle('capa_s', parent=base, fontSize=14, leading=20, textColor=CINZA),
    'h1': ParagraphStyle('h1', parent=base, fontName='Arial-Bold', fontSize=19, leading=24, textColor=NAVY,
                         spaceBefore=4, spaceAfter=10),
    'h2': ParagraphStyle('h2', parent=base, fontName='Arial-Bold', fontSize=13.5, leading=18, textColor=NAVY,
                         spaceBefore=10, spaceAfter=5),
    'h3': ParagraphStyle('h3', parent=base, fontName='Arial-Bold', fontSize=11.5, leading=15, textColor=LARANJA,
                         spaceBefore=6, spaceAfter=3),
    'p': base,
    'cap': ParagraphStyle('cap', parent=base, fontSize=9, leading=12, textColor=CINZA, alignment=TA_CENTER,
                          spaceAfter=10),
    'box': ParagraphStyle('box', parent=base, fontSize=10.5, leading=15, spaceAfter=3),
    'cel': ParagraphStyle('cel', parent=base, fontSize=9, leading=12, spaceAfter=0),
    'celb': ParagraphStyle('celb', parent=base, fontName='Arial-Bold', fontSize=9, leading=12, spaceAfter=0,
                           textColor=colors.white),
    'code': ParagraphStyle('code', parent=base, fontName='Mono', fontSize=8.8, leading=11.5, spaceAfter=0,
                           textColor=NAVY),
    'q': ParagraphStyle('q', parent=base, fontName='Arial-Bold', fontSize=10.5, leading=14.5, textColor=NAVY,
                        spaceBefore=6, spaceAfter=2),
    'toc1': ParagraphStyle('toc1', parent=base, fontSize=11, leading=17),
}

story = []


def P(t, s='p'):
    story.append(Paragraph(t, S[s]))


def H1(t):
    story.append(PageBreak())
    p = Paragraph(t, S['h1']); p._toc = t
    story.append(p)


def H2(t):
    story.append(CondPageBreak(6 * cm))
    P(t, 'h2')


def H3(t):
    P(t, 'h3')


def bullets(itens, estilo='p'):
    story.append(ListFlowable([ListItem(Paragraph(i, S[estilo]), leftIndent=12) for i in itens],
                              bulletType='bullet', start='•', leftIndent=14, bulletFontSize=9,
                              bulletColor=LARANJA))


def caixa(titulo, linhas, cor=AZUL_CL, borda=NAVY):
    conteudo = [Paragraph(f'<b>{titulo}</b>', S['box'])] + [Paragraph(l, S['box']) for l in linhas]
    t = Table([[conteudo]], colWidths=[16.6 * cm])
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), cor), ('LINEBEFORE', (0, 0), (0, -1), 3, borda),
                           ('LEFTPADDING', (0, 0), (-1, -1), 12), ('RIGHTPADDING', (0, 0), (-1, -1), 12),
                           ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 8)]))
    story.append(KeepTogether([Spacer(1, 4), t, Spacer(1, 8)]))


def codigo(texto):
    linhas = [Paragraph(l.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace(' ', '&nbsp;')
                        or '&nbsp;', S['code']) for l in texto.strip('\n').split('\n')]
    t = Table([[linhas]], colWidths=[16.6 * cm])
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), FUNDO), ('BOX', (0, 0), (-1, -1), 0.5, LINHA),
                           ('LEFTPADDING', (0, 0), (-1, -1), 10), ('TOPPADDING', (0, 0), (-1, -1), 7),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 7)]))
    story.append(KeepTogether([t, Spacer(1, 8)]))


def tabela(cab, linhas, larg, destaque=None):
    dados = [[Paragraph(c, S['celb']) for c in cab]] + [[Paragraph(str(c), S['cel']) for c in l] for l in linhas]
    t = Table(dados, colWidths=[w * cm for w in larg], repeatRows=1)
    est = [('BACKGROUND', (0, 0), (-1, 0), NAVY), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
           ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, FUNDO]),
           ('LINEBELOW', (0, 0), (-1, -1), 0.4, LINHA), ('TOPPADDING', (0, 0), (-1, -1), 4),
           ('BOTTOMPADDING', (0, 0), (-1, -1), 4), ('LEFTPADDING', (0, 0), (-1, -1), 5)]
    for r in (destaque or []):
        est.append(('BACKGROUND', (0, r), (-1, r), LAR_CL))
    t.setStyle(TableStyle(est))
    story.append(KeepTogether([t, Spacer(1, 10)]))


def figura(nome, legenda, largura=16.5):
    caminho = FIGS / nome
    w, h = PILImage.open(caminho).size
    alt = largura * h / w
    if alt > 10.5:
        largura, alt = largura * 10.5 / alt, 10.5
    story.append(KeepTogether([Image(str(caminho), width=largura * cm, height=alt * cm),
                               Paragraph(legenda, S['cap'])]))


# =====================================================================
# CAPA
# =====================================================================
story.append(Spacer(1, 4.5 * cm))
P('CIÊNCIA DOS DADOS · G2', 'h3')
P('Guia de estudo<br/>House Prices: pipeline, validação e modelagem', 'capa_t')
story.append(Spacer(1, 0.6 * cm))
P('Tudo o que foi feito no trabalho, explicado do zero: os conceitos, cada decisão do notebook, os números que '
  'importam e as perguntas que o professor pode fazer.', 'capa_s')
story.append(Spacer(1, 3 * cm))
P('<b>Aluno:</b> Marcelo da Costa Telles<br/><b>Professor:</b> Dr. Marcelo Bortoluzzi Diaz<br/>'
  '<b>Entrega:</b> 26/11/2026<br/><b>Arquivo do trabalho:</b> house_prices_pipeline_g2.ipynb', 'p')

story.append(PageBreak())
P('Sumário', 'h1')
toc = TableOfContents()
toc.levelStyles = [S['toc1']]
story.append(toc)
story.append(Spacer(1, 0.6 * cm))
caixa('Como estudar com este guia', [
    '1. Leia a <b>Parte 1</b> (o trabalho em uma página) até conseguir contar a história sem olhar.',
    '2. A <b>Parte 2</b> explica os conceitos de base. Se algum termo do notebook parecer estranho, ele está lá.',
    '3. A <b>Parte 3</b> percorre o notebook seção por seção: o que foi feito, por quê e o que deu.',
    '4. Antes da apresentação, revise a <b>Parte 4</b> (números) e treine a <b>Parte 5</b> (perguntas).',
])

# =====================================================================
# PARTE 1
# =====================================================================
H1('Parte 1 · O trabalho em uma página')
P('<b>Objetivo.</b> Prever o preço de venda (<i>SalePrice</i>) de casas em Ames, Iowa, a partir de 79 '
  'características de cada casa (área, qualidade, bairro, ano de construção etc.). Como o alvo é um número, é um '
  'problema de <b>regressão</b>. A base tem 1.460 casas vendidas entre 2006 e 2010.')
P('<b>O enunciado pedia duas coisas:</b>')
bullets([
    'Um <b>pipeline de pré-processamento</b> com <b>engenharia de atributos</b>, demonstrando as técnicas mesmo '
    'que o modelo escolhido não precise de todas.',
    'Uma <b>rotina de modelagem</b> com <b>validação cruzada</b>, <b>ajuste de hiperparâmetros</b> e '
    '<b>avaliação</b> do modelo.',
])
H2('A história em 8 passos')
tabela(['#', 'Passo', 'Ideia central'], [
    ['1', 'Separar treino e teste', 'Antes de olhar os dados: 1.168 casas para treino, 292 trancadas para o teste final.'],
    ['2', 'AED (análise exploratória)', 'Descobrir os problemas: ausentes, preço assimétrico, outliers, colunas inúteis.'],
    ['3', 'Qualidade dos dados', 'Comparar técnicas de imputação e de detecção de outliers e decidir com justificativa.'],
    ['4', 'Vitrine de técnicas', 'Demonstrar discretização, codificações, transformações, escalas, PCA, polinômios.'],
    ['5', 'Engenharia de atributos', 'Criar 19 variáveis novas (idade, área total, qualidade × área...).'],
    ['6', 'Pipeline', 'Juntar tudo num objeto único do scikit-learn para evitar vazamento de dados.'],
    ['7', 'Validação cruzada e ajuste', 'Comparar 12 modelos em 5 dobras e ajustar hiperparâmetros com Grid/Random Search.'],
    ['8', 'Teste final', 'Avaliar uma única vez: erro médio de 8,2% nas casas dentro do domínio do treino.'],
], [0.8, 4.2, 11.6])
H2('As três mensagens para levar')
caixa('Se você só lembrar de três coisas', [
    '<b>1. Tudo dentro do pipeline.</b> Fora dele, a validação mente: no teste com TargetEncoder, ela prometeu um '
    'erro 27% menor do que o verdadeiro.',
    '<b>2. Cada decisão foi medida.</b> A mais importante foi uma transformação simples: aplicar log no preço. Sem '
    'ela, o erro em dólares sobe 35%.',
    '<b>3. Todo modelo tem um domínio.</b> Dentro dele, 8% de erro. Uma única casa maior que qualquer casa do treino '
    'foi prevista em US$ 957 mil e vendida por US$ 160 mil.',
], cor=LAR_CL, borda=LARANJA)

# =====================================================================
# PARTE 2
# =====================================================================
H1('Parte 2 · Conceitos fundamentais')
P('Esta parte explica os conceitos que sustentam o trabalho. Cada um responde a uma pergunta simples.')

H2('2.1 Treino e teste: por que separar?')
P('Um modelo é útil se acerta casas que <b>nunca viu</b>. Se avaliássemos o modelo nas mesmas casas usadas para '
  'treiná-lo, ele pareceria ótimo só por ter "decorado" as respostas. Por isso separamos uma parte dos dados '
  '(o <b>conjunto de teste</b>, 20% aqui) e só olhamos para ela no fim, uma única vez.')
P('<b>Detalhe do trabalho:</b> a divisão foi <b>estratificada por faixa de preço</b>. Os preços foram cortados em 5 '
  'faixas com o mesmo número de casas (quintis, com <font name="Mono">pd.qcut</font>), e cada faixa foi dividida '
  '80/20. Assim treino e teste têm a mesma proporção de casas baratas e caras.')

H2('2.2 Vazamento de dados (data leakage)')
P('Vazamento é quando informação do conjunto de avaliação "escapa" para o treino. O resultado é uma avaliação '
  'otimista e falsa. Exemplo clássico: calcular a média de uma coluna usando <b>todas</b> as casas para depois '
  'padronizar. A média já contém informação das casas de teste.')
P('A regra é: <b>tudo o que é aprendido dos dados (médias, medianas, categorias, lambdas, outliers) deve ser '
  'aprendido só no treino</b>. Depois esses valores são apenas <i>aplicados</i> ao teste.')
caixa('fit, transform e fit_transform', [
    '<font name="Mono">fit(X)</font>: aprende os parâmetros (ex.: a média e o desvio de cada coluna).',
    '<font name="Mono">transform(X)</font>: aplica o que foi aprendido (ex.: (x − média) / desvio).',
    '<font name="Mono">fit_transform(X)</font>: as duas coisas de uma vez. Só deve ser usado no treino.',
    'No teste usamos <b>apenas</b> <font name="Mono">transform</font>, com os parâmetros que vieram do treino.',
])

H2('2.3 Pipeline: a proteção contra o vazamento')
P('Um <font name="Mono">Pipeline</font> do scikit-learn é uma "linha de montagem": uma sequência de etapas em que '
  'cada uma recebe a saída da anterior, terminando no modelo. A vantagem é que o pipeline inteiro se comporta como '
  'um único modelo:')
bullets([
    'ao chamar <font name="Mono">pipeline.fit(X_treino, y_treino)</font>, cada etapa faz '
    '<font name="Mono">fit_transform</font> só no treino;',
    'ao chamar <font name="Mono">pipeline.predict(X_teste)</font>, cada etapa faz só <font name="Mono">transform</font>;',
    'na validação cruzada, o pipeline é <b>reajustado do zero em cada dobra</b>, então a dobra de validação nunca '
    'influencia o pré-processamento.',
])
P('O <font name="Mono">ColumnTransformer</font> permite aplicar tratamentos diferentes a grupos de colunas (por '
  'exemplo, One-Hot nas categóricas e padronização nas numéricas) e juntar o resultado numa tabela só.')

H2('2.4 Validação cruzada (K-Fold)')
P('Com um único conjunto de validação, o resultado depende muito de quais casas caíram nele. A <b>validação cruzada '
  'K-Fold</b> resolve isso: o treino é dividido em K partes (aqui K = 5). O modelo é treinado 5 vezes, cada vez '
  'deixando uma parte diferente de fora para validar. O resultado final é a <b>média</b> dos 5 erros, e o '
  '<b>desvio-padrão</b> mostra o quanto ele varia.')
tabela(['Rodada', 'Dobra 1', 'Dobra 2', 'Dobra 3', 'Dobra 4', 'Dobra 5'], [
    ['1', 'validação', 'treino', 'treino', 'treino', 'treino'],
    ['2', 'treino', 'validação', 'treino', 'treino', 'treino'],
    ['3', 'treino', 'treino', 'validação', 'treino', 'treino'],
    ['4', 'treino', 'treino', 'treino', 'validação', 'treino'],
    ['5', 'treino', 'treino', 'treino', 'treino', 'validação'],
], [2.1, 2.9, 2.9, 2.9, 2.9, 2.9])
P('Todos os modelos foram avaliados com <b>as mesmas 5 dobras</b> (mesma semente, '
  '<font name="Mono">random_state=42</font>), o que deixa a comparação justa: todos fazem a mesma "prova".')

H2('2.5 Hiperparâmetros e o trade-off viés × variância')
P('<b>Parâmetros</b> são aprendidos pelo modelo no <font name="Mono">fit</font> (ex.: os coeficientes de uma '
  'regressão). <b>Hiperparâmetros</b> são escolhas nossas, feitas <i>antes</i> do treino (ex.: a força da '
  'regularização <font name="Mono">alpha</font> do Ridge, o número de árvores do Gradient Boosting).')
bullets([
    '<b>Overfitting (alta variância):</b> o modelo decora o treino. Erro de treino baixo, erro de validação alto.',
    '<b>Underfitting (alto viés):</b> o modelo é simples demais. Erro alto nos dois.',
    'O hiperparâmetro certo fica no meio. Para achá-lo usamos <b>GridSearchCV</b> (testa todas as combinações de '
    'uma grade) ou <b>RandomizedSearchCV</b> (sorteia N combinações; melhor quando o espaço é grande). Os dois '
    'avaliam cada combinação com validação cruzada.',
])

H2('2.6 Métricas de regressão')
tabela(['Métrica', 'O que mede', 'Como ler'], [
    ['<b>RMSLE</b> (principal)', 'Raiz do erro quadrático médio no <b>log</b> do preço. É a métrica do Kaggle.',
     'Mede erro <b>relativo</b>. 0,10 ≈ erro típico de 10%. Menor é melhor.'],
    ['RMSE', 'Raiz do erro quadrático médio, em dólares.', 'Pune muito os erros grandes; sensível a uma casa muito errada.'],
    ['MAE', 'Erro absoluto médio, em dólares.', '"Em média erro US$ X por casa." Fácil de explicar.'],
    ['R²', 'Fração da variação do preço explicada pelo modelo.', '1 = perfeito; 0 = igual a chutar a média; pode ser negativo.'],
    ['MAPE', 'Erro percentual absoluto médio.', '"Em média erro X% do preço."'],
], [3.3, 6.8, 6.5])
caixa('Por que RMSLE e não RMSE?', [
    'Errar US$ 20 mil numa casa de US$ 100 mil (20%) é muito pior do que numa casa de US$ 500 mil (4%). O RMSE trata '
    'os dois erros igualmente; o RMSLE, por trabalhar no log, mede a proporção. Ele combina com a decisão de '
    'treinar o modelo em log(preço).',
])

H2('2.7 As "tribos" do aprendizado de máquina')
P('A analogia vista em aula (Pedro Domingos, <i>O Algoritmo Mestre</i>) ajuda a explicar por que cada modelo '
  'precisa de um pré-processamento diferente:')
tabela(['Tribo', 'Modelos no trabalho', 'O que ela pede dos dados'], [
    ['Simbolistas', 'Árvore de Decisão, Random Forest, Gradient Boosting', 'Robustas a escala e outliers; não extrapolam além do treino.'],
    ['Analogistas', 'KNN, SVR', 'Baseadas em distância: escala é obrigatória; sofrem com muitas colunas.'],
    ['Conexionistas', 'Rede neural (MLP)', 'Dados na mesma escala e muitos exemplos.'],
    ['Bayesianos', 'BayesianRidge', 'Não gostam de variáveis redundantes.'],
    ['Estatística clássica', 'Regressão Linear, Ridge, Lasso, ElasticNet', 'Gostam de relações lineares e variáveis simétricas.'],
], [3.3, 6.0, 7.3])

# =====================================================================
# PARTE 3
# =====================================================================
H1('Parte 3 · O notebook passo a passo')
P('Cada seção abaixo corresponde a uma seção do notebook <font name="Mono">house_prices_pipeline_g2.ipynb</font>.')

H2('Seções 1 e 2 · Carga e divisão treino/teste')
P('O notebook procura o <font name="Mono">train.csv</font> na pasta <font name="Mono">data/</font>; no Colab pede o '
  'upload ou baixa a mesma base do OpenML. Logo em seguida faz a divisão estratificada 80/20 '
  '(<font name="Mono">train_test_split(..., stratify=faixas_preco)</font>). A partir daí, toda análise usa só o treino.')

H2('Seção 3 · Análise exploratória (AED)')
P('A AED é o diagnóstico: cada achado vira uma decisão de pré-processamento.')
H3('Achado 1: o preço é assimétrico')
figura('alvo_0.png', 'Figura 1 · Preço original (assimétrico à direita), após log1p (quase simétrico) e QQ-plot do log.')
P('A maioria das casas custa entre US$ 130 e 215 mil, mas há uma cauda longa de casas caras. Com '
  '<font name="Mono">log1p</font> (log de 1 + x) a distribuição fica quase normal. <b>Decisão:</b> treinar em '
  'log(preço) com <font name="Mono">TransformedTargetRegressor</font>, que aplica o log no treino e desfaz '
  '(<font name="Mono">expm1</font>) na previsão, devolvendo dólares.')
P('O teste de Shapiro-Wilk ainda rejeita a normalidade estrita, mas isso é esperado: com mais de 1.000 casas o '
  'teste fica sensível a qualquer desvio pequeno. O que importa é a forma, que melhorou muito.')
H3('Achados 2 a 4')
bullets([
    '<b>Qualidade (OverallQual)</b> tem relação forte e exponencial com o preço, o que reforça o log.',
    '<b>Área (GrLivArea)</b> é forte, mas existe uma casa enorme com preço baixo que foge do padrão.',
    '<b>Bairro (Neighborhood)</b> tem 25 categorias com preços bem diferentes. One-Hot criaria 25 colunas, então ele '
    'vai para o TargetEncoder.',
    'O teste de <b>Kruskal-Wallis</b> (compara grupos sem supor normalidade) mostrou que 41 das 43 categóricas têm '
    'relação com o preço.',
])

H2('Seção 4.1 · Dados ausentes')
P('Primeira distinção importante: lendo o <font name="Mono">data_description.txt</font>, <b>NA nas colunas de '
  'garagem, porão, piscina, lareira e cerca significa "não possui"</b>. São ausentes <b>estruturais</b>, e o '
  'tratamento correto é criar a categoria "None" (e área 0), não imputar.')
P('Os mecanismos de ausência vistos em aula:')
bullets([
    '<b>MCAR</b> (completamente aleatório): a falta é um acidente. Pode imputar ou remover.',
    '<b>MAR</b> (aleatório dado outra variável): a falta depende de outra coluna conhecida. Imputação multivariada.',
    '<b>MNAR</b> (não aleatório): a falta depende do próprio valor. Ajuda criar uma coluna indicadora "foi imputado".',
])
P('Para <font name="Mono">LotFrontage</font> (testada do lote, 18% ausente) fiz um <b>experimento controlado</b>: '
  'escondi 20% dos valores conhecidos, imputei com 6 métodos e medi o erro contra o valor real.')
tabela(['Método', 'Erro médio (MAE, pés)', 'Tipo'], [
    ['MICE com Random Forest', '9,40', 'Multivariado (iterativo)'],
    ['KNNImputer (k = 7)', '9,43', 'Multivariado (vizinhos)'],
    ['MICE com BayesianRidge', '9,78', 'Multivariado (iterativo)'],
    ['Mediana por bairro', '11,86', 'Conhecimento do domínio'],
    ['Mediana', '14,84', 'Univariado'],
    ['Média', '15,24', 'Univariado'],
], [6.5, 4.5, 5.6], destaque=[1])
figura('imput_0.png', 'Figura 2 · A mediana "achata" a distribuição (todos recebem o mesmo valor); métodos '
       'multivariados recuperam a forma real.', largura=12)
P('<b>Decisão:</b> deixei três estratégias como opção do pipeline (por bairro, mediana com indicador, MICE com '
  'indicador) e a validação cruzada do modelo completo decidiu. Deu <b>empate</b>: o RMSLE ficou em 0,1114 nas três. '
  'Isso acontece porque <font name="Mono">LotFrontage</font> pesa pouco no preço. Ficou a mediana por bairro, a mais '
  'simples e interpretável, aprendida só no treino.')

H2('Seção 4.2 · Outliers')
H3('Univariados (uma variável por vez)')
P('Apliquei os critérios da aula em <font name="Mono">GrLivArea</font>:')
tabela(['Critério', 'Regra', 'Limite (pés²)', 'Casas marcadas'], [
    ['Quantil 99%', 'acima do percentil 99', '3.121', '12'],
    ['IQR', 'Q3 + 1,5 × IQR', '2.759', '26'],
    ['Tukey', 'Q3 + 3 × IQR', '3.742', '3'],
    ['z-score', 'média + 3 desvios', '3.101', '13'],
    ['MAD', 'mediana + 3 × MAD', '2.933', '17'],
], [3.2, 5.0, 3.6, 4.8])
P('Os critérios discordam muito (de 3 a 26 casas) e quase todas as marcadas são casas grandes <b>e caras</b>, que '
  'são legítimas. O problema real é diferente: uma casa grande <b>e barata</b>. Isso é um <b>outlier '
  'multivariado</b>, que só aparece olhando duas variáveis juntas.')
H3('Multivariados (combinação área × preço)')
figura('outliers_0.png', 'Figura 3 · Pontos marcados (em vermelho) por Isolation Forest, LOF, Mahalanobis e pela regra do domínio.')
bullets([
    '<b>Isolation Forest:</b> isola pontos com cortes aleatórios; os fáceis de isolar são anômalos. Marcou os extremos '
    'da nuvem, mas <b>não</b> a casa problemática.',
    '<b>LOF</b> (Local Outlier Factor): compara a densidade de vizinhos de cada ponto. <b>Pegou</b> a casa.',
    '<b>Mahalanobis:</b> distância que leva em conta a correlação entre as variáveis (a "forma" da nuvem). '
    '<b>Pegou</b> a casa.',
])
P('<b>Decisão:</b> a casa de 4.676 pés² vendida por US$ 184.750 é uma venda <b>parcial</b> (SaleCondition = Partial) '
  'de um imóvel de qualidade máxima. O autor da base (De Cock) recomenda remover esses casos. Foi removida <b>só do '
  'treino</b>; o teste ficou intacto para refletir a realidade. É menos de 0,1% das casas.')

H2('Seções 4.3 e 4.4 · Variância quase nula e multicolinearidade')
P('<b>Variância quase nula:</b> colunas em que mais de 95% das casas têm o mesmo valor não ajudam a distinguir '
  'preços (ex.: <font name="Mono">Utilities</font>, 99,9% "AllPub"; <font name="Mono">Street</font>, 99,6% '
  'pavimentada). Foram removidas. A informação de piscina não foi perdida: virou a variável binária '
  '<font name="Mono">TemPiscina</font>.')
P('<b>Multicolinearidade:</b> duas variáveis muito correlacionadas (|r| &gt; 0,8) dizem quase a mesma coisa e deixam '
  'os coeficientes instáveis. Em cada par ficou a mais correlacionada com o preço:')
tabela(['Par', 'r', 'Ficou', 'Saiu'], [
    ['GarageCars × GarageArea', '0,89', 'GarageCars', 'GarageArea'],
    ['GrLivArea × TotRmsAbvGrd', '0,83', 'GrLivArea', 'TotRmsAbvGrd (usada antes numa razão)'],
    ['YearBuilt × GarageYrBlt', '0,82', 'YearBuilt', 'GarageYrBlt (tinha ausentes MNAR)'],
    ['TotalBsmtSF × 1stFlrSF', '0,82', 'as duas', 'viraram parte da soma AreaTotal'],
], [5.4, 1.4, 3.2, 6.6])

H2('Seção 6 · Vitrine de transformações')
P('O enunciado pedia para demonstrar as técnicas mesmo que o modelo não as use. Para cada uma, o notebook diz se '
  'entrou ou não no pipeline final e por quê.')
tabela(['Técnica', 'O que faz', 'No modelo final?'], [
    ['Discretização (cut, qcut, log, K-means, KBinsDiscretizer)', 'Transforma número contínuo em faixas.',
     'Não nas áreas (perderia informação). O qcut foi usado para estratificar a divisão.'],
    ['One-Hot', 'Uma coluna 0/1 por categoria.', 'Sim, nas nominais com até 10 categorias; as raras (&lt;1%) agrupadas.'],
    ['Ordinal', 'Categoria vira número respeitando a ordem (Po &lt; Fa &lt; TA &lt; Gd &lt; Ex).',
     'Sim, nas 15 escalas de qualidade e acabamento.'],
    ['TargetEncoder', 'Troca a categoria pela média suavizada do alvo naquele grupo.',
     'Sim, nas de muitas categorias (bairro, MSSubClass, Exterior1st/2nd).'],
    ['Cíclica (seno e cosseno)', 'Faz dezembro ficar ao lado de janeiro.', 'Sim, no mês da venda.'],
    ['Log, Box-Cox, Yeo-Johnson', 'Reduzem a assimetria.', 'Log no alvo; Yeo-Johnson nas numéricas com |skew| &gt; 0,75.'],
    ['Standard, MinMax, Robust', 'Põem as colunas na mesma escala.', 'Standard ou Robust (a busca escolheu Robust).'],
    ['PCA', 'Combina colunas em componentes de maior variância.', 'Testado como opção; perdeu para "sem redução".'],
    ['PolynomialFeatures', 'Cria produtos e quadrados das colunas.', 'Não (explode o nº de colunas); criei só as interações com sentido.'],
], [4.6, 5.6, 6.4])
figura('skew_0.png', 'Figura 4 · LotArea original, com log1p, Box-Cox e Yeo-Johnson. As três transformações eliminam a assimetria.')
caixa('Box-Cox × Yeo-Johnson', [
    'Box-Cox só aceita valores maiores que zero. Muitas áreas são zero (casa sem varanda, sem porão), então o '
    'Yeo-Johnson, que aceita zero e negativos, é a escolha mais robusta. As duas procuram automaticamente o melhor '
    'expoente λ (lambda), aprendido só no treino.',
])
figura('pca_0.png', 'Figura 5 · PCA: variância acumulada por número de componentes e as casas projetadas nas 2 primeiras.')
P('A primeira componente já ordena as casas por preço, porque resume "tamanho e qualidade". Mesmo assim, PCA não '
  'melhorou o modelo, porque <b>variância não é o mesmo que poder preditivo</b>: o PCA não olha o alvo e pode '
  'descartar direções de pouca variância que eram úteis para prever o preço.')

H2('Seção 7 · Engenharia de atributos')
P('Criei um <b>transformador próprio</b>, a classe <font name="Mono">FeatureEngineer</font>, que herda de '
  '<font name="Mono">BaseEstimator</font> e <font name="Mono">TransformerMixin</font>. Por isso ele roda dentro do '
  'pipeline como qualquer etapa do scikit-learn. O que ele precisa aprender (a mediana de '
  '<font name="Mono">LotFrontage</font> por bairro) é aprendido no <font name="Mono">fit</font>, só com o treino.')
codigo('''class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.mediana_frente_bairro_ = X.groupby('Neighborhood')['LotFrontage'].median()
        return self
    def transform(self, X):
        X = X.copy()
        X['IdadeCasa'] = X['YrSold'] - X['YearBuilt']
        X['AreaTotal'] = X['TotalBsmtSF'] + X['1stFlrSF'] + X['2ndFlrSF']
        X['QualidadeXArea'] = X['OverallQual'] * X['GrLivArea']
        ...''')
tabela(['Tipo', 'Variáveis criadas (19)'], [
    ['Temporais', 'IdadeCasa, AnosDesdeReforma, FoiReformada, CasaNova'],
    ['Somas', 'AreaTotal, BanheirosTotais, AreaVarandas'],
    ['Razões', 'AreaPorComodo, LoteConstruido'],
    ['Interações', 'QualidadeXArea, QualidadeXCondicao, QualidadeXIdade'],
    ['Binárias', 'TemPiscina, Tem2oAndar, TemGaragem, TemPorao, TemLareira'],
    ['Cíclicas', 'Mes_sin, Mes_cos (substituem o mês)'],
], [3.5, 13.1])
P('<b>Resultado honesto:</b> QualidadeXArea, AreaTotal e BanheirosTotais correlacionam com o preço mais do que '
  'qualquer variável original. Mas, na validação cruzada, o ganho para o Ridge foi quase nulo (0,1116 → 0,1114). O '
  'motivo: uma soma como AreaTotal é uma <b>combinação linear</b> de colunas que o modelo linear já recebe; ele mesmo '
  '"monta" essa soma ajustando os coeficientes. Para o Gradient Boosting o ganho foi maior (0,1218 → 0,1203), porque '
  'uma árvore corta uma variável por vez e não consegue somar colunas sozinha.')

H2('Seção 8 · O pipeline completo')
codigo('''TransformedTargetRegressor(func=log1p, inverse_func=expm1,   # alvo em log
  regressor=Pipeline([
    ('fe',      FeatureEngineer()),             # limpeza + 19 atributos
    ('prep',    ColumnTransformer([             # 6 blocos -> 147 colunas
        ('num_assim', imputar -> Yeo-Johnson -> escala, colunas assimétricas),
        ('num',       imputar -> escala,                demais numéricas),
        ('bin',       'passthrough',                    flags 0/1),
        ('ord',       'None' -> OrdinalEncoder -> escala, 15 escalas de qualidade),
        ('nom',       moda -> OneHotEncoder(min_frequency=1%), nominais),
        ('alta_card', moda -> TargetEncoder -> escala,  bairro etc.)])),
    ('selecao', 'passthrough' | PCA | SelectKBest),   # escolhido pela busca
    ('modelo',  Ridge | GradientBoosting | SVR | ...)]))''')
H3('A demonstração de vazamento (Seção 8.1)')
P('Repeti o exemplo da aula de cruzar categorias: criei <i>Bairro × Qualidade × Tipo</i>, com 324 categorias, '
  'muitas com 1 ou 2 casas, e codifiquei com TargetEncoder.')
tabela(['Forma de validar', 'RMSLE'], [
    ['Encoder ajustado no treino inteiro, depois validação cruzada (<b>com vazamento</b>)', '0,133'],
    ['Encoder dentro do Pipeline, reajustado em cada dobra (<b>sem vazamento</b>)', '0,181'],
    ['Erro real em casas nunca vistas (teste)', '0,221'],
], [13, 3.6], destaque=[1])
P('Com vazamento, o encoder já sabia o preço médio das categorias usando as casas de validação. Para uma categoria '
  'com uma casa só, a "média" é o próprio preço dela! A validação prometeu um erro 27% menor do que o honesto, e o '
  'teste confirmou que era ilusão.')
caixa('Por que o TargetEncoder dentro do pipeline não vaza?', [
    'No <font name="Mono">fit_transform</font> do treino, o TargetEncoder do scikit-learn usa <b>cross-fitting '
    'interno</b>: divide o treino em partes e codifica cada parte com médias calculadas nas outras. Assim nenhuma casa '
    'é codificada usando o próprio preço. No teste ele só aplica (<font name="Mono">transform</font>) as médias '
    'aprendidas no treino. Além disso, a média é <b>suavizada</b> em direção à média geral quando a categoria tem '
    'poucas casas.',
])

H2('Seção 9 · Validação cruzada e comparação de modelos')
tabela(['Modelo', 'Tribo', 'RMSLE (CV)', 'RMSLE treino', 'MAE', 'R²'], [
    ['BayesianRidge', 'Bayesianos', '0,1111', '0,0988', 'US$ 14.772', '0,922'],
    ['Ridge', 'Estatística', '0,1114', '0,0971', 'US$ 14.772', '0,922'],
    ['ElasticNet', 'Estatística', '0,1116', '0,0982', 'US$ 14.777', '0,920'],
    ['Lasso', 'Estatística', '0,1116', '0,0981', 'US$ 14.782', '0,920'],
    ['Regressão Linear', 'Estatística', '0,1167', '0,0938', 'US$ 15.092', '0,920'],
    ['Gradient Boosting', 'Simbolistas', '0,1203', '0,0682', 'US$ 15.899', '0,905'],
    ['SVR', 'Analogistas', '0,1265', '0,0319', 'US$ 15.736', '0,888'],
    ['Random Forest', 'Simbolistas', '0,1296', '0,0514', 'US$ 16.894', '0,893'],
    ['KNN', 'Analogistas', '0,1526', '0,0361', 'US$ 20.627', '0,827'],
    ['Árvore de Decisão', 'Simbolistas', '0,1843', '0,0751', 'US$ 23.916', '0,795'],
    ['Rede Neural (MLP)', 'Conexionistas', '0,2274', '0,1258', 'US$ 29.387', '0,730'],
    ['Baseline (mediana)', 'Referência', '0,4040', '0,4036', 'US$ 56.850', '−0,061'],
], [3.7, 2.8, 2.2, 2.4, 2.9, 1.6], destaque=[1, 2])
figura('cvbox_0.png', 'Figura 6 · Erro de cada modelo em cada uma das 5 dobras. Caixas estreitas = modelo estável.')
P('<b>Como ler:</b>')
bullets([
    'Todos batem o <b>baseline</b> (chutar a mediana para todas as casas). Isso prova que o modelo aprende algo.',
    'Os <b>lineares regularizados</b> lideram com 0,111 (cerca de 8% de erro): depois do log e do Yeo-Johnson, a '
    'relação ficou quase linear.',
    'A <b>Regressão Linear sem regularização</b> tem treino melhor e validação pior: sinal de overfitting com ~150 colunas.',
    'Erro de treino muito menor que o de validação (SVR, KNN, Random Forest) indica que o modelo decora o treino.',
    'A <b>rede neural</b> foi a pior: 1.170 casas é pouco dado para ela.',
])
H3('Ablação: quanto vale cada decisão?')
P('Ablação é desligar uma parte do pipeline e medir a diferença, sempre com validação cruzada.')
tabela(['Configuração (Ridge, salvo indicação)', 'RMSLE', 'RMSE'], [
    ['Completo (imputação por bairro)', '0,1114', 'US$ 22.679'],
    ['Imputação pela mediana + indicador', '0,1114', 'US$ 22.622'],
    ['Imputação MICE + indicador', '0,1114', 'US$ 22.647'],
    ['Sem engenharia de atributos', '0,1116', 'US$ 22.711'],
    ['<b>Sem log no alvo</b>', '0,4004', '<b>US$ 30.421 (+35%)</b>'],
    ['Gradient Boosting completo', '0,1203', 'US$ 24.832'],
    ['Gradient Boosting sem engenharia', '0,1218', 'US$ 24.919'],
], [9.6, 2.5, 4.5], destaque=[5])
P('Sem o log, em algumas dobras o modelo linear chega a prever preços negativos, que viram zero no cálculo do '
  'RMSLE, e por isso ele explode para 0,40. A comparação justa é pelo RMSE: +35%.')

H2('Seção 10 · Ajuste de hiperparâmetros')
P('Como o modelo é um pipeline, os nomes dos hiperparâmetros seguem o caminho das etapas, por exemplo '
  '<font name="Mono">regressor__modelo__alpha</font>. Isso permite ajustar <b>o pré-processamento junto com o '
  'modelo</b>: a busca do Ridge testou também o tipo de escala e se entraria PCA ou SelectKBest.')
tabela(['Modelo', 'Busca', 'Antes', 'Depois', 'Melhores escolhas'], [
    ['Ridge', 'Grid (72 comb. × 5 dobras)', '0,1114', '0,1111', 'alpha ≈ 35, RobustScaler, sem PCA/SelectKBest'],
    ['Gradient Boosting', 'Random (25 sorteios × 5)', '0,1203', '0,1091', '947 árvores, taxa 0,012, profundidade 4, subsample 0,6'],
    ['SVR', 'Grid (36 comb. × 5)', '0,1265', '0,1055', 'C = 10, ε = 0,02, γ = 0,001'],
    ['<b>Ensemble</b>', 'Média de Ridge + GB + SVR', '–', '<b>0,1047</b>', 'escolhido como modelo final'],
], [3.0, 4.0, 1.5, 1.6, 6.5], destaque=[4])
figura('valcurve_0.png', 'Figura 7 · Esquerda: erro por alpha para cada opção de redução. Direita: treino × validação '
       'mostrando o trade-off viés × variância.')
P('<b>Lendo a Figura 7:</b> com alpha pequeno o erro de treino é baixo mas o de validação é maior (overfitting); com '
  'alpha grande os dois sobem (underfitting). O mínimo da validação fica em alpha ≈ 35. "Sem redução" '
  '(passthrough) foi melhor que PCA (0,1139) e SelectKBest (0,1157).')
H3('Ensemble (VotingRegressor)')
P('Modelos de tribos diferentes erram de jeitos diferentes. A média das previsões de Ridge, Gradient Boosting e SVR '
  'teve o menor erro de todos (0,1047), porque erros que não coincidem se compensam.')
H3('Validação aninhada (nested CV)')
P('O melhor resultado de uma busca é levemente otimista: os mesmos dados escolheram os hiperparâmetros e avaliaram o '
  'resultado. Na validação aninhada há uma busca <b>interna</b> (3 dobras) dentro de cada dobra <b>externa</b> '
  '(5 dobras). Resultado: <b>0,1113 ± 0,0084</b>, praticamente igual ao 0,1111 da busca simples. Conclusão: a escolha '
  'dos hiperparâmetros não foi otimista.')
figura('learning_0.png', 'Figura 8 · Curva de aprendizado do modelo final: erro conforme aumenta o nº de casas no treino.',
       largura=13)
P('A curva de validação ainda desce no fim: <b>mais dados ajudariam</b>. A distância entre treino e validação é '
  'moderada, o que indica que não há overfitting grave.')

H2('Seção 11 · Avaliação no teste')
P('O teste (292 casas) foi usado <b>uma única vez</b>, com o modelo treinado em todo o treino. O primeiro resultado '
  'assustou:')
tabela(['Modelo', 'Teste: todas as casas', 'Teste: dentro do domínio', 'CV'], [
    ['Ensemble (escolhido)', 'RMSLE 0,161 · R² 0,449', 'RMSLE 0,123 · R² 0,935 · MAPE 8,2%', '0,105'],
    ['SVR', 'RMSLE 0,172 · R² −0,047', 'RMSLE 0,122 · R² 0,940', '0,106'],
    ['Gradient Boosting', 'RMSLE 0,149 · R² 0,773', 'RMSLE 0,126 · R² 0,929', '0,109'],
    ['Ridge', 'RMSLE 0,171 · R² 0,185', 'RMSLE 0,126 · R² 0,925', '0,111'],
], [3.8, 4.6, 6.2, 2.0], destaque=[1])
P('<b>O diagnóstico é uma única casa:</b> 5.642 pés², qualidade 10, venda parcial no bairro Edwards, vendida por '
  'US$ 160 mil. É maior que qualquer casa do treino (o máximo era 4.476 pés²). O ensemble previu US$ 957 mil, '
  'quase 6 vezes o real. Como o RMSE e o R² elevam os erros ao quadrado, essa casa sozinha derruba o R².')
caixa('As três lições da Seção 11', [
    '<b>1. Árvores não extrapolam; lineares e kernels sim.</b> Uma árvore nunca prevê acima do maior preço que viu, '
    'por isso o Gradient Boosting "errou menos" essa casa. Lineares seguem a tendência "mais área × mais qualidade = '
    'mais caro" para fora do domínio.',
    '<b>2. Não troquei de modelo por causa do teste.</b> Escolher o Gradient Boosting agora seria usar o teste para '
    'seleção, um vazamento, e invalidaria a estimativa.',
    '<b>3. Recomendação prática:</b> casas fora do domínio do treino (aqui, maiores que 4.476 pés²) devem ir para '
    'avaliação manual. A regra usa só uma variável de entrada, nunca o preço, então pode ser aplicada a casas novas.',
], cor=LAR_CL, borda=LARANJA)
figura('realprev_0.png', 'Figura 9 · Casas dentro do domínio: real × previsto, erro percentual e distribuição do resíduo no log.')
tabela(['Faixa de preço (teste)', 'MAE', 'MAPE', 'Viés médio'], [
    ['1º quartil (mais baratas)', 'US$ 12.141', '14,7%', '−10,5% (superestima)'],
    ['2º quartil', 'US$ 7.292', '5,0%', '−0,8%'],
    ['3º quartil', 'US$ 12.363', '6,7%', '−0,2%'],
    ['4º quartil (mais caras)', 'US$ 16.979', '6,2%', '+0,2%'],
], [5.6, 3.4, 2.6, 5.0])
P('As casas mais baratas são as mais difíceis: poucos milhares de dólares já são um erro percentual grande, e nessa '
  'faixa ficam as vendas atípicas (execuções de hipoteca, vendas entre parentes) que a ficha da casa não explica.')

H2('Seção 12 · Interpretação')
figura('perm_0.png', 'Figura 10 · Importância por permutação: quanto o erro piora ao embaralhar cada variável original.',
       largura=13)
P('<b>Importância por permutação:</b> embaralho uma coluna de cada vez e meço quanto o erro piora. Se piora muito, o '
  'modelo depende dela. As mais importantes: qualidade geral, área habitável, condição, bairro e ano de construção. '
  'Nos coeficientes do Ridge, entre os maiores estão AreaTotal e QualidadeXArea (criadas na engenharia de atributos), '
  'e os efeitos negativos fazem sentido: zoneamento comercial, venda anormal, proximidade de via arterial.')

H2('Seção 13 · Modelo final e submissão')
P('O modelo escolhido foi re-treinado com todas as casas rotuladas (treino + teste, sem os outliers) e salvo com '
  '<font name="Mono">joblib</font> em <font name="Mono">outputs/modelo_house_prices.joblib</font>. Ele recebe uma '
  'linha <b>bruta</b>, com textos e ausentes, e devolve o preço em dólares. Também gerei as previsões para o '
  '<font name="Mono">test.csv</font> do Kaggle em <font name="Mono">outputs/submission.csv</font>.')

# =====================================================================
# PARTE 4
# =====================================================================
H1('Parte 4 · Números para memorizar')
tabela(['O quê', 'Número'], [
    ['Casas na base / variáveis explicativas', '1.460 / 79 (36 numéricas + 43 categóricas)'],
    ['Treino / teste', '1.168 / 292 (80/20, estratificado por faixa de preço)'],
    ['Colunas com ausentes', '19 (a maioria estrutural: "não possui")'],
    ['Outliers removidos do treino', '1 casa (4.676 pés², US$ 184.750, venda parcial)'],
    ['Atributos criados / colunas removidas', '19 / 15'],
    ['Colunas que entram no modelo', '147'],
    ['Vazamento: com / sem / real', 'RMSLE 0,133 / 0,181 / 0,221 (promessa 27% menor)'],
    ['Melhor modelo sem ajuste (CV)', 'BayesianRidge e Ridge, RMSLE 0,111'],
    ['Efeito de tirar o log do alvo', 'RMSE +35% (US$ 22.679 → US$ 30.421)'],
    ['SVR antes → depois do ajuste', '0,1265 → 0,1055'],
    ['Modelo final (CV)', 'Ensemble Ridge + GB + SVR, RMSLE 0,1047'],
    ['Validação aninhada (Ridge)', '0,1113 ± 0,0084 (busca simples: 0,1111)'],
    ['Teste dentro do domínio', 'RMSLE 0,123 · R² 0,935 · MAPE 8,2% · MAE ≈ US$ 12 mil'],
    ['Casa fora do domínio', '5.642 pés², real US$ 160 mil, previsto US$ 957 mil'],
], [7.0, 9.6])

# =====================================================================
# PARTE 5
# =====================================================================
H1('Parte 5 · Perguntas prováveis e como responder')
QA = [
    ('Por que você separou o teste antes da análise exploratória?',
     'Porque decisões tomadas olhando o teste (qual outlier remover, que variável criar) também são uma forma de '
     'vazamento. Com o teste trancado desde o início, a avaliação final é honesta.'),
    ('Por que estratificar a divisão se é uma regressão?',
     'Estratificação não é só para classes. Cortei o preço em 5 faixas (quintis) e estratifiquei por elas, para que '
     'treino e teste tivessem a mesma proporção de casas baratas e caras.'),
    ('Por que treinar em log do preço?',
     'O preço é assimétrico, e o erro que importa é relativo (10% de erro é igualmente ruim numa casa barata ou cara). '
     'O log resolve as duas coisas e combina com a métrica RMSLE. Foi a decisão de maior impacto: sem ele, o RMSE '
     'sobe 35%.'),
    ('Por que não removeu todos os outliers que o IQR apontou?',
     'Porque eram casas grandes e caras, ou pequenas e baratas, que seguem a tendência: são reais. A pergunta da aula '
     'é "é erro ou é real?". Só removi a casa grande vendida barata (venda parcial), recomendada pelo autor da base, '
     'e só do treino.'),
    ('Por que remover o outlier só do treino?',
     'O teste deve representar o mundo real, que tem casos estranhos. Se eu limpasse o teste, estaria escolhendo uma '
     'prova mais fácil. Tanto que uma casa parecida apareceu no teste, e isso virou a principal lição do trabalho.'),
    ('O TargetEncoder não vaza informação do alvo?',
     'Fora do pipeline, vaza: mostrei isso na Seção 8.1 (0,133 contra 0,181). Dentro do pipeline não, porque ele é '
     'reajustado em cada dobra e, no treino, usa cross-fitting interno: cada casa é codificada com médias calculadas '
     'sem ela. A média ainda é suavizada para categorias com poucas casas.'),
    ('Por que a engenharia de atributos quase não ajudou o Ridge?',
     'Porque somas como AreaTotal são combinações lineares de colunas que o Ridge já recebe; ele mesmo monta a soma '
     'ajustando os pesos. Ajudou mais no Gradient Boosting, que corta uma variável por vez. Mesmo assim, AreaTotal e '
     'QualidadeXArea estão entre os maiores coeficientes.'),
    ('Por que o PCA piorou o modelo?',
     'O PCA mantém as direções de maior variância, mas não olha o preço. Direções de pouca variância ainda tinham '
     'poder preditivo. Variância não é poder preditivo.'),
    ('Qual a diferença entre GridSearchCV e RandomizedSearchCV?',
     'O Grid testa todas as combinações de uma grade fixa; é bom quando há poucos hiperparâmetros (Ridge, SVR). O '
     'Random sorteia N combinações de distribuições; é mais eficiente quando o espaço é grande (Gradient Boosting, '
     '6 hiperparâmetros). Os dois avaliam cada combinação com validação cruzada.'),
    ('Por que fazer validação aninhada?',
     'Porque o melhor score de uma busca é otimista: os mesmos dados escolheram e avaliaram. A validação aninhada '
     'separa as duas coisas. Deu 0,1113 contra 0,1111, então a busca não superajustou.'),
    ('Por que K = 5 na validação cruzada?',
     'É o equilíbrio usual: cada modelo treina com 80% do treino (perto do tamanho real) e a estimativa usa 5 '
     'medições. Com 1.167 casas, K maior aumentaria o custo sem ganho relevante.'),
    ('Por que o teste foi pior que a validação cruzada?',
     'Por uma casa fora do domínio do treino. Dentro do domínio, o RMSLE de teste é 0,123, perto do 0,105 da CV; a '
     'diferença restante é natural, porque o teste tem só 291 casas e a CV já varia ±0,007 entre dobras.'),
    ('O Gradient Boosting foi melhor no teste. Por que não escolheu ele?',
     'Escolher modelo olhando o teste é usar o teste para seleção, ou seja, vazamento. O modelo final é o escolhido '
     'pela validação cruzada. O teste serve só para estimar o desempenho.'),
    ('Por que árvores não extrapolam?',
     'Uma árvore prevê a média das casas de uma folha, então nunca prevê acima do maior preço que viu no treino. '
     'Modelos lineares seguem a reta além dos dados, por isso previram quase US$ 1 milhão.'),
    ('O que você faria diferente com mais tempo?',
     'Tratar melhor as casas baratas e as vendas atípicas (onde está o maior erro); testar XGBoost/LightGBM/CatBoost e '
     'stacking; validação temporal, porque as vendas atravessam a crise de 2008; variáveis geográficas.'),
]
for i, (q, a) in enumerate(QA, 1):
    story.append(KeepTogether([Paragraph(f'{i}. {q}', S['q']), Paragraph(a, S['p'])]))

# =====================================================================
# PARTE 6
# =====================================================================
H1('Parte 6 · Roteiro de fala dos slides (≈ 5 minutos)')
ROTEIRO = [
    ('1 · Capa', 'Meu trabalho usa a base House Prices: prever o preço de casas em Ames. Vou mostrar o pipeline, a '
     'engenharia de atributos e a rotina de validação, ajuste e avaliação.'),
    ('2 · O problema', '1.460 casas, 79 variáveis, 19 colunas com ausentes. Separei o teste antes de olhar os dados, '
     'estratificado por faixa de preço. A métrica é o RMSLE, erro percentual.'),
    ('3 · O pipeline', 'Tudo num objeto só: um transformador próprio cria 19 atributos, o ColumnTransformer trata cada '
     'grupo de colunas, e o alvo é treinado em log. Ele é reajustado em cada dobra.'),
    ('4 · Pré-processamento', 'Cada técnica veio de um diagnóstico. Ausentes estruturais viraram "None". Comparei 6 '
     'imputações e 7 detectores de outlier; só LOF e Mahalanobis acharam a casa enorme vendida barata.'),
    ('5 · Engenharia de atributos', 'Temporais, somas, interações, razões, binárias e cíclicas. Ablação honesta: quase '
     'nada no Ridge, porque soma é linear; mais no Gradient Boosting.'),
    ('6 · Vazamento', 'Com o encoder fora do pipeline, a validação prometeu 0,133; o honesto era 0,181, e o real 0,22. '
     'Por isso tudo fica dentro do pipeline.'),
    ('7 · Validação cruzada', '12 modelos, mesmas 5 dobras. Lineares regularizados lideram com 0,111. O log no alvo '
     'foi a decisão mais importante.'),
    ('8 · Hiperparâmetros', 'Grid e Random Search ajustaram modelo e pré-processamento. O SVR foi o que mais ganhou. '
     'PCA perdeu. A validação aninhada confirmou. O ensemble ficou com 0,105.'),
    ('9 · Teste', 'Dentro do domínio: 8,2% de erro, R² 0,935. Uma casa maior que tudo no treino foi prevista em quase '
     '1 milhão. Lineares extrapolam; não troquei de modelo por causa do teste.'),
    ('10 · Conclusões', 'Tudo dentro do pipeline; medir cada decisão; conhecer o domínio do modelo. Obrigado.'),
]
for t, fala in ROTEIRO:
    story.append(KeepTogether([Paragraph(t, S['h3']), Paragraph(fala, S['p'])]))


# ---------------------------------------------------------------- montagem
class Doc(BaseDocTemplate):
    def __init__(self, fn, **kw):
        super().__init__(fn, **kw)
        frame = Frame(2.2 * cm, 2.0 * cm, A4[0] - 4.4 * cm, A4[1] - 4.2 * cm, id='f')
        self.addPageTemplates([PageTemplate('p', [frame], onPage=self.rodape)])

    def rodape(self, canv, doc):
        if doc.page == 1:
            return
        canv.saveState()
        canv.setFont('Arial', 8.5); canv.setFillColor(CINZA)
        canv.drawString(2.2 * cm, 1.2 * cm, 'G2 · Ciência dos Dados · Guia de estudo: House Prices')
        canv.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, str(doc.page))
        canv.setStrokeColor(LINHA); canv.line(2.2 * cm, 1.55 * cm, A4[0] - 2.2 * cm, 1.55 * cm)
        canv.restoreState()

    def afterFlowable(self, f):
        if hasattr(f, '_toc'):
            self.notify('TOCEntry', (0, f._toc, self.page))


doc = Doc(str(SAIDA), pagesize=A4, title='G2 – Guia de estudo: House Prices', author='Marcelo da Costa Telles')
doc.multiBuild(story)
print('PDF gerado:', SAIDA)
