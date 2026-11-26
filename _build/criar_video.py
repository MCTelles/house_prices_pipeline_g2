"""Gera um vídeo explicativo (slides + narração em pt-BR) do trabalho G2.

Uso:  .venv/bin/python _build/criar_video.py <pasta_do_deck>
      (<pasta_do_deck> contém project/deck.json, project/deck.css e project/slides/*.html)
Saída: G2_video_explicativo.mp4 (raiz do projeto)

Requer: Google Chrome (render dos slides), comando `say` do macOS (voz Luciana) e imageio-ffmpeg.
"""
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
DECK = Path(sys.argv[1]).resolve()
TMP = ROOT / '_build' / 'video_tmp'
TMP.mkdir(parents=True, exist_ok=True)
SAIDA = ROOT / 'G2_video_explicativo.mp4'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VOZ, VELOCIDADE = 'Luciana', '178'

# --------------------------------------------------------------------- narração
# Texto escrito para leitura em voz alta (números e siglas por extenso quando a voz erraria).
NARRACAO = {
    'cover': """
Olá! Neste vídeo vou explicar, do começo ao fim, o trabalho da G2 de Ciência dos Dados.
A pergunta é simples: quanto vale uma casa?
Usei a base House Prices, do Kaggle, com casas vendidas na cidade de Ames, nos Estados Unidos.
O enunciado pedia duas coisas. Primeiro, um pipeline de pré-processamento com engenharia de atributos.
Segundo, uma rotina de modelagem com validação cruzada, ajuste de hiperparâmetros e avaliação do modelo.
Vamos por partes.
""",
    'problema': """
O problema é de regressão: prever o preço de venda, um número, a partir da ficha de cada casa.
São mil quatrocentas e sessenta casas, com setenta e nove variáveis: trinta e seis numéricas e quarenta e três categóricas.
Dezenove colunas têm valores ausentes.
A primeira decisão, antes de olhar qualquer gráfico, foi separar os dados: oitenta por cento para treino, ou seja, mil cento e sessenta e oito casas,
e vinte por cento para teste, duzentas e noventa e duas casas.
A divisão foi estratificada por faixa de preço, para que treino e teste tenham a mesma proporção de casas baratas e caras.
O teste fica trancado até o final. Por quê? Porque se eu tomasse decisões olhando o teste, a avaliação final deixaria de ser honesta.
A métrica principal é o erro no logaritmo do preço. Ela mede erro percentual: errar dez mil dólares numa casa de cem mil é pior do que numa casa de quinhentos mil.
""",
    'pipeline': """
Este é o coração do trabalho: o pipeline.
Pipeline é uma linha de montagem do scikit-learn. Cada etapa recebe a saída da anterior, e no fim está o modelo.
A primeira etapa é um transformador que eu mesmo escrevi, o Feature Engineer. Ele faz a limpeza estrutural e cria dezenove atributos novos.
Depois vem o Column Transformer, que aplica um tratamento diferente para cada grupo de colunas.
As numéricas assimétricas recebem imputação, a transformação de Yeo Johnson e padronização.
As escalas de qualidade, como ruim, regular, bom e excelente, viram números em ordem.
As categóricas comuns recebem One Hot, e as de muitas categorias, como o bairro, recebem o Target Encoder.
No total, saem cento e quarenta e sete colunas numéricas.
Por fora de tudo, o Transformed Target Regressor treina o modelo no logaritmo do preço e devolve a previsão em dólares.
A grande vantagem: como é um objeto só, ele é reajustado do zero em cada dobra da validação cruzada. Isso evita o vazamento de dados.
""",
    'preproc': """
No pré-processamento, nenhuma técnica foi aplicada por receita. Cada uma partiu de um diagnóstico da análise exploratória.
Primeiro achado: em colunas como garagem, porão e piscina, o valor ausente significa que a casa não possui aquilo. Então virou a categoria None, e a área virou zero.
Segundo: a testada do lote tinha dezoito por cento de ausentes. Comparei seis métodos de imputação, da média ao MICE. Na validação cruzada, os finalistas empataram, e fiquei com a mediana por bairro, a mais simples.
Terceiro: outliers. Comparei sete métodos. Os critérios de uma variável só, como o IQR, marcavam casas grandes e caras, que são reais.
O problema era outro: uma casa enorme vendida barato, uma venda parcial. Só o LOF e a distância de Mahalanobis encontraram essa casa. Ela foi removida apenas do treino.
Quarto: preço e áreas são assimétricos. Apliquei logaritmo no alvo e Yeo Johnson nas áreas.
Por fim, removi quinze colunas quase constantes ou muito correlacionadas entre si.
O enunciado pedia para demonstrar técnicas mesmo sem uso no modelo final, então o notebook mostra também discretização, PCA, polinômios e outras.
""",
    'atributos': """
Na engenharia de atributos, criei dezenove variáveis novas.
Temporais, como a idade da casa e os anos desde a última reforma.
Somas, como a área total, que junta porão, primeiro e segundo andar, e o total de banheiros.
Interações, como qualidade vezes área: tamanho só vale se vier com qualidade.
Razões, como a área por cômodo. Binárias, como tem piscina e tem garagem. E a codificação cíclica do mês, com seno e cosseno, para que dezembro fique ao lado de janeiro.
Tudo isso dentro do transformador próprio, que aprende o que precisa só no treino de cada dobra.
E aqui vem um resultado honesto: na ablação, o ganho para o modelo Ridge foi quase nulo.
O motivo é que uma soma é uma combinação linear de colunas que o modelo linear já recebe, então ele mesmo consegue montar essa soma.
Para o Gradient Boosting o ganho foi maior, porque uma árvore só corta uma variável por vez e não consegue somar colunas sozinha.
""",
    'vazamento': """
Agora, o motivo de tudo ficar dentro do pipeline: o vazamento de dados.
Vazamento é quando informação do conjunto de validação escapa para o treino. A avaliação fica otimista e falsa.
Fiz o teste com o exemplo da aula: cruzei bairro, qualidade e tipo de casa, criando trezentas e vinte e quatro categorias, muitas com uma ou duas casas só, e codifiquei com o Target Encoder.
Do jeito errado, ajustando o encoder no treino inteiro antes da validação, o erro foi zero vírgula cento e trinta e três.
Do jeito certo, com o encoder dentro do pipeline, o erro honesto foi zero vírgula cento e oitenta e um.
E o erro real, em casas que o modelo nunca viu, foi zero vírgula duzentos e vinte e um.
Ou seja: a versão com vazamento prometia um erro vinte e sete por cento menor do que o verdadeiro.
""",
    'validacao': """
Com o pipeline pronto, veio a validação cruzada.
Na validação cruzada K Fold, o treino é dividido em cinco partes. O modelo treina cinco vezes, cada vez deixando uma parte diferente de fora para validar. O resultado é a média dos cinco erros.
Comparei doze modelos, de todas as tribos que vimos em aula, sempre com o mesmo pré-processamento e as mesmas cinco dobras. Assim a comparação é justa.
Todos ficaram muito melhores que o baseline, que chuta a mediana para todas as casas.
Os modelos lineares regularizados, como Ridge e Bayesian Ridge, lideraram, com erro de zero vírgula cento e onze, cerca de oito por cento.
A rede neural foi a pior: mil e cem casas é pouco dado para ela.
E a ablação mostrou qual foi a decisão mais importante de todo o pré-processamento: o logaritmo no alvo. Sem ele, o erro em dólares sobe trinta e cinco por cento.
""",
    'tuning': """
Depois, o ajuste de hiperparâmetros.
Hiperparâmetros são escolhas feitas antes do treino, como a força da regularização ou o número de árvores.
Usei o Grid Search, que testa todas as combinações de uma grade, no Ridge e no SVR. E o Randomized Search, que sorteia combinações, no Gradient Boosting, que tem muitos hiperparâmetros.
Como o modelo é um pipeline, a busca ajustou também o pré-processamento: o tipo de escala e se entraria PCA ou seleção de variáveis.
O PCA perdeu para não reduzir nada. Isso mostra que variância não é o mesmo que poder preditivo.
O SVR foi o que mais ganhou com o ajuste, de zero vírgula cento e vinte e sete para zero vírgula cento e seis.
A validação aninhada deu praticamente o mesmo número da busca simples, então a escolha não foi otimista.
O modelo final foi um ensemble, a média de Ridge, Gradient Boosting e SVR, com o menor erro de todos: zero vírgula cento e cinco.
""",
    'teste': """
Só no fim o conjunto de teste foi usado, uma única vez.
Nas casas dentro do domínio do treino, o erro médio foi de oito vírgula dois por cento, cerca de doze mil dólares por casa, com R ao quadrado de zero vírgula nove três cinco.
Mas houve uma surpresa: uma casa maior do que qualquer casa do treino, também uma venda parcial atípica.
Ela foi vendida por cento e sessenta mil dólares, e o modelo previu novecentos e cinquenta e sete mil.
Sozinha, essa casa derruba o R ao quadrado geral para zero vírgula quarenta e cinco.
A lição: modelos lineares extrapolam a tendência para fora dos dados; árvores não.
E eu não troquei de modelo por causa do teste, porque escolher olhando o teste seria vazamento. Em produção, casas fora do domínio devem ir para avaliação manual.
""",
    'conclusao': """
Para fechar, três lições.
Primeira: tudo dentro do pipeline. Fora dele, a validação mente.
Segunda: medir cada decisão com validação cruzada. A mais importante foi uma transformação simples, o logaritmo no preço.
Terceira: todo modelo tem um domínio. Dentro dele, oito por cento de erro. Fora dele, a decisão deve ser humana.
O notebook completo, que roda no Colab, está na entrega. Obrigado por assistir!
""",
}

# --------------------------------------------------------------------- render dos slides
BASE_CSS = """
* { margin: 0 } html, body { width: 1920px; height: 1080px; overflow: hidden; background: #F6F5F1 }
body { font: 32px/1.2 sans-serif }
body > section { width: 1920px; height: 1080px; overflow: hidden; box-sizing: border-box; position: relative }
aside { display: none !important }
h1 { font-size: 96px; font-weight: 600 } h2 { font-size: 64px; font-weight: 600 } h3 { font-size: 44px; font-weight: 600 }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
th { font-weight: 600 }
x-shape { display: block }
.in { animation: none !important }
"""
SETA = ('<svg width="44" height="26" viewBox="0 0 44 26"><path d="M0 8h26V0l18 13-18 13v-8H0z" '
        'fill="#E07A2E"/></svg>')

deck = json.loads((DECK / 'project' / 'deck.json').read_text())
css = (DECK / 'project' / 'deck.css').read_text()
fontes = sorted({f['href'] for f in deck['faces'].values() if 'href' in f})


def renderizar(sid):
    corpo = (DECK / 'project' / 'slides' / f'{sid}.html').read_text()
    corpo = corpo.replace('<x-shape kind="arrow-right"></x-shape>', SETA)
    links = ''.join(f'<link rel="stylesheet" href="{h}">' for h in fontes)
    html = f'<html><head><meta charset="utf-8">{links}<style>{BASE_CSS}</style><style>{css}</style></head><body>{corpo}</body></html>'
    pagina = TMP / f'{sid}.html'
    pagina.write_text(html)
    png = TMP / f'{sid}.png'
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--hide-scrollbars', '--force-device-scale-factor=1',
                    '--window-size=1920,1080', '--virtual-time-budget=6000', f'--screenshot={png}',
                    pagina.as_uri()], check=True, capture_output=True)
    return png


def narrar(sid):
    texto = ' '.join(NARRACAO[sid].split())
    txt = TMP / f'{sid}.txt'
    txt.write_text(texto)
    aiff = TMP / f'{sid}.aiff'
    subprocess.run(['say', '-v', VOZ, '-r', VELOCIDADE, '-o', str(aiff), '-f', str(txt)], check=True)
    return aiff


segmentos = []
for i, sid in enumerate(deck['order']):
    png, aiff = renderizar(sid), narrar(sid)
    seg = TMP / f'seg_{i:02d}.mp4'
    # Imagem fixa + narração, com 0,6 s de silêncio antes e 1 s depois de cada fala
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-loop', '1', '-framerate', '30', '-i', str(png), '-i', str(aiff),
                    '-af', 'adelay=600|600,apad=pad_dur=1', '-c:v', 'libx264', '-tune', 'stillimage', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', '-b:a', '160k', '-ar', '44100', '-shortest', str(seg)], check=True)
    segmentos.append(seg)
    print('ok', sid)

lista = TMP / 'lista.txt'
lista.write_text(''.join(f"file '{s}'\n" for s in segmentos))
subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(lista), '-c', 'copy',
                '-movflags', '+faststart', str(SAIDA)], check=True)
print('Vídeo gerado:', SAIDA)
