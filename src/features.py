# features feitas à mão para o modelo linear (etapa 4)
#
# cada imagem (quadrado 256x256 do notebook 03) é reduzida para 128x128 e vira um vetor com três descritores:
#   cor: histograma HSV 8x8x8 (512)           -> que cores aparecem (roupa, fundo)
#   hog: histograma de gradientes orientados (1764) -> forma e contornos (capacete, touca, tutu)
#   lbp: padrões binários locais uniformes (10)   -> textura
#
# nada aqui é ajustado com os dados: cada imagem é tratada sozinha, com parâmetros fixos.
# por isso extrair as features antes de separar os folds não vaza informação.

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern

TAM_FEATURES = 128                 # lado da imagem usada nas features
BINS_HSV = (8, 8, 8)               # faixas de matiz, saturação e valor -> 512
HOG_CELULA = (16, 16)              # pixels por célula
HOG_ORIENTACOES = 9                # direções do histograma de cada célula
HOG_BLOCO = (2, 2)                 # células por bloco de normalização
LBP_P = 8                          # vizinhos
LBP_R = 1                          # raio
LBP_BINS = LBP_P + 2               # tipos de padrão no modo uniforme
DESCRITORES = ["cor", "hog", "lbp"]  # ordem fixa no vetor final


def reduzir_para_features(img_uint8, lado=TAM_FEATURES):
    # o LANCZOS suaviza antes de reduzir (sem serrilhado que viraria gradiente falso no HOG)
    return np.array(Image.fromarray(img_uint8).resize((lado, lado), Image.LANCZOS))


def histograma_hsv(img_rgb):
    # fração dos pixels em cada combinação de faixas de matiz, saturação e valor
    hsv = rgb2hsv(img_rgb).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=BINS_HSV, range=((0, 1), (0, 1), (0, 1)))
    return (hist / hist.sum()).ravel().astype(np.float32)


def descritor_hog(cinza):
    # gradientes agrupados por direção em cada célula, normalizados por bloco (L2-Hys)
    return hog(cinza, orientations=HOG_ORIENTACOES, pixels_per_cell=HOG_CELULA,
               cells_per_block=HOG_BLOCO, block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def histograma_lbp(cinza):
    # código de 0 a 9 para cada pixel e histograma normalizado desses códigos
    cinza_uint8 = (cinza * 255).round().astype(np.uint8)
    codigos = local_binary_pattern(cinza_uint8, P=LBP_P, R=LBP_R, method="uniform")
    hist, _ = np.histogram(codigos, bins=LBP_BINS, range=(0, LBP_BINS))
    return (hist / hist.sum()).astype(np.float32)


def extrair(img_uint8):
    # os três descritores de uma imagem, num dicionário {descritor: vetor}
    img = reduzir_para_features(img_uint8)
    cinza = rgb2gray(img)
    return {"cor": histograma_hsv(img), "hog": descritor_hog(cinza), "lbp": histograma_lbp(cinza)}


def calcular_colunas():
    # posição de cada descritor no vetor final (os tamanhos não dependem do conteúdo da imagem)
    exemplo = extrair(np.zeros((256, 256, 3), dtype=np.uint8))
    colunas, inicio = {}, 0
    for d in DESCRITORES:
        colunas[d] = slice(inicio, inicio + len(exemplo[d]))
        inicio += len(exemplo[d])
    return colunas


def extrair_todas(imagens):
    # matriz N x 2286: cor + hog + lbp de cada imagem, nessa ordem
    return np.stack([np.concatenate([extrair(img)[d] for d in DESCRITORES]) for img in imagens])


def selecionar(X, descritores, colunas=None):
    # só as colunas dos descritores pedidos, por exemplo ["cor", "hog"] (usado na ablação)
    colunas = colunas or calcular_colunas()
    return np.concatenate([X[:, colunas[d]] for d in descritores], axis=1)
