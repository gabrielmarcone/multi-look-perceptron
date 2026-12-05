# pré-processamento das imagens (etapa 3)
#
# o mesmo código prepara as imagens para as três abordagens:
#   1. padronização: abre a imagem em RGB, reduz e completa até virar um quadrado (versão A)
#   2. segmentação boneca/fundo: HSV + Otsu + morfologia, e recorte pela caixa da máscara (versão B)
#   3. augmentation: só no treino, aplicada na hora de montar cada lote
#
# nada aqui é ajustado com os dados (não tem média nem limiar calculado sobre o conjunto):
# cada imagem é tratada sozinha, então não existe vazamento entre treino, validação e teste.

import random

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.filters import threshold_otsu
from torch.utils.data import Dataset
from torchvision.transforms import v2

# muda quando o pré-processamento mudar; o arquivo salvo no drive guarda esse número
# e o carregamento recusa um arquivo feito com outra versão
VERSAO = 1

# lado do quadrado guardado no drive. é um pouco maior que os 224 das redes para o
# recorte aleatório do treino ter de onde tirar sem precisar ampliar a imagem
TAM_BASE = 256

# média e desvio do ImageNet (os pesos da ResNet18 foram treinados com eles)
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESVIO_IMAGENET = [0.229, 0.224, 0.225]

# parâmetros da segmentação (fixados antes, olhando só imagens do dev)
BORDA = 0.03            # largura da moldura usada para estimar a cor do fundo (fração do lado)
LIMIAR_MINIMO = 25      # o otsu nunca separa abaixo disso (evita pegar ruído de jpeg em fundo liso)
FUNDO_UNIFORME = 0.70   # fração mínima da moldura parecida com o fundo para a segmentação valer
PEDACO_MINIMO = 0.10    # pedaços da máscara menores que 10% do maior são descartados
AREA_MINIMA = 0.03      # máscara menor que 3% da imagem: falhou
AREA_MAXIMA = 0.95      # máscara maior que 95% da imagem: não separou nada
MARGEM = 0.04           # folga em volta da caixa do recorte (fração do maior lado da caixa)


# ---------------------------------------------------------------- 1. padronização

def abrir_rgb(caminho):
    # abre qualquer formato (jpg, png, webp, gif...) e devolve uma imagem RGB
    with Image.open(caminho) as arquivo:
        arquivo.load()
        # gira a foto se a câmera gravou a orientação no exif (devolve uma cópia, e o arquivo é fechado)
        img = ImageOps.exif_transpose(arquivo)

    # imagens com transparência (canal alfa ou cor transparente do png/gif): o fundo vira branco
    if img.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in img.info:
        img = img.convert("RGBA")
        fundo = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(fundo, img)

    # tons de cinza, paleta, CMYK, 16 bits etc. viram RGB de 8 bits
    if img.mode.startswith("I") or img.mode == "F":
        arr = np.array(img, dtype=np.float64)
        if arr.max() > 255:
            arr = arr / 256
        img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    return img.convert("RGB")


def reduzir(img, lado=TAM_BASE):
    # muda o tamanho mantendo a proporção, com o maior lado igual a `lado`
    escala = lado / max(img.size)
    novo = (max(1, round(img.width * escala)), max(1, round(img.height * escala)))
    return img.resize(novo, Image.LANCZOS)


def cor_da_borda(arr, borda=BORDA):
    # mediana de cada canal na moldura da imagem: é a melhor estimativa da cor do fundo
    b = max(1, round(borda * min(arr.shape[:2])))
    moldura = np.concatenate([arr[:b].reshape(-1, arr.shape[2]), arr[-b:].reshape(-1, arr.shape[2]),
                              arr[:, :b].reshape(-1, arr.shape[2]), arr[:, -b:].reshape(-1, arr.shape[2])])
    return np.median(moldura, axis=0)


def quadrado(img, lado=TAM_BASE):
    # reduz e completa até virar um quadrado lado x lado, com a imagem centralizada.
    # o preenchimento usa a cor do próprio fundo (branco nas fotos de catálogo), assim
    # não aparecem faixas que poderiam virar uma pista falsa para o modelo
    img = reduzir(img, lado)
    cor = tuple(int(round(c)) for c in cor_da_borda(np.array(img)))
    tela = Image.new("RGB", (lado, lado), cor)
    tela.paste(img, ((lado - img.width) // 2, (lado - img.height) // 2))
    return tela


# ---------------------------------------------------------------- 2. segmentação

def segmentar(img):
    # separa a boneca do fundo. recebe a imagem já reduzida (maior lado = TAM_BASE)
    # e devolve um dicionário com cada passo, para a figura e para conferir a qualidade.
    #
    # ideia: o fundo de foto de catálogo é liso. a cor dele é estimada pela moldura e,
    # no espaço HSV, cada pixel ganha uma nota de "diferença do fundo" que combina
    # saturação e brilho. o otsu escolhe o limiar que separa as duas populações.
    hsv = np.array(img.convert("HSV")).astype(np.float32)
    v = hsv[..., 2]
    # saturação multiplicada pelo brilho (o "croma"): em pixels muito escuros a saturação
    # do HSV oscila muito com o ruído do jpeg, e assim um fundo preto não parece colorido
    s = hsv[..., 1] * v / 255
    hsv_ajustado = np.stack([s, v], axis=-1)
    fundo_s, fundo_v = cor_da_borda(hsv_ajustado)

    # fundo branco: s ~ 0 e v ~ 255, então a nota vira max(s, 255 - v).
    # fundo preto: v ~ 0, a nota vira max(s, v). serve para os dois casos
    mapa = np.maximum(np.abs(s - fundo_s), np.abs(v - fundo_v)).round().clip(0, 255).astype(np.uint8)

    # o fundo precisa ser liso: boa parte da moldura tem que estar perto da cor estimada
    b = max(1, round(BORDA * min(mapa.shape)))
    moldura = np.concatenate([mapa[:b].ravel(), mapa[-b:].ravel(), mapa[:, :b].ravel(), mapa[:, -b:].ravel()])
    uniformidade = float((moldura < LIMIAR_MINIMO).mean())

    limiar = threshold_otsu(mapa) if mapa.min() != mapa.max() else 255
    limiar = max(float(limiar), LIMIAR_MINIMO)
    mascara_bruta = mapa > limiar

    # abertura tira pontinhos soltos; fechamento junta partes da boneca separadas por
    # regiões claras (roupa branca, cabelo loiro); depois os buracos internos são preenchidos
    disco = lambda r: (np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r)
    r = 4
    mascara = ndimage.binary_opening(mascara_bruta, structure=disco(1))
    mascara = np.pad(mascara, r)  # a folga evita que o fechamento corte o que encosta na borda
    mascara = ndimage.binary_closing(mascara, structure=disco(r))[r:-r, r:-r]
    mascara = ndimage.binary_fill_holes(mascara)

    # fica o maior pedaço conectado (a boneca ou a caixa) e os pedaços com pelo menos
    # 10% do tamanho dele. só o maior não basta: numa boneca de blusa branca em fundo
    # branco, cabeça e calça viram pedaços separados, e a caixa ao lado da boneca também
    rotulos, n = ndimage.label(mascara)
    if n > 0:
        tamanhos = ndimage.sum(mascara, rotulos, index=range(1, n + 1))
        grandes = np.flatnonzero(tamanhos >= PEDACO_MINIMO * tamanhos.max()) + 1
        mascara = np.isin(rotulos, grandes)

    area = float(mascara.mean())
    if uniformidade < FUNDO_UNIFORME:
        motivo = "fundo não é liso"
    elif area < AREA_MINIMA:
        motivo = "máscara pequena demais"
    elif area > AREA_MAXIMA:
        motivo = "máscara ocupa quase tudo"
    else:
        motivo = "ok"

    caixa = None
    if mascara.any():
        linhas, colunas = np.where(mascara.any(axis=1))[0], np.where(mascara.any(axis=0))[0]
        caixa = (int(colunas[0]), int(linhas[0]), int(colunas[-1]) + 1, int(linhas[-1]) + 1)  # x0, y0, x1, y1

    return {"mapa": mapa, "limiar": limiar, "mascara_bruta": mascara_bruta, "mascara": mascara,
            "uniformidade": uniformidade, "area": area, "caixa": caixa, "ok": motivo == "ok", "motivo": motivo}


def recortar(original, caixa, reduzida):
    # recorta a imagem original pela caixa da máscara (calculada na imagem reduzida),
    # com uma folga em volta. recortar no original evita ampliar uma imagem pequena
    ex, ey = original.width / reduzida.width, original.height / reduzida.height
    x0, y0, x1, y1 = caixa[0] * ex, caixa[1] * ey, caixa[2] * ex, caixa[3] * ey
    folga = MARGEM * max(x1 - x0, y1 - y0)
    x0, y0 = max(0, int(x0 - folga)), max(0, int(y0 - folga))
    x1, y1 = min(original.width, int(np.ceil(x1 + folga))), min(original.height, int(np.ceil(y1 + folga)))
    return original.crop((x0, y0, x1, y1)), (x0, y0, x1, y1)


def preparar(caminho):
    # faz a padronização e a segmentação de uma imagem.
    # devolve a versão A (imagem inteira) e a versão B (recorte da boneca), as duas
    # como quadrados TAM_BASE x TAM_BASE em uint8, e as informações da segmentação.
    original = abrir_rgb(caminho)
    reduzida = reduzir(original)
    seg = segmentar(reduzida)

    versao_a = quadrado(original)
    if seg["ok"]:
        corte, caixa = recortar(original, seg["caixa"], reduzida)
        versao_b = quadrado(corte)
    else:
        # sem segmentação confiável, a versão B fica igual à A (e isso fica anotado)
        caixa = (0, 0, original.width, original.height)
        versao_b = versao_a

    return {"a": np.array(versao_a), "b": np.array(versao_b), "seg_ok": seg["ok"], "seg_motivo": seg["motivo"],
            "area_mascara": seg["area"], "uniformidade": seg["uniformidade"], "caixa": caixa,
            "largura": original.width, "altura": original.height}


# ---------------------------------------------------------------- 3. augmentation

class RotacaoComFundo:
    # gira a imagem até `graus` para cada lado. os cantos que ficam vazios são pintados
    # com a cor da borda da própria imagem (a RandomRotation do torchvision usa uma cor
    # fixa, que em fundo preto ou colorido criaria triângulos brancos artificiais)
    def __init__(self, graus):
        self.graus = graus

    def __call__(self, img):
        angulo = float(torch.empty(1).uniform_(-self.graus, self.graus))  # usa o gerador do pytorch (seed fixa)
        cor = tuple(int(round(c)) for c in cor_da_borda(np.array(img)))
        return img.rotate(angulo, resample=Image.BILINEAR, fillcolor=cor)

    def __repr__(self):
        return f"RotacaoComFundo(graus={self.graus})"


def transform_treino(tamanho=224, normalizar=True):
    # augmentation (só no treino). recebe o quadrado TAM_BASE em PIL e devolve um tensor
    passos = [
        RotacaoComFundo(10),                                   # fotos tortas
        v2.RandomResizedCrop(tamanho, scale=(0.7, 1.0),        # enquadramentos diferentes
                             ratio=(0.9, 1.1), antialias=True),  # proporção quase fixa: não deforma a boneca
        v2.RandomHorizontalFlip(p=0.5),                        # a profissão não muda espelhada
        v2.ColorJitter(brightness=0.2, contrast=0.2, hue=0.02),  # luz diferente sem mudar a cor da roupa
        v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),  # fotos desfocadas
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),                 # 0-255 vira 0-1
    ]
    if normalizar:
        passos.append(v2.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET))
    return v2.Compose(passos)


def transform_avaliacao(tamanho=224, normalizar=True):
    # validação e teste: só reduz para o tamanho da rede, sem nada aleatório
    passos = [v2.Resize((tamanho, tamanho), antialias=True), v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    if normalizar:
        passos.append(v2.Normalize(MEDIA_IMAGENET, DESVIO_IMAGENET))
    return v2.Compose(passos)


def desnormalizar(tensor):
    # volta um tensor normalizado para 0-1, só para mostrar em figuras
    media = torch.tensor(MEDIA_IMAGENET).view(3, 1, 1)
    desvio = torch.tensor(DESVIO_IMAGENET).view(3, 1, 1)
    return (tensor * desvio + media).clamp(0, 1)


# ---------------------------------------------------------------- dataset

class DatasetBarbie(Dataset):
    # entrega (imagem transformada, rótulo) para o DataLoader do pytorch
    def __init__(self, imagens, rotulos, transform):
        assert len(imagens) == len(rotulos)
        self.imagens = imagens          # array N x TAM_BASE x TAM_BASE x 3 em uint8
        self.rotulos = np.asarray(rotulos)
        self.transform = transform

    def __len__(self):
        return len(self.imagens)

    def __getitem__(self, i):
        img = Image.fromarray(self.imagens[i])
        return self.transform(img), int(self.rotulos[i])


def iniciar_worker(worker_id):
    # cada processo do DataLoader ganha uma seed própria derivada da principal,
    # assim a augmentation se repete igual a cada execução (usar com generator fixo)
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------------------------------------------- arquivo salvo no drive

def salvar_preprocessadas(caminho, arquivos, resultados):
    # junta os resultados de preparar() de todas as imagens em um único arquivo .npz
    np.savez_compressed(
        caminho,
        versao=VERSAO, tam_base=TAM_BASE,
        arquivo=np.array(arquivos),
        a=np.stack([r["a"] for r in resultados]),
        b=np.stack([r["b"] for r in resultados]),
        seg_ok=np.array([r["seg_ok"] for r in resultados]),
        seg_motivo=np.array([r["seg_motivo"] for r in resultados]),
        area_mascara=np.array([r["area_mascara"] for r in resultados]),
        caixa=np.array([r["caixa"] for r in resultados]),
        tamanho_original=np.array([(r["largura"], r["altura"]) for r in resultados]),
    )


def carregar_preprocessadas(caminho, splits):
    # lê o .npz e devolve as imagens na mesma ordem das linhas de `splits`.
    # para se o arquivo foi feito com outra versão do código ou não tem alguma imagem
    with np.load(caminho) as dados:
        assert int(dados["versao"]) == VERSAO, "o arquivo foi feito com outra versão do preprocess.py: rode o 03 de novo"
        assert int(dados["tam_base"]) == TAM_BASE, "tamanho diferente do TAM_BASE: rode o 03 de novo"
        posicao = {a: i for i, a in enumerate(dados["arquivo"])}
        faltando = [a for a in splits["arquivo"] if a not in posicao]
        assert not faltando, f"imagens do splits.csv que não estão no arquivo: {faltando[:5]} (rode o 03 de novo)"
        ordem = np.array([posicao[a] for a in splits["arquivo"]])
        chaves = ["a", "b", "seg_ok", "seg_motivo", "area_mascara", "caixa", "tamanho_original"]
        return {chave: dados[chave][ordem] for chave in chaves}
