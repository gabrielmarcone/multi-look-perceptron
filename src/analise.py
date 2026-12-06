# análise de erros e interpretabilidade do modelo final (etapa 8)
#
# tudo aqui usa o modelo já treinado, sem mudar nenhum peso:
#   gradcam            para onde a rede "olha" quando decide uma classe (Selvaraju et al., 2017)
#   mapa_oclusao       quanto a confiança cai quando cada pedaço da imagem é coberto (Zeiler; Fergus, 2014)
#   ocluir / caixa_controle   cobre um retângulo (o acessório, ou um pedaço de mesmo tamanho em outro
#                      lugar da boneca, como controle) para medir o peso do acessório na decisão
#   perturbar          tons de cinza, ruído gaussiano, desfoque e brilho
#
# as imagens são os quadrados TAM_BASE x TAM_BASE (256) em uint8 do notebook 03, versão A.
# todas as coordenadas de caixas (x0, y0, x1, y1) são nesse quadrado de 256 x 256.

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter

import config
from src import preprocess as pp

COR_OCLUSAO = (128, 128, 128)   # cinza neutro usado para cobrir pedaços da imagem


def lote_avaliacao(imagens, device, tamanho=config.img_size):
    # transforma imagens uint8 (N x 256 x 256 x 3) no lote que a rede recebe (sem nada aleatório)
    t = pp.transform_avaliacao(tamanho)
    return torch.stack([t(Image.fromarray(img)) for img in imagens]).to(device)


def gradcam(modelo, imagens, classes, camada, device, tamanho=config.img_size):
    # Grad-CAM: para cada imagem, um mapa de 0 a 1 do tamanho da entrada da rede (224 x 224).
    #   1. guarda a saída da camada (os mapas de features A, por exemplo 512 x 7 x 7 no layer4);
    #   2. calcula o gradiente da nota (logit) da classe pedida em relação a A;
    #   3. o peso de cada mapa é a média do seu gradiente; o mapa final é a soma ponderada dos mapas,
    #      com ReLU (só o que aumenta a nota da classe), ampliada para o tamanho da imagem.
    # classes: a classe de cada imagem para a qual o mapa é calculado (por exemplo, a prevista)
    modelo.eval()
    guardado = {}

    def gancho(modulo, entrada, saida):
        saida.retain_grad()          # pede ao pytorch para guardar o gradiente desse tensor intermediário
        guardado["A"] = saida

    alca = camada.register_forward_hook(gancho)
    try:
        x = lote_avaliacao(imagens, device, tamanho).requires_grad_(True)   # garante o gradiente até a camada,
        logits = modelo(x)                                                    # mesmo com o backbone congelado
        alvo = torch.as_tensor(np.asarray(classes), device=device).view(-1, 1)
        modelo.zero_grad()
        # somar as notas do lote não mistura as imagens: em modo de avaliação cada uma é independente
        logits.gather(1, alvo).sum().backward()
        A, G = guardado["A"], guardado["A"].grad
        pesos = G.mean(dim=(2, 3), keepdim=True)
        mapa = F.relu((pesos * A).sum(dim=1, keepdim=True))
        mapa = F.interpolate(mapa, size=(tamanho, tamanho), mode="bilinear", align_corners=False)[:, 0]
        maximo = mapa.flatten(1).max(dim=1).values.clamp_min(1e-12).view(-1, 1, 1)
        return (mapa / maximo).detach().cpu().numpy()
    finally:
        alca.remove()
        modelo.zero_grad()


def ocluir(imagem, caixa, cor=COR_OCLUSAO):
    # cópia da imagem com o retângulo (x0, y0, x1, y1) pintado de cinza
    copia = imagem.copy()
    x0, y0, x1, y1 = [int(round(v)) for v in caixa]
    copia[y0:y1, x0:x1] = cor
    return copia


def mapa_oclusao(modelo, imagem, classe, device, lado=48, passo=16):
    # cobre um quadrado cinza de lado x lado em cada posição (de passo em passo) e mede quanto cai a
    # probabilidade da classe. devolve um mapa 256 x 256 com a queda média em cada pixel
    # (positivo: cobrir ali derruba a confiança, ou seja, a região ajuda a decidir pela classe)
    from src import train as tr
    tam = imagem.shape[0]
    p0 = tr.prever(modelo, imagem[None], device)[0, classe]
    posicoes = [(x, y) for y in range(0, tam - lado + 1, passo) for x in range(0, tam - lado + 1, passo)]
    cobertas = np.stack([ocluir(imagem, (x, y, x + lado, y + lado)) for x, y in posicoes])
    p = tr.prever(modelo, cobertas, device)[:, classe]
    soma, conta = np.zeros((tam, tam)), np.zeros((tam, tam))
    for (x, y), pi in zip(posicoes, p):
        soma[y:y + lado, x:x + lado] += p0 - pi
        conta[y:y + lado, x:x + lado] += 1
    return soma / np.maximum(conta, 1), float(p0)


def mascara_boneca(imagem):
    # máscara da boneca pela segmentação do notebook 03 (só vale em fundo liso; senão devolve None)
    seg = pp.segmentar(Image.fromarray(imagem))
    return seg["mascara"] if seg["ok"] else None


def caixa_controle(imagem, caixa, rng, tentativas=500):
    # um retângulo do MESMO tamanho da caixa do acessório, em outro lugar, sem encostar nela.
    # se a segmentação funcionar, o centro do retângulo fica sobre a boneca (cobre roupa, e não fundo);
    # assim, a diferença entre cobrir o acessório e cobrir o controle mostra o peso do acessório,
    # e não só o efeito de colocar um retângulo cinza na imagem
    tam = imagem.shape[0]
    x0, y0, x1, y1 = caixa
    w, h = x1 - x0, y1 - y0
    mascara = mascara_boneca(imagem)
    for _ in range(tentativas):
        cx, cy = rng.uniform(0, tam - w), rng.uniform(0, tam - h)
        nova = (cx, cy, cx + w, cy + h)
        sobrepoe = not (nova[2] <= x0 or nova[0] >= x1 or nova[3] <= y0 or nova[1] >= y1)
        if sobrepoe:
            continue
        if mascara is not None and not mascara[int(cy + h / 2), int(cx + w / 2)]:
            continue
        return nova, mascara is not None
    return None, mascara is not None


def perturbar(imagem, tipo, nivel, rng=None):
    # versões alteradas de uma imagem uint8 (256 x 256 x 3):
    #   "cinza":    tons de cinza (luminância), repetidos nos 3 canais; nivel é ignorado
    #   "ruido":    ruído gaussiano com desvio `nivel` (na escala 0 a 255)
    #   "desfoque": filtro gaussiano com raio `nivel` pixels
    #   "brilho":   brilho multiplicado por `nivel` (1 = original)
    img = Image.fromarray(imagem)
    if tipo == "cinza":
        return np.array(img.convert("L").convert("RGB"))
    if tipo == "ruido":
        rng = rng if rng is not None else np.random.default_rng(config.seed)
        return np.clip(imagem.astype(np.float32) + rng.normal(0, nivel, imagem.shape), 0, 255).round().astype(np.uint8)
    if tipo == "desfoque":
        return np.array(img.filter(ImageFilter.GaussianBlur(radius=nivel))) if nivel > 0 else imagem.copy()
    if tipo == "brilho":
        return np.array(ImageEnhance.Brightness(img).enhance(nivel))
    raise ValueError(f"tipo de perturbação desconhecido: {tipo}")


def sobrepor(imagem, mapa, alfa=0.45):
    # imagem com o mapa (0 a 1, qualquer tamanho) por cima, em cores, para figuras
    import matplotlib
    mapa = np.array(Image.fromarray((np.clip(mapa, 0, 1) * 255).astype(np.uint8)).resize(imagem.shape[1::-1], Image.BILINEAR)) / 255
    cor = matplotlib.colormaps["jet"](mapa)[..., :3]
    return np.clip((1 - alfa) * imagem / 255 + alfa * cor, 0, 1)
