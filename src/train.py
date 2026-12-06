# laço de treino das redes (etapas 5 e 6)
#
# serve para a CNN própria e para a ResNet18. quem chama passa duas funções, uma que cria o modelo
# e outra que cria o otimizador, e os DataLoaders. a seed é fixada aqui dentro, logo antes de criar
# o modelo, então os pesos iniciais e a ordem dos lotes são sempre os mesmos para a mesma seed.
#
# receita de treino (igual para todas as configurações, na validação cruzada e no modelo final):
#   - número fixo de épocas (N_EPOCAS), sem early stopping;
#   - taxa de aprendizado com aquecimento linear nas primeiras épocas e depois descida em cosseno
#     até perto de zero no fim. com o passo diminuindo, os pesos se acomodam e as últimas épocas
#     ficam estáveis;
#   - a métrica de validação relatada é a da ÚLTIMA época. nenhuma época é escolhida olhando a
#     validação, então a validação cruzada não fica otimista, e o modelo final (treinado com todo o
#     desenvolvimento) segue exatamente a mesma receita.
#
# por que não early stopping: na primeira versão da etapa 5, com taxa de aprendizado constante, o F1
# de validação oscilava entre 0,2 e 0,55 de uma época para a outra. guardar a melhor época era pegar
# o maior valor de uma curva ruidosa, o que deixava o resultado otimista.

import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

import config
from src import evaluate as ev
from src import preprocess as pp
from src.utils import fixar_seed

# muda quando a receita muda; entra no nome dos arquivos de resultado de cada treino, para um
# resultado de uma receita antiga nunca ser confundido com um da receita atual
RECEITA = "cosseno40_v1"

N_EPOCAS = 40              # épocas de todo treino
EPOCAS_AQUECIMENTO = 2     # épocas em que a taxa de aprendizado sobe de perto de zero até o valor escolhido
TAM_LOTE = 32


def pesos_balanceados(rotulos, n_classes=len(config.classes)):
    # peso de cada classe na entropia cruzada: n / (n_classes * n_da_classe).
    # classes com menos imagens pesam mais, o que alinha o treino com o F1-macro (todas as classes
    # valem igual). calcular sempre só com os rótulos do treino da rodada
    contagem = np.bincount(np.asarray(rotulos), minlength=n_classes)
    assert (contagem > 0).all(), "alguma classe não tem imagem no treino"
    return torch.tensor(len(rotulos) / (n_classes * contagem), dtype=torch.float32)


def criar_loader(imagens, rotulos, transform, embaralhar, tam_lote=TAM_LOTE):
    # DataLoader de um conjunto. no treino (embaralhar=True), o gerador com seed fixa faz o
    # embaralhamento e a augmentation se repetirem iguais a cada execução
    conjunto = pp.DatasetBarbie(imagens, rotulos, transform)
    if embaralhar:
        gerador = torch.Generator().manual_seed(config.seed)
        # um lote final com 1 imagem só quebraria a batchnorm no treino; nesse caso ele é descartado
        descartar_ultimo = len(conjunto) % tam_lote == 1
        return DataLoader(conjunto, batch_size=tam_lote, shuffle=True, num_workers=2, drop_last=descartar_ultimo,
                          worker_init_fn=pp.iniciar_worker, generator=gerador)
    return DataLoader(conjunto, batch_size=64, shuffle=False, num_workers=2)


def fator_taxa(passo, passos_aquecimento, passos_total):
    # multiplicador da taxa de aprendizado no passo (lote) `passo`, contado a partir de 0:
    # sobe em linha reta durante o aquecimento e depois desce em cosseno até 0 no último passo
    if passo < passos_aquecimento:
        return (passo + 1) / passos_aquecimento
    progresso = (passo - passos_aquecimento) / max(1, passos_total - passos_aquecimento)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progresso)))


def criar_agendador(otimizador, n_epocas, passos_por_epoca, epocas_aquecimento=EPOCAS_AQUECIMENTO):
    # o agendador atualiza a taxa a cada lote (e não a cada época), então a curva é suave
    total = n_epocas * passos_por_epoca
    aquecimento = min(epocas_aquecimento * passos_por_epoca, total)
    return torch.optim.lr_scheduler.LambdaLR(otimizador, lambda passo: fator_taxa(passo, aquecimento, total))


def treinar_uma_epoca(modelo, loader, otimizador, agendador, criterio, device):
    # uma passada por todos os lotes de treino. devolve a perda média e o F1-macro do treino
    # (o F1 do treino é calculado com augmentation e dropout ligados: serve só para as curvas)
    modelo.train()   # liga o dropout e faz o batchnorm usar as estatísticas do lote
    soma_perda, n, reais, previstos = 0.0, 0, [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        otimizador.zero_grad()           # zera os gradientes do lote anterior
        logits = modelo(xb)              # forward: notas de cada classe
        perda = criterio(logits, yb)     # entropia cruzada (aplica o softmax por dentro)
        perda.backward()                 # backward: gradiente da perda em relação a cada peso
        otimizador.step()                # atualiza os pesos
        agendador.step()                 # ajusta a taxa de aprendizado para o próximo lote

        soma_perda += perda.item() * len(yb)
        n += len(yb)
        reais.append(yb.cpu())
        previstos.append(logits.argmax(dim=1).cpu())

    reais, previstos = torch.cat(reais).numpy(), torch.cat(previstos).numpy()
    return soma_perda / n, ev.metricas(reais, previstos)["f1_macro"]


@torch.no_grad()
def avaliar(modelo, loader, criterio, device):
    # previsões em um conjunto sem treinar. devolve a perda média, os rótulos reais e os previstos
    modelo.eval()   # desliga o dropout e faz o batchnorm usar as estatísticas guardadas no treino
    soma_perda, reais, previstos = 0.0, [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = modelo(xb)
        soma_perda += criterio(logits, yb).item() * len(yb)
        reais.append(yb.cpu())
        previstos.append(logits.argmax(dim=1).cpu())
    reais, previstos = torch.cat(reais).numpy(), torch.cat(previstos).numpy()
    return soma_perda / len(reais), reais, previstos


@torch.no_grad()
def prever(modelo, imagens, device, tamanho=config.img_size):
    # probabilidades (softmax) de cada classe para cada imagem, sem augmentation e sem embaralhar.
    # imagens: array N x TAM_BASE x TAM_BASE x 3 em uint8. devolve um array N x 5, na ordem das imagens
    modelo.eval()
    loader = criar_loader(imagens, np.zeros(len(imagens), dtype=int), pp.transform_avaliacao(tamanho), embaralhar=False)
    probs = [torch.softmax(modelo(xb.to(device)), dim=1).cpu() for xb, _ in loader]
    return torch.cat(probs).numpy()


def _rodar(criar_modelo, criar_otimizador, loader_treino, loader_valid, device, n_epocas, pesos_classes,
           seed, mostrar):
    # o treino de verdade, usado por treinar() e por treinar_sem_validacao(): mesma receita nos dois
    fixar_seed(seed)                                   # antes de criar o modelo: mesmos pesos iniciais
    modelo = criar_modelo().to(device)
    otimizador = criar_otimizador(modelo)
    agendador = criar_agendador(otimizador, n_epocas, len(loader_treino))
    pesos = None if pesos_classes is None else pesos_classes.to(device)
    criterio = nn.CrossEntropyLoss(weight=pesos)

    historico, ultimo = [], None
    inicio = time.time()
    for epoca in range(1, n_epocas + 1):
        taxa = otimizador.param_groups[0]["lr"]          # taxa usada no primeiro lote desta época
        perda_treino, f1_treino = treinar_uma_epoca(modelo, loader_treino, otimizador, agendador, criterio, device)
        linha = {"epoca": epoca, "lr": taxa, "perda_treino": perda_treino, "f1_treino": f1_treino}

        if loader_valid is not None:
            perda_valid, reais, previstos = avaliar(modelo, loader_valid, criterio, device)
            ultimo = (ev.metricas(reais, previstos), previstos)
            linha.update({"perda_valid": perda_valid, "f1_valid": ultimo[0]["f1_macro"]})
        historico.append(linha)

        if mostrar:
            texto = f"época {epoca:2d} | lr {taxa:.2e} | perda treino {perda_treino:.3f}"
            if loader_valid is not None:
                texto += f" valid {linha['perda_valid']:.3f} | F1 treino {f1_treino:.3f} valid {linha['f1_valid']:.3f}"
            else:
                texto += f" | F1 treino {f1_treino:.3f}"
            print(texto)

    resultado = {"modelo": modelo, "historico": pd.DataFrame(historico), "tempo_s": time.time() - inicio}
    if ultimo is not None:
        resultado["metricas"], resultado["previsto"] = ultimo   # da última época
    return resultado


def treinar(criar_modelo, criar_otimizador, loader_treino, loader_valid, device,
            n_epocas=N_EPOCAS, pesos_classes=None, seed=config.seed, mostrar=True):
    # treina por n_epocas e avalia a validação ao fim de cada época (só para as curvas).
    # devolve o modelo da última época, as curvas, as métricas e as previsões da última época
    return _rodar(criar_modelo, criar_otimizador, loader_treino, loader_valid, device, n_epocas,
                  pesos_classes, seed, mostrar)


def treinar_sem_validacao(criar_modelo, criar_otimizador, loader_treino, device,
                          n_epocas=N_EPOCAS, pesos_classes=None, seed=config.seed, mostrar=True):
    # mesma receita, sem validação: modelo final, treinado com todo o desenvolvimento
    return _rodar(criar_modelo, criar_otimizador, loader_treino, None, device, n_epocas,
                  pesos_classes, seed, mostrar)
