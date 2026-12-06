# laço de treino das redes (etapas 5 e 6)
#
# serve para a CNN própria e para a ResNet18: o modelo, o otimizador e os DataLoaders são criados
# por quem chama, e estas funções só treinam e avaliam.
#
# early stopping: a cada época, se o F1-macro de validação for o melhor até então, os pesos são
# copiados; depois de `paciencia` épocas sem melhorar, o treino para e a rede volta para os pesos
# da melhor época. a melhor época é guardada porque o modelo final é retreinado com todo o
# desenvolvimento pelo número de épocas da mediana das melhores épocas dos 5 folds.

import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

import config
from src import evaluate as ev
from src import preprocess as pp

MAX_EPOCAS = 50
PACIENCIA = 8
TAM_LOTE = 32


def criar_loader(imagens, rotulos, transform, embaralhar, tam_lote=TAM_LOTE):
    # DataLoader de um conjunto. no treino (embaralhar=True), o gerador com seed fixa faz o
    # embaralhamento e a augmentation se repetirem iguais a cada execução
    conjunto = pp.DatasetBarbie(imagens, rotulos, transform)
    if embaralhar:
        gerador = torch.Generator().manual_seed(config.seed)
        return DataLoader(conjunto, batch_size=tam_lote, shuffle=True, num_workers=2,
                          worker_init_fn=pp.iniciar_worker, generator=gerador)
    return DataLoader(conjunto, batch_size=64, shuffle=False, num_workers=2)


def treinar_uma_epoca(modelo, loader, otimizador, criterio, device):
    # uma passada por todos os lotes de treino. devolve a perda média e o F1-macro do treino
    # (o F1 do treino é calculado com augmentation e dropout ligados: serve só para as curvas)
    modelo.train()   # liga o dropout e faz o batchnorm usar as estatísticas do lote
    soma_perda, reais, previstos = 0.0, [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        otimizador.zero_grad()           # zera os gradientes do lote anterior
        logits = modelo(xb)              # forward: notas de cada classe
        perda = criterio(logits, yb)     # entropia cruzada (aplica o softmax por dentro)
        perda.backward()                 # backward: gradiente da perda em relação a cada peso
        otimizador.step()                # atualiza os pesos

        soma_perda += perda.item() * len(yb)
        reais.append(yb.cpu())
        previstos.append(logits.argmax(dim=1).cpu())

    reais, previstos = torch.cat(reais).numpy(), torch.cat(previstos).numpy()
    return soma_perda / len(reais), ev.metricas(reais, previstos)["f1_macro"]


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


def treinar(modelo, loader_treino, loader_valid, otimizador, device,
            max_epocas=MAX_EPOCAS, paciencia=PACIENCIA, mostrar=True):
    # treina com early stopping pelo F1-macro de validação.
    # devolve o modelo com os pesos da melhor época, as curvas, a melhor época, as métricas e as previsões
    criterio = nn.CrossEntropyLoss()
    historico = []
    melhor_f1, melhor_epoca, sem_melhora = -1.0, 0, 0
    inicio = time.time()
    for epoca in range(1, max_epocas + 1):
        perda_treino, f1_treino = treinar_uma_epoca(modelo, loader_treino, otimizador, criterio, device)
        perda_valid, reais, previstos = avaliar(modelo, loader_valid, criterio, device)
        m = ev.metricas(reais, previstos)
        historico.append({"epoca": epoca, "perda_treino": perda_treino, "perda_valid": perda_valid,
                          "f1_treino": f1_treino, "f1_valid": m["f1_macro"]})

        if m["f1_macro"] > melhor_f1:
            # melhorou: guarda uma cópia dos pesos e as previsões desta época
            melhor_f1, melhor_epoca, sem_melhora = m["f1_macro"], epoca, 0
            melhor_estado = copy.deepcopy(modelo.state_dict())
            melhores_metricas, melhor_previsto = m, previstos
        else:
            sem_melhora += 1

        if mostrar:
            print(f"época {epoca:2d} | perda treino {perda_treino:.3f} valid {perda_valid:.3f} | "
                  f"F1 treino {f1_treino:.3f} valid {m['f1_macro']:.3f}" + (" *" if sem_melhora == 0 else ""))
        if sem_melhora >= paciencia:
            break

    modelo.load_state_dict(melhor_estado)   # volta para os pesos da melhor época
    return {"modelo": modelo, "historico": pd.DataFrame(historico), "melhor_epoca": melhor_epoca,
            "metricas": melhores_metricas, "previsto": melhor_previsto, "tempo_s": time.time() - inicio}


def treinar_epocas_fixas(modelo, loader, otimizador, device, n_epocas, mostrar=True):
    # treina por um número fixo de épocas, sem validação (modelo final, com todo o desenvolvimento)
    criterio = nn.CrossEntropyLoss()
    for epoca in range(1, n_epocas + 1):
        perda, f1 = treinar_uma_epoca(modelo, loader, otimizador, criterio, device)
        if mostrar:
            print(f"época {epoca:2d} | perda treino {perda:.3f} | F1 treino {f1:.3f}")
    return modelo
