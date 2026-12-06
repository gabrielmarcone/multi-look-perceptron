# avaliação e gravação de resultados, usadas pelas três abordagens (etapas 4 a 7)
#
# todas as abordagens usam as mesmas métricas. cada abordagem grava os seus resultados em
# config.pasta_resultados, num arquivo próprio (nenhuma sobrescreve a de outra):
#   validacao_<abordagem>.csv   uma linha por configuração e fold (vira a tabela de candidatos)
#   oof_<abordagem>.npz         previsões out-of-fold (matriz de confusão da validação)
# e as figuras vão para config.pasta_figuras.

import os
import shutil
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config

N_FOLDS = 5


def metricas(y_true, y_pred):
    # acurácia, F1-macro e F1 de cada classe (rótulos na ordem de config.classes)
    rotulos = list(range(len(config.classes)))
    resultado = {"acuracia": accuracy_score(y_true, y_pred),
                 "f1_macro": f1_score(y_true, y_pred, labels=rotulos, average="macro", zero_division=0)}
    f1_classes = f1_score(y_true, y_pred, labels=rotulos, average=None, zero_division=0)
    for classe, valor in zip(config.classes, f1_classes):
        resultado["f1_" + classe] = valor
    return resultado


def avaliar_cv(classificador, X, y, folds):
    # validação cruzada para modelos do scikit-learn: em cada rodada, o scaler e o classificador
    # são ajustados só no treino (4 folds) e avaliados no fold que ficou de fora.
    # devolve as métricas de cada fold e as previsões out-of-fold de todas as imagens
    linhas = []
    previsto = np.full(len(y), -1)
    for f in range(N_FOLDS):
        treino, valid = folds != f, folds == f
        modelo = make_pipeline(StandardScaler(), clone(classificador))
        inicio = time.time()
        modelo.fit(X[treino], y[treino])
        previsto[valid] = modelo.predict(X[valid])
        linhas.append({"fold": f, **metricas(y[valid], previsto[valid]), "tempo_s": time.time() - inicio})
    assert (previsto >= 0).all()
    return linhas, previsto


def gravar(caminho, escrever):
    # grava um arquivo no drive com segurança: escreve primeiro numa pasta local do colab, apaga a
    # versão antiga no drive (se existir) e só então copia o arquivo pronto. regravar o mesmo arquivo
    # direto no drive pode deixar cópias com o mesmo nome, e uma queda no meio deixaria um arquivo
    # pela metade. `escrever` recebe o caminho local, por exemplo lambda c: tabela.to_csv(c, index=False)
    pasta_local = tempfile.mkdtemp()
    temporario = os.path.join(pasta_local, os.path.basename(caminho))
    escrever(temporario)
    assert os.path.exists(temporario), f"nada foi escrito em {temporario}"
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    if os.path.exists(caminho):
        os.remove(caminho)
    shutil.copyfile(temporario, caminho)
    shutil.rmtree(pasta_local)


def plotar_matriz(y_true, y_pred, titulo, caminho=None):
    # matriz de confusão normalizada por linha, com a contagem absoluta embaixo da porcentagem
    rotulos = list(range(len(config.classes)))
    absoluta = confusion_matrix(y_true, y_pred, labels=rotulos)
    normalizada = absoluta / absoluta.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(normalizada, cmap="RdPu", vmin=0, vmax=1)
    for i in rotulos:
        for j in rotulos:
            cor = "white" if normalizada[i, j] > 0.6 else "black"
            ax.text(j, i, f"{normalizada[i, j] * 100:.0f}%\n({absoluta[i, j]})",
                    ha="center", va="center", fontsize=8, color=cor)
    ax.set_xticks(rotulos, config.classes, rotation=45, ha="right")
    ax.set_yticks(rotulos, config.classes)
    ax.set_xlabel("previsto")
    ax.set_ylabel("real")
    ax.set_title(titulo, fontsize=10)
    plt.tight_layout()
    if caminho:
        gravar(caminho, lambda c: plt.savefig(c, dpi=200))
    plt.show()
    return absoluta
