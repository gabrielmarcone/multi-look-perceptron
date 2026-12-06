# avaliação e gravação de resultados, usadas pelas três abordagens (etapas 4 a 7)
#
# todas as abordagens usam as mesmas métricas. cada abordagem grava os seus resultados em
# config.pasta_resultados, num arquivo próprio (nenhuma sobrescreve a de outra):
#   validacao_<abordagem>.csv   uma linha por configuração e fold (vira a tabela de candidatos)
#   oof_<abordagem>.npz         previsões out-of-fold (matriz de confusão da validação)
# e as figuras vão para config.pasta_figuras.
#
# a etapa 7 usa também o relatório completo (precisão, recall e F1 por classe), as métricas por
# subgrupo (com/sem caixa, fundo, fonte) e o intervalo de confiança por bootstrap de bonecas.

import os
import shutil
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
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


def desenhar_matriz(ax, y_true, y_pred, titulo, normalizar=True):
    # desenha a matriz de confusão num eixo do matplotlib (para juntar várias numa figura só).
    # normalizar=True: cor e porcentagem normalizadas por linha (cada linha soma 100%), com a contagem
    # absoluta embaixo. normalizar=False: só as contagens absolutas
    rotulos = list(range(len(config.classes)))
    absoluta = confusion_matrix(y_true, y_pred, labels=rotulos)
    total_linha = absoluta.sum(axis=1, keepdims=True)
    normalizada = np.divide(absoluta, total_linha, out=np.zeros(absoluta.shape), where=total_linha > 0)

    if normalizar:
        ax.imshow(normalizada, cmap="RdPu", vmin=0, vmax=1)
    else:
        ax.imshow(absoluta, cmap="RdPu", vmin=0, vmax=max(1, absoluta.max()))
    for i in rotulos:
        for j in rotulos:
            if normalizar:
                cor = "white" if normalizada[i, j] > 0.6 else "black"
                texto = f"{normalizada[i, j] * 100:.0f}%\n({absoluta[i, j]})"
            else:
                cor = "white" if absoluta[i, j] > 0.6 * absoluta.max() else "black"
                texto = str(absoluta[i, j])
            ax.text(j, i, texto, ha="center", va="center", fontsize=8, color=cor)
    ax.set_xticks(rotulos, config.classes, rotation=45, ha="right")
    ax.set_yticks(rotulos, config.classes)
    ax.set_xlabel("previsto")
    ax.set_ylabel("real")
    ax.set_title(titulo, fontsize=10)
    return absoluta


def plotar_matriz(y_true, y_pred, titulo, caminho=None):
    # matriz de confusão normalizada por linha, com a contagem absoluta embaixo da porcentagem
    fig, ax = plt.subplots(figsize=(5, 4.3))
    absoluta = desenhar_matriz(ax, y_true, y_pred, titulo)
    plt.tight_layout()
    if caminho:
        gravar(caminho, lambda c: plt.savefig(c, dpi=200))
    plt.show()
    return absoluta


def relatorio(y_true, y_pred):
    # métricas completas de um conjunto: acurácia, F1-macro, precisão e recall macro e, para cada
    # classe, precisão, recall, F1 e suporte (número de imagens). usado no teste (etapa 7)
    rotulos = list(range(len(config.classes)))
    precisao, recall, f1, suporte = precision_recall_fscore_support(
        y_true, y_pred, labels=rotulos, zero_division=0)
    resultado = {"n_imagens": int(len(y_true)),
                 "acuracia": float(accuracy_score(y_true, y_pred)),
                 "f1_macro": float(f1.mean()),
                 "precisao_macro": float(precisao.mean()),
                 "recall_macro": float(recall.mean()),
                 "por_classe": {}}
    for k, classe in enumerate(config.classes):
        resultado["por_classe"][classe] = {"precisao": float(precisao[k]), "recall": float(recall[k]),
                                           "f1": float(f1[k]), "suporte": int(suporte[k])}
    return resultado


def metricas_subgrupo(y_true, y_pred):
    # métricas de um pedaço do conjunto (por exemplo, só as imagens com caixa).
    # o F1-macro usa só as classes que aparecem no pedaço: uma classe sem nenhuma imagem real ali
    # entraria com F1 = 0 e puxaria a média para baixo sem o modelo ter errado nada dela
    presentes = sorted(set(np.asarray(y_true).tolist()))
    return {"n_imagens": int(len(y_true)), "n_classes": len(presentes),
            "acuracia": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, labels=presentes, average="macro", zero_division=0))}


def bootstrap_por_boneca(y_true, y_pred, bonecas, n=2000, seed=config.seed):
    # intervalo de confiança de 95% para a acurácia e o F1-macro, sorteando BONECAS (e não fotos).
    # as fotos da mesma boneca não são independentes (o modelo acerta ou erra quase todas juntas),
    # então sortear fotos daria um intervalo estreito demais. em cada repetição, cada classe
    # sorteia, com reposição, o mesmo número de bonecas que tem no conjunto, e todas as fotos das
    # bonecas sorteadas entram. devolve a distribuição e os percentis 2,5% e 97,5%
    y_true, y_pred, bonecas = np.asarray(y_true), np.asarray(y_pred), np.asarray(bonecas)
    rng = np.random.default_rng(seed)
    fotos_da_boneca = {b: np.flatnonzero(bonecas == b) for b in np.unique(bonecas)}
    bonecas_da_classe = {c: np.unique(bonecas[y_true == c]) for c in np.unique(y_true)}
    rotulos = list(range(len(config.classes)))
    acuracias, f1s = [], []
    for _ in range(n):
        indices = np.concatenate([fotos_da_boneca[b] for lista in bonecas_da_classe.values()
                                  for b in rng.choice(lista, size=len(lista), replace=True)])
        acuracias.append(accuracy_score(y_true[indices], y_pred[indices]))
        f1s.append(f1_score(y_true[indices], y_pred[indices], labels=rotulos, average="macro", zero_division=0))
    acuracias, f1s = np.array(acuracias), np.array(f1s)
    return {"n_repeticoes": n,
            "acuracia_ic95": [float(np.percentile(acuracias, 2.5)), float(np.percentile(acuracias, 97.5))],
            "f1_macro_ic95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
            "f1_macro_amostras": f1s}
