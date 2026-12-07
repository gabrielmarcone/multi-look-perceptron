<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:ffb6d9,50:ff69b4,100:e0218a&height=200&section=header&text=multi-look-perceptron&fontSize=46&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Qual%20%C3%A9%20a%20profiss%C3%A3o%20dessa%20Barbie%3F&descAlignY=56&descSize=20" width="100%" alt="multi-look-perceptron"/>

### 💖 Classificação da profissão de bonecas Barbie a partir de fotos 💖

*Projeto final de **Tópicos Avançados em Sistemas Inteligentes** (Visão Computacional) · UESB · Ciência da Computação · 2026.2*

<br/>

![Python](https://img.shields.io/badge/Python-3-e0218a?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-ff69b4?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-c71585?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-GPU%20T4-db7093?style=for-the-badge&logo=googlecolab&logoColor=white)

<br/>

<a href="https://gabrielmarcone.github.io/multi-look-perceptron/"><img src="https://img.shields.io/badge/Experimente%20ao%20vivo-Qual%20a%20profiss%C3%A3o%20da%20sua%20Barbie%3F-ff1493?style=for-the-badge" alt="Experimente o site ao vivo"/></a>

<br/><br/>

| 🩺 **Médica** | 🩰 **Bailarina** | 📚 **Professora** | 👩‍🍳 **Chef** | 🚀 **Astronauta** |
|:---:|:---:|:---:|:---:|:---:|

</div>

---

## 🎀 Sumário

- [💗 Sobre o projeto](#-sobre-o-projeto)
- [👯 Integrantes](#-integrantes)
- [🗺️ Etapas](#️-etapas)
- [🏗️ Arquitetura](#️-arquitetura)
- [📸 Dataset](#-dataset)
- [✨ Pré-processamento](#-pré-processamento)
- [🧠 Abordagens](#-abordagens)
- [📊 Resultados na validação cruzada](#-resultados-na-validação-cruzada)
- [🎯 Modelo final e teste](#-modelo-final-e-teste)
- [🔬 Análise de erros e pergunta de pesquisa](#-análise-de-erros-e-pergunta-de-pesquisa)
- [📄 Artigo](#-artigo)
- [📷 Site e câmera ao vivo](#-site-e-câmera-ao-vivo)
- [📚 Conteúdos de TASI no projeto](#-conteúdos-de-tasi-no-projeto)
- [🛠️ Tecnologias](#️-tecnologias)
- [🚀 Como rodar](#-como-rodar)
- [🔒 Cuidados para um resultado honesto](#-cuidados-para-um-resultado-honesto)
- [📎 Avisos](#-avisos)

---

## 💗 Sobre o projeto

O projeto classifica a **profissão de uma Barbie** a partir de uma foto, entre cinco classes. Comparamos três abordagens de Visão Computacional, do clássico ao profundo, e escolhemos a melhor pela validação cruzada:

1. **Modelo linear sobre features feitas à mão** (cor HSV, HOG e LBP);
2. **CNN própria**, treinada do zero;
3. **Transfer learning com ResNet18** pré-treinada no ImageNet.

> [!NOTE]
> **Pergunta de pesquisa:** o modelo reconhece a profissão pelos **acessórios** (estetoscópio, touca, capacete) ou só pela **cor e forma da roupa**?

| Classe | Pistas visuais típicas | Dificuldade esperada |
|---|---|---|
| 🩺 Médica | jaleco branco, estetoscópio, prancheta, paciente mirim | jaleco × dólmã de chef; acessórios pequenos |
| 🩰 Bailarina | tutu, collant, sapatilha de ponta, coque | a roupa já define a classe |
| 📚 Professora | lousa, livros, globo, alunos mirins, óculos | roupa comum e variada |
| 👩‍🍳 Chef | dólmã branco, touca alta, avental, panelas | roupa branca parecida com a da médica |
| 🚀 Astronauta | traje espacial, capacete, bandeira, foguete | traje branco; capacete às vezes fora da foto |

**Hipótese:** a bailarina é reconhecida pela roupa. Médica, chef e astronauta usam roupa branca, então só se separam pelos acessórios. A professora depende quase só do cenário.

---

## 👯 Integrantes

<div align="center">
<table>
<tr>
<td align="center">
<a href="https://github.com/carolinamor4es">
<img src="https://github.com/carolinamor4es.png" width="80" alt="Carolina de Moraes"/><br/>
<sub><b>Carolina de Moraes</b></sub>
</a>
</td>
<td align="center">
<a href="https://github.com/cibellyhnb">
<img src="https://github.com/cibellyhnb.png" width="80" alt="Cibelly Batista"/><br/>
<sub><b>Cibelly Batista</b></sub>
</a>
</td>
<td align="center">
<a href="https://github.com/gabrielmarcone">
<img src="https://github.com/gabrielmarcone.png" width="80" alt="Gabriel Marcone"/><br/>
<sub><b>Gabriel Marcone</b></sub>
</a>
</td>
<td align="center">
<a href="https://github.com/Giovana-Fortunato">
<img src="https://github.com/Giovana-Fortunato.png" width="80" alt="Giovana Fortunato"/><br/>
<sub><b>Giovana Fortunato</b></sub>
</a>
</td>
</tr>
</table>
</div>

---

## 🗺️ Etapas

| | Etapa | Notebook |
|:---:|---|:---:|
| 0 | Organização e setup | `00_setup` |
| 1 | Coleta e curadoria das imagens | `01_coleta`, `01b_agrupamento` |
| 2 | Divisão: teste + 5 folds por boneca | `02_divisao` |
| 3 | Pré-processamento, segmentação e augmentation | `03_preprocessamento` |
| 4 | Modelo linear sobre features feitas à mão | `04_modelo_linear_features` |
| 5 | CNN própria | `05_cnn_propria` |
| 6 | Transfer learning com ResNet18 | `06_transfer_learning` |
| 7 | Escolha do modelo final e teste (aberto uma única vez) | `07_selecao_e_teste_final` |
| 8 | Análise de erros, Grad-CAM e pergunta de pesquisa | `08_analise_erros` |
| 9 | Artigo científico (SBC + ABNT) | [`docs/artigo`](docs/artigo/Artigo_Profissoes_Barbie.pdf) |
| 10 | Apresentação | [`docs/slide`](docs/slide/slide-barbie-profissoes.pptx) |

---

## 🏗️ Arquitetura

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#ffe0f0','primaryTextColor':'#5a1036','primaryBorderColor':'#e0218a','lineColor':'#e0218a','fontFamily':'arial'}}}%%
flowchart LR
    A["📥 Coleta na web<br/>(DuckDuckGo)"] --> B["🧹 Curadoria<br/>limpeza + recortes"]
    B --> C["🏷️ Anotação por produto<br/>boneca_id · caixa · fundo"]
    C --> D["✂️ Divisão por boneca<br/>teste 20% + 5 folds"]
    D --> E["✨ Pré-processamento<br/>versão A (inteira)<br/>versão B (recorte)"]
    E --> F1["📐 Linear<br/>HSV + HOG + LBP"]
    E --> F2["🧠 CNN própria"]
    E --> F3["🔁 ResNet18<br/>transfer learning"]
    F1 --> G["🏆 Escolha pela<br/>validação cruzada"]
    F2 --> G
    F3 --> G
    G --> H["🎯 Teste<br/>(uma única vez)"]
    H --> I["🔍 Análise de erros<br/>Grad-CAM · oclusão"]
    I --> J["📄 Artigo<br/>SBC + ABNT"]
```

### Estrutura do repositório

```text
multi-look-perceptron/
├── config.py               # classes, seed, tamanhos e caminhos no Drive
├── requirements.txt
├── data/
│   ├── bonecas.csv         # anotação manual: boneca_id, tem_caixa, fundo
│   ├── metadata.csv        # todas as imagens com fonte, url e anotações
│   └── splits.csv          # divisão congelada: teste / dev + fold
├── notebooks/              # um notebook por etapa (rodam no Colab)
├── src/
│   ├── preprocess.py       # padronização, segmentação, augmentation e dataset
│   ├── features.py         # histograma HSV, HOG e LBP
│   ├── models.py           # CNN própria e ResNet18 (transfer learning)
│   ├── train.py            # laço de treino das redes (CNN e ResNet18)
│   ├── evaluate.py         # métricas, validação cruzada, matrizes, bootstrap por boneca e gravação no Drive
│   ├── analise.py          # Grad-CAM, oclusão e perturbações (etapa 8)
│   └── utils.py            # seed fixa e escolha do dispositivo
└── docs/
    ├── figuras/            # gráficos usados neste README
    ├── artigo/             # artigo final (PDF)
    ├── slide/              # apresentação final (PPTX)
    ├── index.html          # site do projeto (GitHub Pages)
    ├── site/               # estilo e scripts do site e da câmera ao vivo
    ├── modelo/             # modelo final exportado em ONNX para o site
    └── img/                # fotos e enfeites do site
```

As imagens, os pesos dos modelos e os resultados brutos ficam no **Google Drive** compartilhado (`barbie-profissoes/`), não no GitHub.

---

## 📸 Dataset

**Coleta.** Busca de imagens com o DuckDuckGo (biblioteca `ddgs`), com 10 termos por profissão e filtro pelo título. Imagens repetidas foram removidas por *perceptual hash* (pHash). Depois, o grupo apagou à mão as imagens que não serviam e fez recortes de algumas fotos. Esses recortes, 83 no total, aparecem como `tratada pelo grupo` na coluna `fonte`.

**Anotação por produto.** O ponto mais importante do dataset: fotos do **mesmo produto** (a mesma boneca com a mesma roupa, na caixa ou fora dela, de lojas diferentes) recebem o mesmo `boneca_id`. Assim, a mesma boneca nunca aparece no treino e no teste ao mesmo tempo. Um agrupamento automático com a ResNet18 foi testado primeiro, mas separava fotos do mesmo produto, e por isso foi trocado por uma anotação manual. Cada imagem também foi anotada com `tem_caixa` (boneca na embalagem) e `fundo` (`limpo` ou `cenario`).

| Profissão | Imagens | Bonecas distintas | Usadas (máx. 15 por boneca) | Desenvolvimento | Teste | Bonecas no teste |
|---|---:|---:|---:|---:|---:|---:|
| 🩺 Médica | 192 | 28 | 169 | 136 | 33 | 5 |
| 🩰 Bailarina | 226 | 33 | 150 | 120 | 30 | 7 |
| 📚 Professora | 174 | 23 | 139 | 111 | 28 | 3 |
| 👩‍🍳 Chef | 172 | 26 | 130 | 104 | 26 | 6 |
| 🚀 Astronauta | 175 | 12 | 110 | 87 | 23 | 2 |
| **Total** | **939** | **122** | **698** | **558** | **140** | **23** |

**Divisão** (`StratifiedGroupKFold`, agrupando por boneca):
- **Teste:** 20% das bonecas, guardado até a Etapa 7.
- **Desenvolvimento:** os outros 80%, divididos em 5 folds para a validação cruzada.
- **Seed da divisão:** escolhida só pelo equilíbrio das contagens entre os folds, nunca por resultado de modelo.

**Conferências antes de salvar:**
- nenhuma boneca no teste e no desenvolvimento ao mesmo tempo;
- nenhum código de produto da Mattel nos dois lados;
- nenhuma imagem quase idêntica (pHash) entre teste e desenvolvimento.

> [!WARNING]
> Astronauta tem só **12 produtos distintos**, e apenas 2 deles caem no teste. A nota dessa classe no teste vai ser instável, e isso fica registrado como limitação.

---

## ✨ Pré-processamento

Todo o pré-processamento fica em `src/preprocess.py` e é o mesmo para as três abordagens. Nada nele é calculado a partir do conjunto de dados, então não há vazamento entre treino, validação e teste.

**1. Padronização (versão A, a imagem inteira):**
- converte qualquer formato para RGB; o fundo transparente vira branco;
- reduz mantendo a proporção e completa até um quadrado de 256×256;
- o preenchimento usa a **cor da borda da própria imagem**, para não criar faixas artificiais que viram pista falsa;
- a rede recebe 224×224, normalizada com a média e o desvio do ImageNet.

**2. Segmentação boneca/fundo (versão B, só a boneca):**

`HSV → mapa de diferença para a cor do fundo → limiar de Otsu → abertura e fechamento → preenchimento de buracos → componentes conectados → recorte pela caixa da máscara`

Quando o fundo não é liso, a versão B fica igual à A. Assim, um recorte errado nunca entra no treino.

| Tipo de foto (desenvolvimento) | Segmentação funcionou |
|---|:---:|
| fundo liso, sem caixa | **92%** |
| fundo liso, na caixa | **76%** |
| com cenário | 19–32% |

**3. Augmentation (só no treino):**

| Transformação | Valor |
|---|---|
| Rotação (cantos com a cor do fundo) | ±10° |
| Recorte aleatório | escala 0,7–1,0, proporção 0,9–1,1 |
| Espelhamento horizontal | p = 0,5 |
| Brilho / contraste / matiz | 0,2 / 0,2 / 0,02 |
| Desfoque gaussiano | p = 0,2 |

---

## 🧠 Abordagens

<details open>
<summary><b>📐 Etapa 4: modelo linear sobre features feitas à mão</b></summary>

<br/>

| Descritor | O que mede | Tamanho |
|---|---|---:|
| Histograma HSV 8×8×8 | quais cores aparecem | 512 |
| HOG (células 16×16, 9 orientações) | forma e contornos | 1.764 |
| LBP uniforme (P = 8, R = 1) | textura | 10 |

As features são padronizadas com z-score (ajustado só no treino de cada fold) e entram num classificador: **regressão logística**, **SVM linear** ou **k-NN** como referência. A busca testou 48 configurações (C, `class_weight`, k, com e sem recorte) × 5 folds.

</details>

<details open>
<summary><b>🧠 Etapa 5: CNN própria</b></summary>

<br/>

```text
entrada 3×224×224
 → [Conv 3×3 → BatchNorm → ReLU → MaxPool] × 4   (32 → 64 → 128 → 256 filtros)
 → GlobalAvgPool → Dropout(0,5) → Linear(256, 5)        ≈ 390 mil parâmetros
```

- **Otimização:** AdamW, com entropia cruzada ponderada por classe.
- **Taxa de aprendizado:** aquecimento de 2 épocas e depois descida em cosseno.
- **Duração:** 40 épocas fixas, sem early stopping. A métrica é a da **última época**, então nenhuma escolha de época é feita olhando a validação.
- **Busca:** 16 configurações no fold 0 (lr, weight decay, augmentation, 3 ou 4 blocos). As 2 melhores foram para a validação cruzada completa.

</details>

<details>
<summary><b>🔁 Etapa 6: ResNet18 com transfer learning</b></summary>

<br/>

ResNet18 pré-treinada no ImageNet, com a última camada trocada por `Linear(512, 5)` (`ResNet18Transfer`, em `src/models.py`). O treino tem duas fases:
- **Fase A (extração de features):** o backbone fica congelado, inclusive as estatísticas da BatchNorm, e só a nova camada aprende (2.565 parâmetros, lr 1e-3, 10 épocas).
- **Fase B (*fine-tuning*):** continuando da fase A, o último estágio (`layer4`) é descongelado e aprende com uma taxa menor que a da cabeça (lr 1e-4 ou 3e-5 no `layer4`, 1e-3 na cabeça, 20 épocas).
- **Busca (fold 0):** {só fase A, fase A + B} × lr do `layer4` ∈ {1e-4, 3e-5} × com/sem augmentation = 6 configurações. As 2 melhores vão para a validação cruzada completa.

Usa o mesmo laço de treino, os mesmos folds e as mesmas métricas da CNN própria: épocas fixas, aquecimento + cosseno em cada fase, métrica da última época e peso por classe (sem early stopping, pelo mesmo motivo da Etapa 5).

</details>

---

## 📊 Resultados na validação cruzada

> [!IMPORTANT]
> Os números desta seção são da **validação cruzada no desenvolvimento** (558 imagens, 5 folds agrupados por boneca), que é onde as escolhas foram feitas. O teste foi aberto uma única vez, na Etapa 7: veja [Modelo final e teste](#-modelo-final-e-teste).

<div align="center">
<img src="docs/figuras/f1_por_modelo.png" width="80%" alt="F1-macro de cada abordagem na validação cruzada"/>
</div>

| Abordagem | Melhor configuração | F1-macro | Acurácia |
|---|---|:---:|:---:|
| 🔁 **ResNet18** | fases A + B, lr do `layer4` 1e-4, com augmentation | **0,800 ± 0,072** | 0,815 |
| 🧠 CNN própria | 4 blocos, sem augmentation, lr 1e-3 | 0,610 ± 0,058 | 0,618 |
| 📐 Regressão logística | versão B (recorte), C = 0,01 | 0,558 ± 0,080 | 0,568 |
| 📐 SVM linear | versão B (recorte), C = 0,01 | 0,522 ± 0,040 | 0,530 |
| 📐 k-NN (referência) | versão B (recorte), k = 1 | 0,389 ± 0,053 | 0,409 |

<div align="center">
<img src="docs/figuras/f1_por_classe.png" width="80%" alt="F1 por profissão: modelo linear, CNN própria e ResNet18"/>
</div>

### 🔍 O que já aprendemos

- 💅 **O recorte da boneca ajuda o modelo linear.** A versão B ganhou da A em **5 de 5 folds** (+0,032 em média) e em 103 de 120 comparações entre configurações.
- 🎨 **Cor e forma se completam** (ablação do modelo linear):

  | Features | F1-macro |
  |---|:---:|
  | só cor (HSV) | 0,451 |
  | só forma (HOG) | 0,475 |
  | só textura (LBP) | 0,217 |
  | cor + forma | 0,556 |
  | todas | **0,558** |

- 🩰 **A bailarina é a profissão mais fácil** nos três modelos (F1 de 0,91 na ResNet18), como a hipótese previa: a roupa já define a classe.
- 👩‍🍳 **A chef era a mais difícil** no modelo linear e na CNN: 19% delas iam para médica, pela roupa branca. Na ResNet18 ela teve o maior ganho (F1 de 0,48 para 0,79) e só 10% vão para médica.
- 🧠 **A CNN própria foi melhor na média** que o modelo linear (+0,052, ganhando em 4 de 5 folds). Mas, com só 5 folds, a diferença **não é estatisticamente significativa** (teste t pareado, p ≈ 0,30).
- 📉 **A CNN treinada do zero decora o treino:** F1 de cerca de 0,9 no treino contra 0,6 na validação.
- 🔁 **A ResNet18 pré-treinada é a melhor abordagem até aqui:** F1-macro de **0,800 ± 0,072**, ganhando da CNN própria em **5 de 5 folds** (+0,190 em média, p ≈ 0,02) e do modelo linear em 5 de 5 (+0,242, p ≈ 0,003). Todas as profissões melhoraram.
- ✨ **O fine-tuning é o que faz a diferença:** só com a cabeça nova (backbone congelado), a ResNet18 ficou em 0,68 no fold 0, perto do modelo linear (0,69). Liberar o `layer4` acrescentou de 0,13 a 0,18. A taxa do `layer4` (1e-4 ou 3e-5) quase não mudou o resultado, e a augmentation ajudou um pouco (ao contrário da CNN).
- 📚 **A professora, que devia ser a mais difícil, ficou em segundo lugar** na ResNet18 (F1 de 0,84). Ela acerta 95% das professoras, mas recebe muitas médicas (12%) e astronautas (13%).
- 🚀 **A astronauta passou a ser a mais difícil** (F1 de 0,70, só 61% acertadas). É a classe com menos produtos distintos (12, só 2 em cada fold), então cada boneca pesa muito no resultado.
- ⚠️ **A ResNet18 ainda decora o treino** (F1 de treino perto de 1,0), mas, por partir de features do ImageNet, chega bem mais longe na validação que a CNN treinada do zero.

<details>
<summary><b>📈 Ver matrizes de confusão e curvas de treino</b></summary>

<br/>

<div align="center">

| Modelo linear (regressão logística, recorte) | CNN própria | ResNet18 |
|:---:|:---:|:---:|
| <img src="docs/figuras/matriz_linear_validacao.png" width="100%" alt="matriz de confusão do modelo linear"/> | <img src="docs/figuras/matriz_cnn_validacao.png" width="100%" alt="matriz de confusão da CNN própria"/> | <img src="docs/figuras/matriz_resnet18_validacao.png" width="100%" alt="matriz de confusão da ResNet18"/> |

<img src="docs/figuras/curvas_cnn_cv.png" width="75%" alt="F1 de validação da CNN por época nos 5 folds"/>

*F1 de validação da CNN a cada época, nos 5 folds: com a taxa de aprendizado descendo em cosseno, o treino se estabiliza no fim.*

<img src="docs/figuras/resnet18_cv_e_comparacao.png" width="100%" alt="F1 de validação da ResNet18 por época nos 5 folds e comparação das três abordagens"/>

*À esquerda, F1 de validação da ResNet18 a cada época nos 5 folds (a linha tracejada marca o início do fine-tuning). À direita, o F1-macro das três abordagens em cada fold.*

</div>

</details>

---

## 🎯 Modelo final e teste

> [!NOTE]
> O teste foi aberto **uma única vez**, em 06/12/2026 às 09:22, com o modelo escolhido e registrado um segundo antes (sha256 dos pesos `f6c13b4a…`). O resultado completo está em [`resultados/teste_final.json`](resultados/teste_final.json). Depois disso, o modelo não muda.

**Modelo final:** ResNet18 pré-treinada no ImageNet, com as fases A + B (só a cabeça por 10 épocas; depois `layer4` + cabeça por 20 épocas, com lr de 1e-4 no `layer4` e de 1e-3 na cabeça) e com augmentation, treinada com todo o desenvolvimento (558 imagens). Os pesos estão no Drive, em `pesos/modelo_final.pt`.

**Por que ela:** pelo critério definido antes dos resultados, fica o maior F1-macro médio, a menos que um modelo mais simples esteja a menos de um desvio entre folds. A ResNet18 ficou 0,190 acima da CNN própria e 0,242 acima da regressão logística, bem mais que o desvio entre folds (0,072 e 0,080).

| | Validação cruzada (558 imagens) | Teste (140 imagens, 23 bonecas) |
|---|:---:|:---:|
| **F1-macro** | 0,800 ± 0,072 | **0,826** (IC 95% por bonecas: 0,737 a 0,924) |
| Acurácia | 0,815 | 0,821 (IC 95%: 0,740 a 0,921) |

| Profissão | Precisão | Recall | F1 no teste | F1 na validação | Bonecas no teste |
|---|:---:|:---:|:---:|:---:|:---:|
| 🩺 Médica | 0,806 | 0,758 | 0,781 | 0,762 | 5 |
| 🩰 Bailarina | 1,000 | 0,800 | 0,889 | 0,914 | 7 |
| 📚 Professora | 0,706 | 0,857 | 0,774 | 0,837 | 3 |
| 👩‍🍳 Chef | 1,000 | 0,769 | 0,870 | 0,787 | 6 |
| 🚀 Astronauta | 0,710 | 0,957 | 0,815 | 0,701 | 2 |

<div align="center">

<img src="docs/figuras/matriz_teste.png" width="85%" alt="matriz de confusão do teste, absoluta e normalizada por linha"/>

<img src="docs/figuras/validacao_vs_teste.png" width="75%" alt="F1 por profissão na validação e no teste"/>

</div>

### 🔍 O que o teste mostrou

- ✅ **A validação não estava otimista.** O F1-macro do teste (0,826) está dentro do que a validação previa, e o intervalo de 95% sorteando bonecas contém a média da validação.
- 🎯 **Bailarina e chef têm precisão de 1,000:** o modelo nunca chama outra profissão de bailarina ou de chef. Os erros vão para professora e astronauta (precisão de cerca de 0,71), como já acontecia na validação.
- 🧸 **Os erros se concentram em poucas bonecas.** Dos 25 erros, 17 vêm de três bonecas: uma médica com bebês (7 de 15 fotos, todas previstas como professora), uma bailarina de coleção do Lago dos Cisnes (6 de 15, todas como astronauta) e uma chef de padaria (4 de 15).
- 📦 **A caixa não funciona como atalho:** o modelo vai pior com a boneca na caixa (F1-macro de 0,754) do que fora dela (0,936). Parte dessa diferença vem de poucas bonecas difíceis com muitas fotos na caixa, como mostra a análise de erros. Com cenário, o F1-macro cai para 0,747, contra 0,850 com fundo limpo.
- ⚠️ **Limitação:** com só 2 astronautas e 3 professoras no teste, o F1 de cada profissão depende de poucas bonecas, e o intervalo de confiança é largo.

### 🧪 Ambiente do teste

Google Colab com GPU Tesla T4, Python 3.13, CUDA 13.0, PyTorch 2.14.1, torchvision 0.29.1. As versões das bibliotecas estão no [`requirements.txt`](requirements.txt).

---

## 🔬 Análise de erros e pergunta de pesquisa

Tudo nesta seção usa o modelo final **sem mudar nenhum peso**, sobre as 140 imagens do teste (o plano permite usar o teste para análise). O notebook `08_analise_erros` confere que o modelo é o mesmo testado na Etapa 7 e que as previsões são idênticas às oficiais.

### 🧸 Onde o modelo erra

Dos 25 erros, **17 vêm de três bonecas**, quase sempre na caixa:

| Confusão | Hipótese |
|---|---|
| médica → professora (8) | kit de médica com bebês na caixa: as crianças e o berço lembram a professora com alunos mirins |
| bailarina → astronauta (6) | bailarina do Lago dos Cisnes: tutu branco numa caixa azul-escura com lua e estrelas, parecido com o traje no espaço |
| chef → médica (4) | blusa rosa parecida com o pijama cirúrgico rosa; touca ou utensílio pequeno ou ausente |
| chef → professora (2) | caixa cheia de objetos coloridos, parecida com a da sala de aula |
| professora → astronauta (3) | vestido escuro estampado na caixa (o modelo ignora a lousa) |
| astronauta → médica (1) | kit com uma segunda boneca de jaleco branco (quase empate) |
| professora → médica (1) | professora sem sala de aula, só de blusa rosa |

### 🩺 Oclusão do acessório

O acessório principal foi coberto com um retângulo cinza em 48 imagens acertadas (de 8 a 10 por profissão). Como **controle**, um retângulo do mesmo tamanho cobre outro pedaço da boneca. A tabela mostra quanto a confiança na classe certa cai em cada caso.

| Profissão | Acessório coberto | Queda ao cobrir o acessório | Queda no controle | Mudaram de classe |
|---|---|:---:|:---:|:---:|
| 🩺 Médica | estetoscópio | **0,334** | 0,002 | 3 de 10 |
| 🚀 Astronauta | capacete | **0,293** | 0,015 | 2 de 10 |
| 📚 Professora | lousa ou globo | **0,217** | 0,063 | 2 de 10 |
| 👩‍🍳 Chef | touca ou utensílio | 0,092 | −0,003 | 2 de 10 |
| 🩰 Bailarina | sapatilhas | 0,007 | 0,023 | 0 de 8 |

Com todas as profissões juntas, a queda ao cobrir o acessório (0,196) é muito maior que a do controle (0,020): Wilcoxon pareado, p < 0,0001.

### 🎨 Sem cor e com a imagem alterada

<div align="center">
<img src="docs/figuras/teste_tons_de_cinza.png" width="85%" alt="F1 por profissão com a imagem colorida e em tons de cinza"/>
</div>

- **Tons de cinza:** o F1-macro cai de 0,826 para 0,544. Médica, chef e bailarina perdem cerca de 0,1, porque a forma do jaleco, da touca e do tutu ainda funciona. A **professora cai para 0**: sem cor, quase todas viram astronauta. Como o modelo nunca viu imagens cinza no treino, parte da queda vem só disso, e o que vale é comparar as profissões entre si.
- **Caixa:** comparando **a mesma boneca** (13 bonecas com fotos com e sem caixa), a acurácia é de 0,736 com caixa e 0,906 sem. Mas em 5 bonecas o modelo foi melhor sem caixa, em 2 pior e em 6 igual (teste de sinal, p ≈ 0,45), e a diferença vem quase toda de duas bonecas (a médica com bebês e a bailarina do Lago dos Cisnes): sem elas, fica 0,875 com caixa contra 0,894 sem. A caixa **não é um atalho**; há indícios de que ela atrapalha em alguns produtos, mas o efeito geral não é estatisticamente significativo.
- **Robustez:** o modelo aguenta bem mudanças de brilho entre 0,5 e 1,0, mas é sensível a desfoque (raio 1 já tira 0,09 do F1) e a ruído forte.

<div align="center">
<img src="docs/figuras/robustez.png" width="85%" alt="F1-macro com ruído, desfoque e brilho"/>
</div>

### 💡 Resposta: acessório ou cor e forma da roupa?

**Depende da profissão.**

- 🩰 **Bailarina: pela roupa.** Cobrir as sapatilhas não muda nada, o Grad-CAM cai no tutu, e ela tem o maior F1 sem cor (0,776).
- 🩺🚀 **Médica e astronauta: pelos acessórios.** Sem o estetoscópio ou o capacete, a confiança cai cerca de 0,3, contra quase nada no controle. Isso confirma a hipótese de que o trio de roupa branca se separa pelos acessórios.
- 👩‍🍳 **Chef:** a touca e os utensílios pesam, mas menos, e o cenário da cozinha também conta.
- 📚 **Professora: pelo cenário e pela cor.** A lousa e o globo pesam, ela some sem cor e erra quando aparece sem sala de aula.

As figuras com fotos das bonecas (galeria de erros, Grad-CAM, exemplos de oclusão) ficam no notebook e no Drive, porque as imagens são de terceiros. O artigo mostra só alguns exemplos, com a fonte indicada.

---

## 📄 Artigo

O artigo final está em [`docs/artigo/Artigo_Profissoes_Barbie.pdf`](docs/artigo/Artigo_Profissoes_Barbie.pdf). Ele tem 10 páginas e segue o modelo de artigos da SBC, com citações e referências nas normas da ABNT (NBR 10520:2023 e NBR 6023:2018).

| Seção | O que tem |
|---|---|
| Resumo e Abstract | problema, abordagem, resultado principal e conclusão, com palavras-chave |
| 1 Introdução | o problema, por que é difícil para a Visão Computacional, objetivo, contribuições e trabalhos relacionados |
| 2 Métodos | dataset, divisão por boneca, pré-processamento, os três modelos, métricas e a escolha do modelo final |
| 3 Resultados | desempenho no teste, matriz de confusão, curvas de treino e galeria de erros com Grad-CAM |
| 4 Discussão e conclusão | resposta à pergunta de pesquisa, efeito da caixa, limitações e trabalhos futuros |

---

## 📷 Site e câmera ao vivo

🌐 **[gabrielmarcone.github.io/multi-look-perceptron](https://gabrielmarcone.github.io/multi-look-perceptron/)**

O site resume o projeto e traz uma demonstração ao vivo. O modelo final, a mesma ResNet18 que foi para o teste, roda **dentro do navegador**, sem servidor, e a foto não sai do computador ou do celular.

| Botão | O que faz |
|---|---|
| **Ligar câmera** | liga a câmera; a boneca deve ficar dentro da moldura |
| **Congelar** | para a imagem, para ler o resultado com calma |
| **Trocar câmera** | alterna entre a câmera da frente e a de trás (no celular) |
| **Enviar foto** | classifica uma foto salva no aparelho |
| **Mostrar onde o modelo olha** | pinta por cima da imagem o mapa de onde a rede olhou para a profissão vencedora |

**Como funciona**

- O notebook `09_exportar_modelo` confere pelo sha256 que os pesos são os mesmos avaliados no teste e exporta o modelo para ONNX (`docs/modelo/modelo_final.onnx`). No navegador, quem roda o modelo é o ONNX Runtime Web.
- A imagem passa pelo mesmo preparo da avaliação: o maior lado vai para 256 pixels, a foto é completada até um quadrado com a cor da borda e depois reduzida para 224×224.
- Com a câmera ligada, a página classifica a imagem até quatro vezes por segundo e suaviza as barras com uma média móvel, para elas não tremerem.
- Abaixo de 55% de confiança, a página mostra **"Não tenho certeza"** em vez de chutar uma profissão.
- O mapa de onde o modelo olha é um mapa de ativação (CAM) de 7×7. Como a ResNet18 termina em média global e camada linear, ele sai direto dos pesos da camada final, sem calcular gradientes.

> ⚠️ O modelo aprendeu com fotos de lojas e de colecionadores. Uma boneca na mão, com a luz de casa, é um tipo de foto que ele nunca viu, então pode errar mais ou ficar sem certeza. Para ajudar, enquadre a boneca inteira, de frente, com os acessórios à mostra e, se der, num fundo liso.

---

## 📚 Conteúdos de TASI no projeto

| Tema | Conteúdo | Onde aparece |
|---|---|---|
| **Processamento de imagens** | espaços de cor (RGB → HSV, cinza) | padronização, segmentação, features |
| | histogramas | histograma HSV, LBP, limiar de Otsu |
| | limiarização (Otsu) | segmentação boneca/fundo |
| | morfologia matemática (abertura, fechamento, preenchimento) | limpeza da máscara |
| | componentes conectados | escolha das partes da boneca |
| | filtragem e reamostragem (gaussiano, LANCZOS) | redução de tamanho, augmentation |
| | transformações geométricas (rotação, recorte, espelhamento) | augmentation |
| **Features e classificação** | descritores clássicos: HOG, LBP, histograma de cor | Etapa 4 |
| | padronização z-score | pipeline do modelo linear |
| | regressão logística, SVM linear, k-NN | Etapa 4 |
| | validação cruzada, F1-macro, matriz de confusão | Etapas 2 a 5 |
| **Redes neurais** | MLP, forward, backpropagation, entropia cruzada | Etapa 5 |
| | convolução, pooling, BatchNorm, Dropout, GlobalAvgPool | CNN própria |
| | otimizadores (AdamW), taxa de aprendizado, regularização | treino das redes |
| | overfitting, curvas de treino × validação | análise da CNN |
| | data augmentation | Etapa 3 |
| | transfer learning e fine-tuning | Etapa 6 |
| | interpretabilidade (Grad-CAM, oclusão) | Etapa 8 |

---

## 🛠️ Tecnologias

<div align="center">

![Python](https://img.shields.io/badge/Python-ff69b4?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ff69b4?style=flat-square&logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-ff69b4?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ff69b4?style=flat-square&logo=scikitlearn&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-ff69b4?style=flat-square&logo=python&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-ff69b4?style=flat-square&logo=scipy&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-ff69b4?style=flat-square&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-ff69b4?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-ff69b4?style=flat-square&logo=python&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-ff69b4?style=flat-square&logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-ff69b4?style=flat-square&logo=googlecolab&logoColor=white)
![Google Drive](https://img.shields.io/badge/Google%20Drive-ff69b4?style=flat-square&logo=googledrive&logoColor=white)
![Git](https://img.shields.io/badge/Git-ff69b4?style=flat-square&logo=git&logoColor=white)

</div>

| Para quê | Biblioteca |
|---|---|
| Redes neurais, DataLoader e augmentation | `torch`, `torchvision` |
| Modelos clássicos, validação cruzada e métricas | `scikit-learn` (versão fixa 1.9.1) |
| HOG, LBP, Otsu, morfologia | `scikit-image`, `scipy` |
| Imagens | `Pillow`, `numpy` |
| Tabelas e gráficos | `pandas`, `matplotlib` |
| Coleta e remoção de repetidas | `ddgs`, `imagehash` |
| GPU e armazenamento | Google Colab (GPU T4) e Google Drive |

---

## 🚀 Como rodar

1. No Google Drive, abra **Compartilhados comigo**, clique com o botão direito em `barbie-profissoes` e escolha **Organizar > Adicionar atalho > Meu Drive**.
2. Abra os notebooks no Colab a partir do GitHub, ative a **GPU T4** (Ambiente de execução > Alterar o tipo de ambiente de execução) e rode cada um do começo ao fim.

| Notebook | O que faz | Precisa rodar de novo? | Tempo aproximado |
|---|---|---|---|
| `00_setup` | confere o Drive e o ambiente | não | 1 min |
| `01_coleta` | coleta original das imagens | ❌ **não rodar** (refaria a coleta e apagaria a curadoria) | - |
| `01b_agrupamento` | aplica a anotação do `bonecas.csv` e gera o `metadata.csv` | só se o `bonecas.csv` mudar | 5 min |
| `02_divisao` | gera o `splits.csv` (congelado) | não | 3 min |
| `03_preprocessamento` | gera as versões A e B (`preprocessadas.npz`) | só se o `preprocess.py` mudar | 5 min |
| `04_modelo_linear_features` | features + modelo linear | - | 15 min |
| `05_cnn_propria` | CNN própria (retoma de onde parou) | - | 1h15 (GPU) |
| `06_transfer_learning` | ResNet18: fases A e B (retoma de onde parou) | - | 35 min (GPU) |
| `07_selecao_e_teste_final` | tabela de candidatos, escolha do modelo final e o teste | pode rodar de novo: o teste **não** é refeito (usa as previsões salvas) | 3 min |
| `08_analise_erros` | galeria de erros, Grad-CAM, oclusão, tons de cinza, caixa e robustez | rodar de novo depois de preencher o `data/oclusao_acessorios.csv` | 5 min (GPU) |

---

## 🔒 Cuidados para um resultado honesto

- 🧊 **Divisão congelada antes de qualquer treino.** O `splits.csv` não muda mais, e o **teste é aberto uma única vez**, na Etapa 7.
- 👯 **Divisão por boneca, e não por foto.** Fotos do mesmo produto ficam sempre do mesmo lado, e isso é conferido também por código de produto e por pHash.
- 🧪 **Sem vazamento.** A normalização usa valores fixos do ImageNet, a segmentação é calculada imagem por imagem, e o z-score do modelo linear e os pesos por classe são ajustados só no treino de cada fold.
- 🎲 **Reprodutível.** A seed é fixa e fixada dentro do treino, as versões das bibliotecas ficam registradas, e dois treinos iguais dão resultados idênticos (conferido nos notebooks).
- 📏 **Comparação justa entre abordagens.** Todas usam os mesmos 5 folds, a mesma métrica (F1-macro) e uma regra de escolha definida antes de ver os resultados. Na CNN, a métrica é a da última época, sem escolher a melhor época na validação.
- 🔐 **Escolha registrada antes do teste.** O notebook 07 grava o modelo escolhido e o sha256 dos pesos antes de abrir o teste, e o teste roda uma única vez: rodar o notebook de novo usa as previsões salvas, sem passar o teste pelo modelo outra vez.
- 📝 **Mudanças de método registradas.** A troca do early stopping pela taxa de aprendizado em cosseno está documentada no notebook 05, com o motivo.

---

## 📎 Avisos

- Projeto **acadêmico**, sem fins comerciais.
- *Barbie* é marca registrada da Mattel, Inc. Este projeto não tem relação com a Mattel.
- As imagens foram coletadas de páginas públicas da web e servem só para o estudo. O conjunto de imagens **não é distribuído** neste repositório; o artigo mostra apenas alguns exemplos, com a fonte indicada.

<div align="center">

<br/>

💖 *Feito com muito rosa pela turma de TASI 2026.2* 💖

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:e0218a,50:ff69b4,100:ffb6d9&height=110&section=footer" width="100%" alt=""/>

</div>
