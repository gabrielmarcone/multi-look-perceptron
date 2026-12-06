# arquiteturas das redes neurais: CNN própria (etapa 5) e ResNet18 com transfer learning (etapa 6)
#
# CNN própria
# extrator convolucional: blocos Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2. a cada bloco o número
# de filtros dobra (32 -> 64 -> 128 -> 256) e a imagem cai pela metade (224 -> 112 -> 56 -> 28 -> 14).
# cabeça de classificação (MLP): GlobalAvgPool -> Dropout -> Linear, com uma saída (logit) por profissão.
#
# ResNet18
# a ResNet18 do torchvision, pré-treinada no ImageNet, com a última camada (1000 classes) trocada por
# Linear(512, 5). a classe ResNet18Transfer controla quais partes da rede aprendem (fase A e fase B).
#
# as duas redes devolvem logits, sem softmax: a CrossEntropyLoss aplica o softmax por dentro.

import torch
from torch import nn
from torchvision import models

import config


def bloco_conv(canais_entrada, canais_saida):
    # um bloco: convolução 3x3 -> batchnorm -> relu -> maxpool 2x2 (a imagem cai pela metade).
    # sem bias na convolução porque o batchnorm já tem um deslocamento próprio
    return nn.Sequential(
        nn.Conv2d(canais_entrada, canais_saida, kernel_size=3, padding=1, bias=False),  # padding=1 mantém o tamanho
        nn.BatchNorm2d(canais_saida),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNNPropria(nn.Module):
    def __init__(self, n_blocos=4, n_classes=len(config.classes), dropout=0.5):
        super().__init__()
        # canais de cada bloco: 3 (RGB) -> 32 -> 64 -> 128 -> 256 (com 3 blocos, para em 128)
        canais = [3, 32, 64, 128, 256][: n_blocos + 1]

        # 1. extrator: os blocos convolucionais em sequência
        self.extrator = nn.Sequential(*[bloco_conv(canais[i], canais[i + 1]) for i in range(n_blocos)])

        # 2. média de cada mapa de features: (lote, C, 14, 14) -> (lote, C, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # 3. cabeça MLP: achata para (lote, C), dropout e camada linear com uma saída por classe
        self.classificador = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(canais[-1], n_classes),
        )

    def forward(self, x):
        # x: (lote, 3, 224, 224) -> logits: (lote, 5)
        x = self.extrator(x)
        x = self.pool(x)
        return self.classificador(x)


class ResNet18Transfer(nn.Module):
    # ResNet18 pré-treinada no ImageNet com uma cabeça nova de 5 saídas.
    #
    # partes da ResNet18 (nomes do torchvision):
    #   conv1, bn1, relu, maxpool  -> entrada: conv 7x7 e redução (224 -> 56)
    #   layer1 a layer4            -> 4 estágios com 2 blocos residuais cada (64, 128, 256 e 512 filtros)
    #   avgpool                    -> GlobalAvgPool: um vetor de 512 números por imagem
    #   fc                         -> a cabeça. no ImageNet era Linear(512, 1000); aqui vira Linear(512, 5)
    #
    # a rede começa com tudo congelado menos a cabeça (fase A). descongelar("layer4") libera o último
    # estágio para o fine-tuning (fase B).
    def __init__(self, n_classes=len(config.classes), pretreinada=True):
        super().__init__()
        # pretreinada=False só serve para testar o código sem baixar os pesos do ImageNet
        pesos = models.ResNet18_Weights.IMAGENET1K_V1 if pretreinada else None
        self.rede = models.resnet18(weights=pesos)
        self.rede.fc = nn.Linear(self.rede.fc.in_features, n_classes)   # cabeça nova, com pesos aleatórios
        self.congelar_backbone()

    def forward(self, x):
        # x: (lote, 3, 224, 224) -> logits: (lote, 5)
        return self.rede(x)

    def congelar_backbone(self):
        # só a cabeça (fc) aprende: o resto da rede vira um extrator de features fixo
        for nome, p in self.rede.named_parameters():
            p.requires_grad = nome.startswith("fc.")

    def descongelar(self, *estagios):
        # libera os estágios pedidos para aprender, por exemplo descongelar("layer4")
        for nome, p in self.rede.named_parameters():
            if nome.split(".")[0] in estagios:
                p.requires_grad = True

    def train(self, mode=True):
        # o modelo.train() normal colocaria todas as batchnorms em modo de treino, e elas passariam a
        # atualizar a média e a variância guardadas com as estatísticas dos nossos lotes, mesmo nas
        # partes congeladas. aqui, a batchnorm de uma parte congelada fica sempre em modo de avaliação:
        # congelada quer dizer exatamente igual ao que veio do ImageNet
        super().train(mode)
        if mode:
            for modulo in self.rede.modules():
                if isinstance(modulo, nn.BatchNorm2d) and not modulo.weight.requires_grad:
                    modulo.eval()
        return self

    def grupos_otimizador(self, lr_cabeca, lr_backbone=None):
        # parâmetros que aprendem, separados em dois grupos com taxas de aprendizado diferentes:
        # a cabeça (nova, pesos aleatórios) aprende mais rápido; o backbone (já treinado) bem mais devagar,
        # para não estragar o que veio do ImageNet. a cabeça vem primeiro, então a taxa mostrada nas
        # curvas do treino é a dela
        cabeca = [p for nome, p in self.rede.named_parameters() if nome.startswith("fc.")]
        backbone = [p for nome, p in self.rede.named_parameters() if p.requires_grad and not nome.startswith("fc.")]
        grupos = [{"params": cabeca, "lr": lr_cabeca}]
        if backbone:
            assert lr_backbone is not None, "tem parte do backbone descongelada: informe lr_backbone"
            grupos.append({"params": backbone, "lr": lr_backbone})
        return grupos


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


def contar_treinaveis(modelo):
    # só os parâmetros que o otimizador vai mudar (requires_grad = True)
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def carregar_rede(caminho, device="cpu"):
    # abre um arquivo salvo pelos notebooks 05 ou 06 (cnn_propria.pt ou resnet18.pt) e devolve a rede
    # pronta para prever, em modo de avaliação, e o pacote com a configuração e a receita.
    # a ResNet18 é montada sem baixar os pesos do ImageNet, porque todos os pesos vêm do arquivo
    pacote = torch.load(caminho, map_location=device)
    cfg = pacote["config"]
    if "n_blocos" in cfg:
        modelo = CNNPropria(n_blocos=cfg["n_blocos"])
    else:
        modelo = ResNet18Transfer(pretreinada=False)
    modelo.load_state_dict(pacote["estado"])
    return modelo.to(device).eval(), pacote
