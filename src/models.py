# arquitetura da CNN própria (etapa 5)
#
# extrator convolucional: blocos Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2. a cada bloco o número
# de filtros dobra (32 -> 64 -> 128 -> 256) e a imagem cai pela metade (224 -> 112 -> 56 -> 28 -> 14).
# cabeça de classificação (MLP): GlobalAvgPool -> Dropout -> Linear, com uma saída (logit) por profissão.
# a rede devolve logits, sem softmax: a CrossEntropyLoss aplica o softmax por dentro.

from torch import nn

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


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())
