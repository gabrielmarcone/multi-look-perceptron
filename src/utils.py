import hashlib
import random
import numpy as np
import torch


def fixar_seed(seed):
    # fixa a aleatoriedade do python, do numpy e do pytorch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # faz a gpu dar sempre o mesmo resultado (fica um pouco mais lenta)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pegar_device():
    # usa a gpu se estiver disponível, senão usa a cpu
    if torch.cuda.is_available():
        print("usando gpu:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    print("sem gpu! ative em: ambiente de execução > alterar o tipo > t4 gpu")
    return torch.device("cpu")


def hash_arquivo(caminho):
    # impressão digital (sha256) de um arquivo: muda se qualquer byte do arquivo mudar.
    # serve para provar que o modelo testado é o mesmo que foi escolhido
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for pedaco in iter(lambda: f.read(1 << 20), b""):
            h.update(pedaco)
    return h.hexdigest()
