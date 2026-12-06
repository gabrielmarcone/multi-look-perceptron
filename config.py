# configurações usadas em todos os notebooks

# profissões que o modelo vai classificar (a posição na lista vira o rótulo: medica = 0, bailarina = 1...)
classes = ["medica", "bailarina", "professora", "chef", "astronauta"]

# máximo de imagens da mesma boneca, para nenhuma dominar a classe
# (começou em 8; subimos para 15 porque há poucos produtos distintos por profissão)
max_por_boneca = 15

# número fixo para a aleatoriedade, assim os resultados se repetem
seed = 42

# tamanho das imagens que entram nas redes
img_size = 224

# pasta do google drive onde ficam as imagens e os pesos
pasta_drive = "/content/drive/MyDrive/barbie-profissoes"
pasta_dados = pasta_drive + "/data"
pasta_pesos = pasta_drive + "/pesos"
pasta_resultados = pasta_drive + "/resultados"   # tabelas de validação, previsões e curvas
pasta_figuras = pasta_resultados + "/figuras"     # figuras do artigo

# imagens já padronizadas e segmentadas pelo notebook 03 (versões A e B em 256x256)
arquivo_preprocessadas = pasta_dados + "/preprocessadas.npz"
