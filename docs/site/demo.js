// demonstração ao vivo: câmera (ou foto enviada) -> mesmo pré-processamento do treino -> modelo onnx -> resultado
//
// o modelo é a resnet18 final exportada pelo notebook 09. ele recebe uma imagem 224x224 com valores
// de 0 a 1 (a normalização do imagenet está dentro do modelo) e devolve:
//   probabilidades: as 5 profissões, na ordem de config.classes
//   mapas: um mapa 7x7 por profissão, que mostra onde a rede olhou (cam)

(function () {
  const CAMINHO_MODELO = "modelo/modelo_final.onnx";
  const CAMINHO_INFO = "modelo/modelo_info.json";

  const TAMANHO = 224;          // entrada da rede
  const TAMANHO_BASE = 256;     // quadrado intermediário, igual ao pp.TAM_BASE do treino
  const LIMIAR_CERTEZA = 0.55;  // abaixo disso a página avisa que não tem certeza
  const INTERVALO_MS = 250;     // tempo mínimo entre duas classificações da câmera
  const SUAVIZACAO = 0.4;       // peso da previsão nova na média móvel (deixa as barras menos tremidas)
  const MOLDURA = 0.74;         // lado da moldura em fração da altura da tela

  // nome de cada profissão e a foto de exemplo que aparece no resultado (a ordem vem do modelo_info.json)
  const ROTULOS = {
    medica: { nome: "Médica", foto: "img/medica.jpg" },
    bailarina: { nome: "Bailarina", foto: "img/bailarina.jpg" },
    professora: { nome: "Professora", foto: "img/professora.jpg" },
    chef: { nome: "Chef", foto: "img/chef.jpg" },
    astronauta: { nome: "Astronauta", foto: "img/astronauta.jpg" },
  };

  // elementos da página
  const tela = document.getElementById("tela");
  const ctx = tela.getContext("2d");
  const avisoPalco = document.getElementById("avisoPalco");
  const botaoCamera = document.getElementById("botaoCamera");
  const botaoCongelar = document.getElementById("botaoCongelar");
  const botaoTrocar = document.getElementById("botaoTrocar");
  const arquivoFoto = document.getElementById("arquivoFoto");
  const chaveMapa = document.getElementById("chaveMapa");
  const painel = document.getElementById("painelResultado");
  const fotoVencedora = document.getElementById("fotoVencedora");
  const imgVencedora = fotoVencedora.querySelector("img");
  const nomeVencedora = document.getElementById("nomeVencedora");
  const confiancaVencedora = document.getElementById("confiancaVencedora");
  const areaBarras = document.getElementById("barras");
  const status = document.getElementById("status");
  const polaroides = document.getElementById("polaroides");

  // estado da demonstração
  let sessao = null;              // fica true quando o modelo está pronto (no worker ou aqui mesmo)
  let worker = null;              // thread separada que roda o modelo, para a tela não travar
  let sessaoLocal = null;         // plano b: modelo rodando aqui mesmo, se o worker não funcionar
  const pendentes = new Map();    // classificações esperando resposta do worker
  let proximoId = 1;
  let classes = Object.keys(ROTULOS);
  let video = null;
  let stream = null;
  let frente = true;              // câmera da frente (espelhada na tela) ou de trás
  let fonte = null;               // "camera", "foto" ou null
  let foto = null;                // imagem enviada
  let congelado = false;
  let ocupado = false;            // uma classificação em andamento
  let ultimaClassificacao = 0;
  let suavizadas = null;          // probabilidades com média móvel
  let ultimoMapa = null;          // mapa 7x7 da profissão vencedora
  let ultimaEntrada = null;       // quadrado 256 da última classificação (para a polaroide)

  // ---------------------------------------------------------------- barras de probabilidade

  function montarBarras() {
    areaBarras.innerHTML = "";
    for (const c of classes) {
      const r = ROTULOS[c] || { nome: c, foto: "" };
      const linha = document.createElement("div");
      linha.className = "barra-prob";
      linha.dataset.classe = c;
      linha.innerHTML = `<span>${r.nome}</span><div class="trilho"><div class="preenchimento"></div></div><span class="valor">0%</span>`;
      areaBarras.appendChild(linha);
    }
  }

  function mostrarResultado(probs) {
    // descobre a vencedora e atualiza as barras e o cartão de resultado
    let melhor = 0;
    probs.forEach((p, i) => { if (p > probs[melhor]) melhor = i; });
    const classe = classes[melhor];
    const r = ROTULOS[classe];
    const certeza = probs[melhor];

    areaBarras.querySelectorAll(".barra-prob").forEach((linha, i) => {
      // o css desenha a barra cheia e encolhe com scaleX (anima sem recalcular a página)
      linha.querySelector(".preenchimento").style.transform = `scaleX(${Math.max(0, Math.min(1, probs[i]))})`;
      linha.querySelector(".valor").textContent = Math.round(probs[i] * 100) + "%";
      linha.classList.toggle("vence", i === melhor && certeza >= LIMIAR_CERTEZA);
    });

    if (certeza < LIMIAR_CERTEZA) {
      painel.classList.add("incerto");
      mostrarFotoVencedora(null);
      nomeVencedora.textContent = "Não tenho certeza";
      confiancaVencedora.textContent = `talvez ${r.nome.toLowerCase()} (${Math.round(certeza * 100)}%). Aproxime a boneca ou melhore a luz.`;
    } else {
      painel.classList.remove("incerto");
      mostrarFotoVencedora(classe);
      nomeVencedora.textContent = r.nome;
      confiancaVencedora.textContent = `${Math.round(certeza * 100)}% de confiança`;
    }
  }

  function mostrarFotoVencedora(classe) {
    // mostra a foto de exemplo da profissão ao lado do nome; sem classe (ou sem foto), um quadro com "?"
    const caminho = classe && ROTULOS[classe] ? ROTULOS[classe].foto : "";
    if (!caminho) { fotoVencedora.classList.add("vazia"); return; }
    if (!imgVencedora.src.endsWith(caminho)) {
      imgVencedora.onload = () => fotoVencedora.classList.remove("vazia");
      imgVencedora.onerror = () => fotoVencedora.classList.add("vazia");
      imgVencedora.src = caminho;
      imgVencedora.alt = "Exemplo de boneca " + ROTULOS[classe].nome.toLowerCase();
    } else if (imgVencedora.naturalWidth > 0) {
      fotoVencedora.classList.remove("vazia");
    }
  }

  // ---------------------------------------------------------------- pré-processamento (igual ao treino)

  function corDaBorda(dados, largura, altura) {
    // mediana de cada canal numa moldura de 3% em volta da imagem (pp.cor_da_borda)
    const b = Math.max(1, Math.round(0.03 * Math.min(largura, altura)));
    const canais = [[], [], []];
    for (let y = 0; y < altura; y++) {
      for (let x = 0; x < largura; x++) {
        if (x >= b && x < largura - b && y >= b && y < altura - b) continue;
        const i = (y * largura + x) * 4;
        canais[0].push(dados[i]); canais[1].push(dados[i + 1]); canais[2].push(dados[i + 2]);
      }
    }
    return canais.map((v) => {
      v.sort((a, b) => a - b);
      const meio = v.length >> 1;
      return v.length % 2 ? v[meio] : Math.round((v[meio - 1] + v[meio]) / 2);
    });
  }

  function prepararEntrada(origem, sx, sy, sw, sh) {
    // 1. reduz a região mantendo a proporção, com o maior lado = 256 (pp.reduzir)
    const escala = TAMANHO_BASE / Math.max(sw, sh);
    const w = Math.max(1, Math.round(sw * escala));
    const h = Math.max(1, Math.round(sh * escala));
    const reduzida = document.createElement("canvas");
    reduzida.width = w; reduzida.height = h;
    const cr = reduzida.getContext("2d", { willReadFrequently: true });
    cr.imageSmoothingQuality = "high";
    cr.drawImage(origem, sx, sy, sw, sh, 0, 0, w, h);

    // 2. completa até virar um quadrado 256x256 com a cor do fundo (pp.quadrado);
    //    o recorte da câmera já é quadrado, então nele esse passo é pulado
    const base = document.createElement("canvas");
    base.width = base.height = TAMANHO_BASE;
    const cb = base.getContext("2d");
    if (w !== h) {
      const [r, g, b] = corDaBorda(cr.getImageData(0, 0, w, h).data, w, h);
      cb.fillStyle = `rgb(${r},${g},${b})`;
      cb.fillRect(0, 0, TAMANHO_BASE, TAMANHO_BASE);
    }
    cb.drawImage(reduzida, Math.floor((TAMANHO_BASE - w) / 2), Math.floor((TAMANHO_BASE - h) / 2));

    // 3. reduz para 224x224 (transform_avaliacao) e passa para o formato da rede: canais, linhas, colunas, de 0 a 1
    const entrada = document.createElement("canvas");
    entrada.width = entrada.height = TAMANHO;
    const ce = entrada.getContext("2d", { willReadFrequently: true });
    ce.imageSmoothingQuality = "high";
    ce.drawImage(base, 0, 0, TAMANHO, TAMANHO);
    const px = ce.getImageData(0, 0, TAMANHO, TAMANHO).data;
    const n = TAMANHO * TAMANHO;
    const tensor = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      tensor[i] = px[i * 4] / 255;
      tensor[n + i] = px[i * 4 + 1] / 255;
      tensor[2 * n + i] = px[i * 4 + 2] / 255;
    }
    return { tensor, base };
  }

  function rodarNoWorker(tensor) {
    // manda a imagem para o worker e espera a resposta (o tensor é transferido, sem cópia)
    return new Promise((resolver, rejeitar) => {
      const id = proximoId++;
      pendentes.set(id, { resolver, rejeitar });
      worker.postMessage({ tipo: "classificar", id, tensor, tamanho: TAMANHO }, [tensor.buffer]);
    });
  }

  async function classificar(origem, sx, sy, sw, sh) {
    const { tensor, base } = prepararEntrada(origem, sx, sy, sw, sh);
    let probs, mapas;
    if (worker) {
      ({ probs, mapas } = await rodarNoWorker(tensor));
    } else {
      const saida = await sessaoLocal.run({ imagem: new ort.Tensor("float32", tensor, [1, 3, TAMANHO, TAMANHO]) });
      probs = saida.probabilidades.data;
      mapas = saida.mapas.data;
    }
    ultimaEntrada = base;
    return { probs: Array.from(probs), mapas };   // mapas: 5 x 7 x 7, em sequência
  }

  function mapaDaClasse(mapas, indice) {
    // pega o mapa 7x7 da profissão escolhida, zera os valores negativos e escala de 0 a 1
    const lado = Math.round(Math.sqrt(mapas.length / classes.length));
    const inicio = indice * lado * lado;
    const valores = Array.from(mapas.slice(inicio, inicio + lado * lado), (v) => Math.max(0, v));
    const maximo = Math.max(...valores, 1e-6);
    return { lado, valores: valores.map((v) => v / maximo) };
  }

  // ---------------------------------------------------------------- desenho na tela

  function regiaoMoldura() {
    // quadrado centralizado onde a boneca deve ficar (em coordenadas da tela)
    const lado = Math.round(tela.height * MOLDURA);
    return { x: Math.round((tela.width - lado) / 2), y: Math.round((tela.height - lado) / 2), lado };
  }

  function desenharMapa(c, x, y, largura, altura) {
    // pinta o mapa 7x7 por cima da imagem: transparente onde a rede não olhou, rosa e amarelo onde olhou
    if (!ultimoMapa || !chaveMapa.checked) return;
    const { lado, valores } = ultimoMapa;
    const pequeno = document.createElement("canvas");
    pequeno.width = pequeno.height = lado;
    const cp = pequeno.getContext("2d");
    const img = cp.createImageData(lado, lado);
    valores.forEach((v, i) => {
      // de rosa claro (fraco) a rosa-choque e depois amarelo (forte)
      const r = 255;
      const g = v < 0.6 ? Math.round(150 - 120 * (v / 0.6)) : Math.round(30 + 200 * ((v - 0.6) / 0.4));
      const b = v < 0.6 ? Math.round(200 - 60 * (v / 0.6)) : Math.round(140 - 100 * ((v - 0.6) / 0.4));
      img.data.set([r, g, b, Math.round(Math.pow(v, 1.4) * 190)], i * 4);
    });
    cp.putImageData(img, 0, 0);
    c.save();
    c.imageSmoothingEnabled = true;
    c.imageSmoothingQuality = "high";
    c.drawImage(pequeno, x, y, largura, altura);
    c.restore();
  }

  function desenharMoldura() {
    // moldura tracejada rosa com cantinhos e a dica embaixo (desenhada sem espelhar, para o texto ficar legível)
    const { x, y, lado } = regiaoMoldura();
    ctx.save();
    ctx.fillStyle = "rgba(74, 16, 54, 0.28)";
    ctx.beginPath();
    ctx.rect(0, 0, tela.width, tela.height);
    ctx.roundRect(x, y, lado, lado, 28);
    ctx.fill("evenodd");

    ctx.setLineDash([16, 12]);
    ctx.lineWidth = 5;
    ctx.strokeStyle = "#ff8fc6";
    ctx.beginPath();
    ctx.roundRect(x, y, lado, lado, 28);
    ctx.stroke();

    ctx.setLineDash([]);
    ctx.lineWidth = 10;
    ctx.lineCap = "round";
    ctx.strokeStyle = "#e0218a";
    const t = 46;
    for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + lado, y, -1, 1], [x, y + lado, 1, -1], [x + lado, y + lado, -1, -1]]) {
      ctx.beginPath();
      ctx.moveTo(cx + dx * t, cy);
      ctx.lineTo(cx, cy);
      ctx.lineTo(cx, cy + dy * t);
      ctx.stroke();
    }

    ctx.font = "500 30px Fredoka, Nunito, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = "#fff";
    ctx.fillText(congelado ? "Foto congelada" : "Coloque a Barbie aqui", tela.width / 2, y + lado + 44 > tela.height - 8 ? y - 14 : y + lado + 44);
    ctx.restore();
  }

  function desenharLaser(c, x, y, largura, altura, tempo) {
    // laser rosa brilhante que sobe e desce pela região, dando o efeito de "analisando".
    // o brilho é feito só com degradês (sem shadowBlur), que é bem mais leve e não trava
    const PERIODO = 1800;                                   // uma ida e volta em 1,8 s
    const fase = (tempo % PERIODO) / PERIODO;
    const descendo = fase < 0.5;
    const u = descendo ? fase * 2 : (1 - fase) * 2;          // 0 -> 1 na ida, 1 -> 0 na volta
    const suave = 0.5 - 0.5 * Math.cos(Math.PI * u);         // acelera e freia nas pontas
    const linha = y + suave * altura;
    const sentido = descendo ? -1 : 1;                       // o rastro fica para trás do laser

    c.save();
    c.beginPath();
    c.rect(x, y, largura, altura);
    c.clip();

    // rastro: degradê rosa que vai sumindo atrás da linha
    const fim = linha + sentido * 90;
    const rastro = c.createLinearGradient(0, linha, 0, fim);
    rastro.addColorStop(0, "rgba(255, 95, 176, 0.45)");
    rastro.addColorStop(1, "rgba(255, 95, 176, 0)");
    c.fillStyle = rastro;
    c.fillRect(x, Math.min(linha, fim), largura, 90);

    // brilho em volta da linha: rosa transparente -> rosa -> branco no meio -> rosa -> transparente
    const brilho = c.createLinearGradient(0, linha - 16, 0, linha + 16);
    brilho.addColorStop(0, "rgba(255, 60, 160, 0)");
    brilho.addColorStop(0.35, "rgba(255, 60, 160, 0.55)");
    brilho.addColorStop(0.47, "#ff8cc8");
    brilho.addColorStop(0.5, "#ffffff");
    brilho.addColorStop(0.53, "#ff8cc8");
    brilho.addColorStop(0.65, "rgba(255, 60, 160, 0.55)");
    brilho.addColorStop(1, "rgba(255, 60, 160, 0)");
    c.fillStyle = brilho;
    c.fillRect(x, linha - 16, largura, 32);

    // faíscas brancas correndo pela linha
    c.fillStyle = "#fff";
    for (let k = 0; k < 6; k++) {
      const px = x + largura * (0.5 + 0.47 * Math.sin(tempo / (380 + k * 97) + k * 1.7));
      const tam = 5 + 4 * (0.5 + 0.5 * Math.sin(tempo / 120 + k));
      c.beginPath();
      c.moveTo(px, linha - tam);
      c.quadraticCurveTo(px, linha, px + tam, linha);
      c.quadraticCurveTo(px, linha, px, linha + tam);
      c.quadraticCurveTo(px, linha, px - tam, linha);
      c.quadraticCurveTo(px, linha, px, linha - tam);
      c.fill();
    }
    c.restore();
  }

  function desenharCamera(comLaser = true) {
    if (!video || video.readyState < 2) return;

    // 1. encaixe do vídeo na tela, preenchendo tudo (corta as sobras, como object-fit: cover)
    const vw = video.videoWidth, vh = video.videoHeight;
    const escala = Math.max(tela.width / vw, tela.height / vh);
    const dx = (tela.width - vw * escala) / 2, dy = (tela.height - vh * escala) / 2;
    const m = regiaoMoldura();

    // 2. de tempos em tempos, classifica o que está dentro da moldura, recortando direto do vídeo
    //    (a moldura é centralizada, então o recorte é o mesmo com ou sem espelho)
    const agora = performance.now();
    if (sessao && !ocupado && !congelado && agora - ultimaClassificacao > INTERVALO_MS) {
      ocupado = true;
      ultimaClassificacao = agora;
      const sx = (m.x - dx) / escala, sy = (m.y - dy) / escala, lado = m.lado / escala;
      classificar(video, sx, sy, lado, lado).then(({ probs, mapas }) => {
        if (fonte !== "camera" || congelado) return;
        // média móvel: as barras mudam suavemente em vez de tremer a cada quadro
        suavizadas = suavizadas ? suavizadas.map((p, i) => (1 - SUAVIZACAO) * p + SUAVIZACAO * probs[i]) : probs;
        const melhor = suavizadas.indexOf(Math.max(...suavizadas));
        ultimoMapa = mapaDaClasse(mapas, melhor);
        mostrarResultado(suavizadas);
      }).catch((erro) => {
        status.textContent = "Erro ao classificar: " + erro.message;
      }).finally(() => { ocupado = false; });
    }

    // 3. vídeo e mapa de calor na tela, espelhados juntos se for a câmera da frente
    ctx.save();
    if (frente) { ctx.translate(tela.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(video, dx, dy, vw * escala, vh * escala);
    desenharMapa(ctx, m.x, m.y, m.lado, m.lado);
    ctx.restore();

    // 4. moldura e laser por cima (sem espelhar, para o texto ficar legível)
    desenharMoldura();
    if (sessao && comLaser) desenharLaser(ctx, m.x, m.y, m.lado, m.lado, agora);
  }

  function desenharFoto(tempoLaser) {
    // mostra a foto inteira centralizada, com fundo rosa, e o mapa por cima do quadrado que a rede viu
    ctx.fillStyle = "#ffe1f0";
    ctx.fillRect(0, 0, tela.width, tela.height);
    const escala = Math.min(tela.width / foto.naturalWidth, tela.height / foto.naturalHeight) * 0.94;
    const w = foto.naturalWidth * escala, h = foto.naturalHeight * escala;
    const x = (tela.width - w) / 2, y = (tela.height - h) / 2;
    ctx.drawImage(foto, x, y, w, h);

    // o quadrado da rede é a foto completada até ficar quadrada (mesmo centro, lado = maior lado)
    const lado = Math.max(w, h);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    // durante a análise, o laser passa pela foto; no resultado, aparece o mapa (se estiver ligado)
    if (tempoLaser !== undefined) desenharLaser(ctx, x, y, w, h, tempoLaser);
    else desenharMapa(ctx, tela.width / 2 - lado / 2, tela.height / 2 - lado / 2, lado, lado);
    ctx.restore();
  }

  function laco() {
    // desenha a tela continuamente enquanto a câmera estiver ligada
    if (fonte === "camera" && !congelado) desenharCamera();
    requestAnimationFrame(laco);
  }

  // ---------------------------------------------------------------- câmera

  async function ligarCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      status.textContent = "Este navegador não liberou a câmera. Ela só funciona em páginas https (como o GitHub Pages) ou em localhost.";
      return;
    }
    desligarCamera();
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: frente ? "user" : "environment", width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
    } catch (erro) {
      status.textContent = "Não consegui abrir a câmera (" + erro.name + "). Confira se o navegador tem permissão para usá-la.";
      return;
    }
    video = document.createElement("video");
    video.playsInline = true;
    video.muted = true;
    video.srcObject = stream;
    await video.play();

    fonte = "camera";
    congelado = false;
    suavizadas = null;
    avisoPalco.hidden = true;
    botaoCamera.textContent = "Desligar câmera";
    botaoCongelar.disabled = !sessao;
    botaoCongelar.textContent = "Congelar";
    botaoTrocar.disabled = false;
    if (sessao) status.textContent = "Câmera ligada. Coloque a boneca dentro da moldura.";
  }

  function desligarCamera() {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    video = null;
    if (fonte === "camera") fonte = null;
    congelado = false;
    botaoCongelar.textContent = "Congelar";
    botaoCamera.textContent = "Ligar câmera";
    botaoTrocar.disabled = true;
    botaoCongelar.disabled = true;
  }

  botaoCamera.addEventListener("click", () => {
    if (fonte === "camera") {
      desligarCamera();
      avisoPalco.hidden = false;
      ctx.clearRect(0, 0, tela.width, tela.height);
    } else {
      ligarCamera();
    }
  });

  botaoTrocar.addEventListener("click", () => { frente = !frente; ligarCamera(); });

  botaoCongelar.addEventListener("click", () => {
    if (fonte !== "camera") return;
    congelado = !congelado;
    botaoCongelar.textContent = congelado ? "Continuar" : "Congelar";
    if (congelado) {
      // desenha um último quadro sem o laser, com o aviso de foto congelada, e guarda uma polaroide
      desenharCamera(false);
      guardarPolaroide();
    }
  });

  function guardarPolaroide() {
    if (!ultimaEntrada || !suavizadas) return;
    const melhor = suavizadas.indexOf(Math.max(...suavizadas));
    const certeza = suavizadas[melhor];
    const r = ROTULOS[classes[melhor]];
    const cartao = document.createElement("div");
    cartao.className = "polaroide";
    const img = document.createElement("img");
    img.src = ultimaEntrada.toDataURL("image/jpeg", 0.85);
    img.alt = "Foto congelada";
    cartao.appendChild(img);
    cartao.append(certeza >= LIMIAR_CERTEZA ? `${r.nome} · ${Math.round(certeza * 100)}%` : "Não sei");
    polaroides.prepend(cartao);
    while (polaroides.children.length > 4) polaroides.lastChild.remove();
  }

  // ---------------------------------------------------------------- foto enviada

  arquivoFoto.addEventListener("change", () => {
    const arquivo = arquivoFoto.files[0];
    if (!arquivo) return;
    const imagem = new Image();
    imagem.onload = async () => {
      desligarCamera();
      fonte = "foto";
      foto = imagem;
      avisoPalco.hidden = true;
      if (!sessao) { status.textContent = "O modelo ainda está carregando… tente de novo em alguns segundos."; return; }

      // efeito de análise: o laser passa pela foto por pelo menos 2,7 s (uma volta e meia),
      // enquanto o modelo classifica ao mesmo tempo
      painel.classList.add("incerto");
      mostrarFotoVencedora(null);
      nomeVencedora.textContent = "Analisando…";
      confiancaVencedora.textContent = "olhando roupa, acessórios e cenário";
      status.textContent = "Analisando a boneca…";
      areaBarras.querySelectorAll(".barra-prob").forEach((linha) => {
        // zera as barras para não mostrar o resultado anterior durante a análise
        linha.classList.remove("vence");
        linha.querySelector(".preenchimento").style.transform = "scaleX(0)";
        linha.querySelector(".valor").textContent = "…";
      });
      const inicio = performance.now();
      let animando = true;
      const animar = (agora) => {
        if (!animando || fonte !== "foto" || foto !== imagem) return;
        desenharFoto(agora - inicio);
        requestAnimationFrame(animar);
      };
      requestAnimationFrame(animar);
      const [{ probs, mapas }] = await Promise.all([
        classificar(imagem, 0, 0, imagem.naturalWidth, imagem.naturalHeight),
        new Promise((pronto) => setTimeout(pronto, 2700)),
      ]);
      animando = false;
      if (fonte !== "foto" || foto !== imagem) return;   // a pessoa trocou de foto ou ligou a câmera no meio
      suavizadas = probs;
      ultimoMapa = mapaDaClasse(mapas, probs.indexOf(Math.max(...probs)));
      desenharFoto();
      mostrarResultado(probs);
      guardarPolaroide();
      status.textContent = "Foto classificada. Ligue “Mostrar onde o modelo olha” para ver o mapa de calor.";
      URL.revokeObjectURL(imagem.src);
    };
    imagem.src = URL.createObjectURL(arquivo);
    arquivoFoto.value = "";
  });

  // ao ligar ou desligar o mapa com uma foto na tela, redesenha
  chaveMapa.addEventListener("change", () => { if (fonte === "foto" && foto) desenharFoto(); });

  // ---------------------------------------------------------------- carregamento do modelo

  async function baixarComProgresso(caminho) {
    // baixa o arquivo do modelo mostrando a porcentagem (são algumas dezenas de MB)
    const resposta = await fetch(caminho);
    if (!resposta.ok) throw new Error(`não encontrei ${caminho} (erro ${resposta.status})`);
    const total = Number(resposta.headers.get("content-length")) || 0;
    if (!resposta.body || !total) return new Uint8Array(await resposta.arrayBuffer());
    const leitor = resposta.body.getReader();
    const partes = [];
    let recebido = 0;
    for (;;) {
      const { done, value } = await leitor.read();
      if (done) break;
      partes.push(value);
      recebido += value.length;
      status.textContent = `Carregando o modelo… ${Math.round((recebido / total) * 100)}% de ${(total / 1e6).toFixed(0)} MB`;
    }
    const tudo = new Uint8Array(recebido);
    let pos = 0;
    for (const p of partes) { tudo.set(p, pos); pos += p.length; }
    return tudo;
  }

  function iniciarWorker(bytes) {
    // cria o worker, manda o modelo e espera ele avisar que está pronto
    return new Promise((resolver, rejeitar) => {
      let w;
      try { w = new Worker("site/classificador.js"); } catch (erro) { rejeitar(erro); return; }
      const tempoLimite = setTimeout(() => { w.terminate(); rejeitar(new Error("o worker demorou demais")); }, 60000);
      w.onmessage = (evento) => {
        const msg = evento.data;
        if (msg.tipo === "pronto") { clearTimeout(tempoLimite); resolver(w); return; }
        if (msg.tipo === "erro" && msg.id === 0) { clearTimeout(tempoLimite); w.terminate(); rejeitar(new Error(msg.mensagem)); return; }
        // respostas das classificações
        const pedido = pendentes.get(msg.id);
        if (!pedido) return;
        pendentes.delete(msg.id);
        if (msg.tipo === "resultado") pedido.resolver({ probs: msg.probs, mapas: msg.mapas });
        else pedido.rejeitar(new Error(msg.mensagem));
      };
      w.onerror = (evento) => { clearTimeout(tempoLimite); w.terminate(); rejeitar(new Error(evento.message || "erro no worker")); };
      w.postMessage({ tipo: "carregar", id: 0, bytes }, [bytes]);
    });
  }

  async function carregarModelo() {
    montarBarras();
    try {
      // a ordem das profissões vem do arquivo gerado junto com o modelo
      try {
        const info = await (await fetch(CAMINHO_INFO)).json();
        if (Array.isArray(info.classes)) classes = info.classes;
        montarBarras();
      } catch (_) { /* sem o arquivo de informações, usa a ordem padrão do config.py */ }

      const bytes = await baixarComProgresso(CAMINHO_MODELO);
      status.textContent = "Preparando o modelo…";

      try {
        // caminho principal: o modelo roda num worker, e a tela continua lisa enquanto ele pensa
        worker = await iniciarWorker(bytes.slice().buffer);
      } catch (erroWorker) {
        // plano b: roda aqui mesmo (funciona igual, só pode dar umas travadinhas na animação)
        console.warn("worker indisponível, rodando o modelo na página:", erroWorker);
        worker = null;
        if (typeof ort === "undefined") throw new Error("a biblioteca onnxruntime-web não carregou (sem internet?)");
        ort.env.wasm.numThreads = 1;
        sessaoLocal = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      }
      sessao = true;

      status.textContent = "Modelo pronto. Ligue a câmera ou envie uma foto.";
      if (fonte === "camera") botaoCongelar.disabled = false;
    } catch (erro) {
      status.innerHTML = `Não consegui carregar o modelo: ${erro.message}.<br>Rode o notebook <b>09_exportar_modelo</b> e suba o <code>modelo_final.onnx</code> em <code>docs/modelo/</code>.`;
    }
  }

  carregarModelo();
  requestAnimationFrame(laco);
})();
