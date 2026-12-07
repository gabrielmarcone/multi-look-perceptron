// comportamentos da página que não dependem do modelo:
// animação das seções ao rolar, menu ativo, barras dos gráficos e matriz de confusão

(function () {
  // ---------------------------------------------------------------- seções aparecem ao rolar

  const observador = new IntersectionObserver((entradas) => {
    for (const entrada of entradas) {
      if (!entrada.isIntersecting) continue;
      entrada.target.classList.add("visivel");

      // as barras dos gráficos crescem quando a seção aparece
      entrada.target.querySelectorAll("[data-valor]").forEach((barra) => {
        const valor = parseFloat(barra.dataset.valor);
        const maximo = parseFloat(barra.dataset.max || "1");
        // scaleX anima só na placa de vídeo, sem recalcular a página (fica liso)
        barra.style.transform = `scaleX(${Math.max(0, Math.min(1, valor / maximo))})`;
      });
      observador.unobserve(entrada.target);
    }
  }, { threshold: 0.12 });

  document.querySelectorAll(".aparece").forEach((secao) => observador.observe(secao));

  // ---------------------------------------------------------------- menu marca a seção que está na tela

  const links = [...document.querySelectorAll(".item-menu")];
  const secoes = links.map((a) => document.querySelector(a.getAttribute("href")));

  function marcarMenu() {
    // a seção ativa é a última cujo topo já passou de 40% da altura da tela
    let ativa = 0;
    secoes.forEach((secao, i) => {
      if (secao && secao.getBoundingClientRect().top < window.innerHeight * 0.4) ativa = i;
    });
    links.forEach((a, i) => a.classList.toggle("ativo", i === ativa));
  }
  window.addEventListener("scroll", marcarMenu, { passive: true });
  marcarMenu();

  // ---------------------------------------------------------------- espaços de imagem decorativa (img/decor/)

  // se o arquivo não existir, o espaço ganha .sem-imagem e mostra a alternativa desenhada
  document.querySelectorAll(".espaco > img.decor").forEach((img) => {
    const espaco = img.parentElement;
    const faltou = () => {
      espaco.classList.add("sem-imagem");
      // sem a ilustração grande da capa, o destaque ocupa a largura toda
      if (espaco.id === "personagemCapa") espaco.closest(".capa")?.classList.add("sem-personagem");
    };
    if (img.complete && img.naturalWidth === 0) faltou();
    img.addEventListener("error", faltou);
  });

  // ---------------------------------------------------------------- fotos que ainda não foram exportadas

  // se uma foto da pasta img/ não existir, o quadro mostra o nome em rosa no lugar dela
  document.querySelectorAll("img[data-foto]").forEach((img) => {
    const marcar = () => img.closest(".foto")?.classList.add("sem-foto");
    if (img.complete && img.naturalWidth === 0) marcar();
    img.addEventListener("error", marcar);
  });

  // lista das fontes das fotos, gerada pelo notebook 09 (img/fontes.json)
  fetch("img/fontes.json").then((r) => (r.ok ? r.json() : [])).then((fontes) => {
    if (!fontes.length) return;
    const lista = document.getElementById("listaFontes");
    for (const f of fontes) {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = f.pagina || f.url;
      link.textContent = f.imagem;
      link.rel = "noopener";
      item.appendChild(link);
      lista.appendChild(item);
    }
    document.getElementById("fontesImagens").hidden = false;
  }).catch(() => {});

  // ---------------------------------------------------------------- matriz de confusão do teste

  // linhas = profissão real, colunas = profissão prevista (resultados/teste_final.json)
  const nomes = ["Médica", "Bailarina", "Professora", "Chef", "Astronauta"];
  const curtos = ["Méd.", "Bail.", "Prof.", "Chef", "Astr."];
  const matriz = [
    [25, 0, 8, 0, 0],
    [0, 24, 0, 0, 6],
    [1, 0, 24, 0, 3],
    [4, 0, 2, 20, 0],
    [1, 0, 0, 0, 22],
  ];

  const area = document.getElementById("matriz");
  const dica = document.getElementById("dicaMatriz");
  if (!area) return;

  // cabeçalho com as profissões previstas
  area.appendChild(document.createElement("div"));
  curtos.forEach((e, j) => {
    const cabeca = document.createElement("div");
    cabeca.className = "cabeca";
    cabeca.textContent = e;
    cabeca.title = nomes[j];
    area.appendChild(cabeca);
  });

  matriz.forEach((linha, i) => {
    const total = linha.reduce((a, b) => a + b, 0);

    const lado = document.createElement("div");
    lado.className = "lado";
    lado.textContent = nomes[i];
    area.appendChild(lado);

    linha.forEach((n, j) => {
      const celula = document.createElement("div");
      celula.className = "celula";
      celula.textContent = n;

      // cor proporcional à fração da linha: acertos em rosa forte, erros em rosa mais claro
      const fracao = n / total;
      if (n === 0) {
        celula.style.background = "#fff0f7";
        celula.style.color = "#d9bfcd";
      } else {
        celula.style.background = `rgba(224, 33, 138, ${0.15 + 0.85 * fracao})`;
        celula.style.color = fracao > 0.45 ? "#fff" : "#4a1036";
      }

      // explicação em texto quando o mouse passa (ou o dedo toca) no quadradinho
      const explicar = () => {
        const pct = Math.round(fracao * 100);
        dica.innerHTML = i === j
          ? `<b>${n} de ${total}</b> fotos de ${nomes[i].toLowerCase()} foram reconhecidas certo (${pct}%).`
          : n > 0
            ? `<b>${n} de ${total}</b> fotos de ${nomes[i].toLowerCase()} foram confundidas com ${nomes[j].toLowerCase()} (${pct}%).`
            : `Nenhuma foto de ${nomes[i].toLowerCase()} virou ${nomes[j].toLowerCase()}.`;
      };
      celula.addEventListener("mouseenter", explicar);
      celula.addEventListener("click", explicar);
      area.appendChild(celula);
    });
  });
})();
