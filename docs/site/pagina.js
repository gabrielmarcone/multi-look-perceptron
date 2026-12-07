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
        barra.style.width = Math.max(0, Math.min(1, valor / maximo)) * 100 + "%";
      });
      observador.unobserve(entrada.target);
    }
  }, { threshold: 0.12 });

  document.querySelectorAll(".aparece").forEach((secao) => observador.observe(secao));

  // ---------------------------------------------------------------- menu marca a seção que está na tela

  const links = [...document.querySelectorAll(".barra nav a")];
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

  // ---------------------------------------------------------------- matriz de confusão do teste

  // linhas = profissão real, colunas = profissão prevista (resultados/teste_final.json)
  const nomes = ["Médica", "Bailarina", "Professora", "Chef", "Astronauta"];
  const emojis = ["🩺", "🩰", "📚", "👩‍🍳", "🚀"];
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
  emojis.forEach((e, j) => {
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
    lado.textContent = emojis[i] + " " + nomes[i];
    area.appendChild(lado);

    linha.forEach((n, j) => {
      const celula = document.createElement("div");
      celula.className = "celula";
      celula.textContent = n;

      // cor proporcional à fração da linha: acertos em rosa forte, erros em rosa claro
      const fracao = n / total;
      if (i === j) {
        celula.style.background = `rgba(224, 33, 138, ${0.25 + 0.75 * fracao})`;
        celula.style.color = fracao > 0.5 ? "#fff" : "#4a1036";
      } else if (n > 0) {
        celula.style.background = `rgba(94, 175, 188, ${0.2 + 0.8 * fracao * 2})`;
        celula.style.color = "#4a1036";
      } else {
        celula.style.background = "#fff0f7";
        celula.style.color = "#cbb4bf";
      }

      // explicação em texto quando o mouse passa (ou o dedo toca) no quadradinho
      const explicar = () => {
        const pct = Math.round(fracao * 100);
        dica.innerHTML = i === j
          ? `<b>${n} de ${total}</b> fotos de ${nomes[i].toLowerCase()} foram reconhecidas certo (${pct}%). ${emojis[i]}`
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
