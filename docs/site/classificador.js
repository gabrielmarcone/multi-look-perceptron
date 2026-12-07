// roda o modelo onnx numa thread separada (web worker), para a página não travar enquanto ele pensa.
// a página manda o modelo uma vez e depois cada imagem já pré-processada; o worker devolve as saídas.

const VERSAO_ORT = "1.20.1";
const CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${VERSAO_ORT}/dist/`;

importScripts(CDN + "ort.min.js");
ort.env.wasm.wasmPaths = CDN;   // de onde baixar os arquivos .wasm do onnx runtime
ort.env.wasm.numThreads = 1;    // o github pages não libera várias threads; uma já basta

let sessao = null;

self.onmessage = async (evento) => {
  const { tipo, id } = evento.data;
  try {
    if (tipo === "carregar") {
      // recebe os bytes do modelo (baixados pela página) e cria a sessão
      sessao = await ort.InferenceSession.create(new Uint8Array(evento.data.bytes), { executionProviders: ["wasm"] });
      self.postMessage({ tipo: "pronto", id });
    } else if (tipo === "classificar") {
      // recebe a imagem 224x224 já no formato da rede e devolve probabilidades e mapas
      const { tensor, tamanho } = evento.data;
      const saida = await sessao.run({ imagem: new ort.Tensor("float32", tensor, [1, 3, tamanho, tamanho]) });
      const probs = Float32Array.from(saida.probabilidades.data);
      const mapas = Float32Array.from(saida.mapas.data);
      self.postMessage({ tipo: "resultado", id, probs, mapas }, [probs.buffer, mapas.buffer]);
    }
  } catch (erro) {
    self.postMessage({ tipo: "erro", id, mensagem: erro.message || String(erro) });
  }
};
