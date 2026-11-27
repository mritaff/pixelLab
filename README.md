# pixelLab

Software para aplicar processos de processamento digital de imagens a uma imagem carregada pelo usuário, com parâmetros ajustáveis, visualização da imagem original ao lado do resultado e exibição de dados acessórios (canais, histogramas, métricas).

Projeto da disciplina **Introdução ao Processamento Digital de Imagens** (UFPB, CI, DSC).

> **Status: em desenvolvimento.** Parte dos processos exigidos já está implementada, e a interface atual (`ui_test.py`) é uma **interface de testes**, não a versão final. Veja a seção [O que falta](#o-que-falta).

---

## Sumário

- [Requisitos e execução](#requisitos-e-execução)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Arquitetura e filosofia](#arquitetura-e-filosofia)
- [Convenções de imagem](#convenções-de-imagem)
- [Processos implementados](#processos-implementados)
- [Como chamar os processos](#como-chamar-os-processos)
- [Como adicionar um novo processo](#como-adicionar-um-novo-processo)
- [Interface de testes](#interface-de-testes)
- [O que falta](#o-que-falta)
- [Diretrizes para contribuição (pessoas e assistentes de IA)](#diretrizes-para-contribuição-pessoas-e-assistentes-de-ia)

---

## Requisitos e execução

**Requisitos:**

- Python **3.10 ou superior** (o código usa a sintaxe `tipo | None` em anotações avaliadas em tempo de execução)
- `numpy`
- `opencv-python`
- `tkinter` (vem com o Python no Windows e no macOS; no Linux pode ser preciso instalar, por exemplo `sudo apt install python3-tk`)

**Instalação e execução:**

```bash
pip install -r requirements.txt
cd src
python main.py
```

Os imports são relativos à pasta `src/` (`from core...`, `from ops...`), então o programa deve ser executado **de dentro de `src/`**.

---

## Estrutura do projeto

```
.
├── README.md
├── requirements.txt       # dependências Python
└── src/
    ├── main.py            # ponto de entrada: inicia a interface
    ├── ui_test.py         # interface Tkinter de testes
    ├── core/              # infraestrutura: modelos, registro de processos, leitura/escrita
    │   ├── models.py      # ProcessResult, Param, Process
    │   ├── processes.py   # adaptadores run_* e lista PROCESSES
    │   └── io.py          # load_image, save_image (+ utilitários antigos não usados)
    └── ops/               # funções de processamento puras (NumPy/OpenCV)
        ├── color.py       # detecção de cinza, conversão, decomposição RGB/HSV
        └── intensity.py   # limiarização, log, gama, equalização, fatiamento
```

---

## Arquitetura e filosofia

O projeto é dividido em **três camadas**, com dependência em um só sentido:

```
ops/  →  core/processes.py  →  interface (ui_test.py)
            ↑
      core/models.py
```

### 1. `ops/`: funções de processamento

- São funções **puras**: recebem um `np.ndarray` e parâmetros e devolvem o resultado.
- **Não conhecem a interface** nem `ProcessResult`. Não importam Tkinter e não abrem janelas.
- Devolvem o que é natural para o processo: uma imagem, ou uma tupla quando há mais de uma saída (por exemplo, `histogram_equalization` devolve `(imagem, hist_antes, hist_depois)`).
- Ficam organizadas por tema: `color.py`, `intensity.py` e, futuramente, `spatial.py`, `frequency.py`, `noise.py` etc.
- Devem ser fáceis de ler e explicar: a avaliação inclui perguntas sobre a natureza de cada processo.

### 2. `core/models.py`: contratos

| Classe | Papel |
|---|---|
| `ProcessResult` | O que todo processo devolve à interface: `image` (saída principal, pode ser `None`), `images` (imagens acessórias), `histograms` (arrays de 256 posições) e `info` (métricas em texto). |
| `Param` | Descreve um parâmetro ajustável: `name` (nome do argumento), `label` (texto exibido), `kind` (`"int"`, `"float"`, `"bool"`, `"choice"`), `default`, `min`, `max`, `step` e `choices`. |
| `Process` | Descreve um processo: `name` (nome no menu), `run` (função adaptadora), `params`, e se está disponível para imagens em cinza (`gray`) e/ou coloridas (`color`). |

### 3. `core/processes.py`: registro

- Cada função `run_*` **adapta** uma função de `ops/` ao formato `ProcessResult`. É aqui que se decide o que vai para a imagem principal, para as acessórias, para os histogramas e para as métricas.
- A lista `PROCESSES` é a **fonte única** de processos do programa. A interface monta o menu, os controles de parâmetros e a habilitação por tipo de imagem **somente** a partir dela.
- `available_processes(is_gray)` filtra os processos válidos para o tipo da imagem atual.

**Consequência principal:** adicionar um processo **não exige mexer na interface**. Basta criar a função em `ops/`, o adaptador `run_*` e uma entrada em `PROCESSES`.

---

## Convenções de imagem

Todas as camadas assumem estas regras:

- **Imagens são `np.ndarray` com `dtype=uint8`** (valores de 0 a 255).
- **Ordem de canais BGR** (padrão do OpenCV), não RGB. `image[:, :, 0]` é o **azul**.
- **Formato padronizado após `load_image`:**
  - imagem em cinza → array **2D** `(altura, largura)`
  - imagem colorida → array **3D** `(altura, largura, 3)`

  Uma imagem "cinza" salva com 3 canais iguais também vira 2D, e o canal alpha é descartado. Por isso, em todo o programa, **`image.ndim == 2` é o teste de "é cinza"**.
- **Indexação `image[y, x]`** (linha, coluna). O `shape` é `(altura, largura)`.
- **Não modificar a imagem de entrada.** Fatias do NumPy são visões, então use `.copy()` quando for alterar valores.
- **Cuidado com estouro de `uint8`**: `200 + 100` vira `44`. Faça contas em `float`/`int` e converta de volta com `np.clip` + `astype(np.uint8)`, ou use funções do OpenCV que saturam (`cv2.add` etc.).
- **Transformações ponto a ponto** (em que o novo valor depende só do valor do pixel) devem usar `_apply_lut` de `ops/intensity.py`: calcula-se a curva para os 256 valores possíveis e aplica-se com `cv2.LUT`. É rápido e funciona em cinza e em cor (a curva é aplicada em cada canal).
- **Formatos aceitos na leitura:** PNG, JPG/JPEG e WebP. Para formatos com perda, `load_image` aceita uma diferença de até 3 níveis entre canais ao detectar imagens cinza, e para JPEG aplica a rotação EXIF. **O resultado é sempre salvo em PNG** (sem perda), como pede a especificação.

---

## Processos implementados

| Processo | Disponível para | Parâmetros | O que faz |
|---|---|---|---|
| Decomposição RGB | cor | — | Separa os canais R, G e B em três imagens em cinza, cada uma mostrando a intensidade daquele canal. |
| Decomposição HSV | cor | — | Converte para HSV e separa matiz (H), saturação (S) e valor (V). O H do OpenCV (0–179) é reescalado para 0–255 para exibição. |
| Limiarização | cinza e cor | limiar `k` | Binariza a imagem: pixels com valor acima de `k` viram 255, os demais viram 0. Imagens coloridas são convertidas para cinza antes. |
| Transformação logarítmica | cinza e cor | ganho `c` | `s = c · log(1 + r)`, escalada por `255 / log(256)` para que `c = 1` ocupe toda a faixa [0, 255]. Expande os tons escuros e comprime os claros. |
| Transformação de potência (gama) | cinza e cor | ganho `c`, gama `γ` | `s = c · r^γ`, com `r` normalizado em [0, 1]. `γ < 1` clareia, `γ > 1` escurece. |
| Equalização de histograma | cinza | — | Usa a distribuição acumulada como transformação, `s = round(255 · CDF(r))`, espalhando as intensidades pela faixa toda. Exibe os histogramas antes e depois e a média de intensidade. |
| Fatiamento por intensidade | cinza e cor | faixa `[A, B]`, preservar fundo | Destaca os pixels em `[A, B]` com 255. Fora da faixa, mantém o valor original ou zera, conforme a opção. Imagens coloridas são convertidas para cinza antes. |
| Filtro de média gaussiana | cinza e cor | sigma e tamanho do kernel (ímpar) | Calcula a média ponderada dos pixels vizinhos, com pesos dados por uma função gaussiana bidimensional (pixels mais próximos do centro pesam mais). Serve para reduzir ruído e para atenuar aliasing antes de reduzir o tamanho de uma imagem. Com sigma = 0, o valor é calculado a partir do tamanho do kernel. |
| Filtros de mediana, mínimo e máximo | cinza e cor | tamanho do kernel (ímpar) | Aplica operações de vizinhança não lineares: o mediano remove ruídos estilo "sal e pimenta" preservando bordas; o mínimo (erosão) escurece a imagem e reduz regiões claras; o máximo (dilatação) clareia a imagem e expande regiões claras. |
| Ruído gaussiano | cinza e cor | intensidade (desvio padrão `σ`), média `μ` | Soma a cada pixel um valor sorteado de uma normal `N(μ, σ²)` e satura em [0, 255]. Em cor, cada canal recebe ruído independente. Exibe a média e o desvio padrão do ruído efetivo (após a saturação). |
| Ruído sal | cinza e cor | densidade | Uma fração `densidade` dos pixels vira branco (255). |
| Ruído pimenta | cinza e cor | densidade | Uma fração `densidade` dos pixels vira preto (0). |
| Ruído sal e pimenta | cinza e cor | densidade, proporção de sal | Uma fração `densidade` dos pixels é afetada; entre eles, a `proporção de sal` define quantos viram 255 e o restante vira 0. Em cor, o pixel inteiro vira branco ou preto. Exibe a quantidade de pixels de sal e de pimenta. |

---

## Como chamar os processos

Há dois níveis de chamada. **Fora de `core/processes.py`, use sempre o nível do registro.**

### Pelo registro (forma padrão)

```python
from core.io import load_image
from core.processes import PROCESSES, available_processes

image = load_image("foto.png")          # sempre use load_image: ele padroniza o formato
is_gray = image.ndim == 2

# processos válidos para esta imagem
for p in available_processes(is_gray):
    print(p.name, [param.name for param in p.params])

# aplicar um processo pelo nome
gamma = next(p for p in PROCESSES if p.name == "Transformação de potência")
result = gamma.apply(image, gamma=0.5)  # parâmetros omitidos usam o default (aqui, gain=1.0)

result.image        # np.ndarray ou None
result.images       # dict[str, np.ndarray]
result.histograms   # dict[str, np.ndarray]
result.info         # dict[str, Any]
```

Regras:

- Os nomes dos argumentos em `apply(...)` são os `Param.name`, **não** os `label`s.
- `Process.apply` completa os parâmetros ausentes com os valores padrão.
- Verifique `available_for(is_gray)` antes de aplicar. Um processo fora do seu tipo de imagem pode falhar (a equalização, por exemplo, gera `ValueError` com imagem colorida).
- Para usar um processo exclusivo de cinza numa imagem colorida, converta antes com `ops.color.to_gray(image)`.

### Direto em `ops/` (testes rápidos e adaptadores)

```python
from ops import intensity

out = intensity.log_transformation(image, gain=1.5)
eq, hist_before, hist_after = intensity.histogram_equalization(image)
```

---

## Como adicionar um novo processo

Exemplo completo: **filtro de média gaussiana** (desvio padrão `σ` e tamanho da janela).

### 1. Função de processamento em `ops/`

Crie o módulo temático, se ainda não existir (por exemplo, `ops/spatial.py`):

```python
import cv2
import numpy as np


def gaussian_blur(image: np.ndarray, sigma: float, ksize: int) -> np.ndarray:
    """Filtro de média gaussiana com janela ksize x ksize (ksize ímpar)."""
    return cv2.GaussianBlur(image, (ksize, ksize), sigma)
```

### 2. Adaptador `run_*` em `core/processes.py`

```python
from ops import spatial

def run_gaussian(image, sigma, ksize):
    return ProcessResult(spatial.gaussian_blur(image, sigma, ksize | 1))  # força ksize ímpar
```

### 3. Entrada em `PROCESSES`

```python
Process("Filtro gaussiano", run_gaussian, [
    Param("sigma", "Desvio padrão σ", "float", default=1.0, min=0.1, max=10, step=0.1),
    Param("ksize", "Tamanho da janela", "int", default=3, min=3, max=31, step=2),
]),
```

Pronto: o processo aparece no menu, com os sliders, e o resultado é exibido sem nenhuma alteração na interface.

### Checklist

- [ ] A função em `ops/` é pura, recebe e devolve `uint8` e não altera a entrada.
- [ ] A função trata imagens 2D (cinza) e, se fizer sentido, 3D (cor, em BGR).
- [ ] Os nomes em `Param.name` são **idênticos** aos argumentos do `run_*`.
- [ ] `gray` e `color` refletem quando o processo faz sentido (a especificação exige desabilitar processos irrelevantes para cada tipo de imagem).
- [ ] Saídas extras exigidas pela especificação vão para `images`, `histograms` ou `info` do `ProcessResult` (por exemplo, o Laplaciano ajustado no realce por Laplaciano).
- [ ] **Filtros espaciais têm o parâmetro de tamanho da janela** (exigência da especificação para *todos* eles), com `min=3`, `step=2`, e o `run_*` força valor ímpar com `ksize | 1`.
- [ ] Parâmetros não numéricos usam `kind="bool"` ou `kind="choice"` (com `choices`).

### Mudanças no contrato

Se um processo precisar de algo que `ProcessResult` ou `Param` não comportam, **adicione um campo com valor padrão** em `core/models.py` e trate-o na interface. Não altere o significado dos campos existentes nem crie formatos de retorno paralelos.

---

## Interface de testes

`ui_test.py` é uma interface Tkinter **voltada a testes**, feita para validar os processos durante o desenvolvimento. Ela já cobre o fluxo básico:

1. **Início:** abre uma imagem (PNG, JPG, JPEG ou WebP).
2. **Processos:**
   - mostra o tamanho da imagem e se ela é em cinza;
   - tem um checkbox para converter para cinza e liberar os processos exclusivos;
   - lista os processos disponíveis e monta os controles de cada parâmetro a partir de `Param` (slider, checkbox ou lista);
   - tem o botão **Aplicar**.
3. **Resultado:**
   - mostra "Original" e "Filtrada" lado a lado;
   - abaixo, mostra as imagens acessórias, os histogramas (desenhados em `Canvas`, sem matplotlib) e as métricas;
   - permite salvar o resultado em PNG.

Todas as telas têm **← Voltar**, e os valores dos parâmetros são lembrados ao voltar. As imagens são reduzidas apenas para exibição. O processamento usa a imagem em tamanho original.

**Limitações conhecidas:**

- Cada processo é aplicado sempre sobre a imagem **original**. Ainda **não há encadeamento (serialização) de processos**: não é possível aplicar um processo sobre o resultado de outro.
- Não há histórico nem desfazer.
- O layout segue o esboço da especificação só de forma aproximada (telas separadas em vez de uma tela única com todos os painéis).

---

## O que falta

### Processos da especificação ainda não implementados

| Processo | Parâmetros exigidos | Observações |
|---|---|---|
| Máscara de aguçamento | ganho, janela | `g = f + k · (f − f_borrada)`; `k = 1` é *unsharp masking*, `k > 1` é *highboost* |
| Realce por Laplaciano | janela | mostrar **a imagem realçada e o Laplaciano ajustado** (reescalado para [0, 255]) |
| Gradiente de Sobel | janela | mostrar o gradiente (magnitude); Gx e Gy podem ir em `images` |
| Passa-baixa e passa-alta gaussiano | frequência de corte `D0` | domínio da frequência (FFT); útil mostrar o espectro e o filtro em `images` |
| Passa-baixa e passa-alta Butterworth | `D0`, ordem `n` | idem |
| Filtro adaptativo de mediana | tamanho máximo da janela | implementação própria (o OpenCV não tem) |

**Sugestão de módulos:** `ops/spatial.py` (filtros espaciais e Sobel/Laplaciano), `ops/frequency.py` (filtros no domínio da frequência), `ops/noise.py` (ruídos) e `ops/restoration.py` (mediana adaptativa).

**Imagens coloridas:** para filtros e ruídos, aplique em cada canal (muitas funções do OpenCV já fazem isso). Se um processo não fizer sentido em cor, marque `color=False`.

### Requisitos gerais pendentes

- [ ] **Encadeamento (serialização) de processos:** aplicar processos em sequência, usando o resultado de um como entrada do próximo. Sugestão: manter na interface uma lista com o histórico de `(processo, parâmetros, resultado)`, com opção de "usar resultado como nova entrada" e de desfazer.
- [ ] **Interface final:** substituir ou evoluir `ui_test.py` para uma interface única e intuitiva, próxima do esboço da especificação, com imagem de entrada, imagem de saída, seleção de processos, parâmetros e dados acessórios visíveis ao mesmo tempo.
- [ ] **Ambiente de execução:** a especificação exige que o software seja de fácil execução e que o grupo forneça o ambiente. Já existe o `requirements.txt`. Falta validar a instalação do zero em outras máquinas e, se possível, oferecer um script de inicialização ou um executável.
- [ ] **Desempenho:** o tempo de execução entra na avaliação. Prefira operações vetorizadas (NumPy/OpenCV) a laços em Python, principalmente na mediana adaptativa.

### Código legado

`core/io.py` contém `open_file()` e `show_image()`, que **não são usados** pela interface atual. `open_file()` cria uma janela `Tk` própria e não deve ser chamado de dentro da `App` (dois `Tk()` no mesmo programa causam problemas). Eles podem ser removidos ou movidos para um script de testes. O ideal é que `core/` não dependa de Tkinter.

---

## Diretrizes para contribuição (pessoas e assistentes de IA)

Esta seção resume como o projeto deve ser interpretado e estendido. Se você usa um assistente de IA para implementar partes do projeto, forneça este README como contexto.

### Princípios

1. **Separação de camadas.** Lógica de processamento fica em `ops/`, adaptação ao formato da interface em `core/processes.py` e exibição na interface. A interface **nunca** deve conter lógica específica de um processo (nada de `if processo == "Sobel": ...`).
2. **Registro como fonte única.** Todo processo existe porque está em `PROCESSES`. Menu, parâmetros e habilitação por tipo de imagem são derivados de lá.
3. **Contrato estável.** Todo `run_*` devolve `ProcessResult`. Toda imagem é `uint8`, em BGR (cor) ou 2D (cinza), padronizada por `load_image`.
4. **Simplicidade didática.** O código será explicado oralmente na avaliação. Prefira implementações claras, que sigam a definição do processo vista em aula (as fórmulas do Gonzalez & Woods), a otimizações obscuras. Quando usar uma função pronta do OpenCV, entenda e documente o que ela faz.
5. **Fidelidade à especificação.** Os parâmetros e as saídas de cada processo seguem o documento do projeto (por exemplo, a decomposição RGB fornece três imagens **em escala de cinza**; o realce por Laplaciano mostra **também** o Laplaciano ajustado). Extras são bem-vindos, como opções, sem substituir o que é exigido.

### Estilo de código

- Nomes de funções, variáveis e arquivos em **inglês**. Docstrings, comentários e textos da interface em **português**.
- Anotações de tipo nas funções públicas (`image: np.ndarray`, `-> np.ndarray`).
- **Comentários curtos e objetivos:** docstrings com a fórmula, o efeito de cada parâmetro e o que é devolvido. Comente apenas trechos não óbvios. Evite comentários que repetem o código ou texto prolixo.
- Erros de parâmetros inválidos geram `ValueError` com mensagem em português, que a interface exibe ao usuário.
