# pixelLab

Software para aplicar processos de processamento digital de imagens a uma imagem carregada pelo usuário, com parâmetros ajustáveis, visualização da imagem original ao lado do resultado e exibição de dados acessórios (canais, histogramas, espectros, métricas).

Projeto da disciplina **Introdução ao Processamento Digital de Imagens** (UFPB, CI, DSC).

> **Status:** todos os processos estão implementados e a interface (`gui/app.py`) permite **filtrar os processos por categoria**, ver uma **prévia ao vivo** enquanto os parâmetros são ajustados, **encadear processos** com histórico e desfazer, e acompanhar processos demorados por uma **tela de carregamento**, sem travar a janela.

---

## Sumário

- [Requisitos e execução](#requisitos-e-execução)
- [Testes](#testes)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Arquitetura e filosofia](#arquitetura-e-filosofia)
- [Convenções de imagem](#convenções-de-imagem)
- [Processos implementados](#processos-implementados)
- [Desempenho e execução em segundo plano](#desempenho-e-execução-em-segundo-plano)
- [Como chamar os processos](#como-chamar-os-processos)
- [Como adicionar um novo processo](#como-adicionar-um-novo-processo)
- [Interface](#interface)
- [Pontos em aberto e limitações](#pontos-em-aberto-e-limitações)
- [Roteiro de avaliação](docs/ROTEIRO_AVALIACAO.md)
- [Diretrizes para contribuição (pessoas e assistentes de IA)](#diretrizes-para-contribuição-pessoas-e-assistentes-de-ia)

---

## Requisitos e execução

### Requisitos

- Python **3.10 ou superior** (o CI e o executável são gerados com Python 3.12)
- `numpy==2.2.6`
- `opencv-python==4.11.0.86`
- `scipy==1.15.3` (FFT dos filtros de frequência, em `ops/frequency.py`)
- `tkinter` (vem com o Python no Windows; no Linux instale `python3-tk`)
- Para os testes de interface sem monitor: Xvfb (`xvfb`) e Tkinter no Linux. O CI também instala `scrot`; as capturas dos testes são feitas com Pillow, incluído em `requirements-dev.txt`.

### Instalação no Linux

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-tk xvfb scrot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Instalação no Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

No macOS, use uma instalação do Python que inclua Tkinter. Os comandos de ambiente e instalação são:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

A aplicação e os testes devem ser executados com o ambiente virtual ativado.

### Iniciar a aplicação

Ative o ambiente virtual e inicie a partir de `src/`, de modo que os imports internos (`core`, `ops` e `gui`) sejam resolvidos:

```bash
cd src
python main.py
```

No PowerShell, o comando equivalente é:

```powershell
Set-Location src
python main.py
```

A aplicação também pode ser aberta diretamente a partir da raiz:

```bash
python src/main.py
```

Para validar rapidamente a instalação sem abrir a janela, execute da raiz:

```bash
python src/main.py --selftest
```

O `--selftest` importa o registro de processos, aplica **Limiarização** a uma matriz 8×8 `uint8` e verifica a saída e os recursos `assets/icon.png` e `assets/flower.png`. Termina com código `0` se passar e `1` se falhar; é uma verificação de inicialização e recursos, não substitui os testes nem uma validação visual da interface.

---

## Testes

Instale as dependências de desenvolvimento a partir da raiz, com o ambiente virtual ativado:

```bash
python -m pip install -r requirements-dev.txt
```

### Suíte completa e suítes individuais

Na raiz do repositório:

```bash
python -m pytest -v
```

O comando acima executa os testes de processamento, I/O, lógica da interface e GUI. Os módulos sem interface também podem ser rodados individualmente:

```bash
python -m pytest -v tests/test_processes.py
python -m pytest -v tests/test_io.py
python -m pytest -v tests/test_gui_logic.py
python -m pytest -v tests/test_evaluation_scenarios.py
```

- `test_processes.py`: registro, parâmetros, formatos de saída e janelas espaciais máximas aplicadas em imagens 8×8.
- `test_io.py`: leitura e gravação, caminhos com acentos, PNG com alpha e imagens de 16 bits.
- `test_gui_logic.py`: funções puras da interface, sem abrir Tkinter.
- `test_evaluation_scenarios.py`: resultados comparados com referências independentes de NumPy/SciPy para os cenários de processamento.

Em uma máquina sem display, a suíte completa ainda tenta criar a GUI se Tkinter estiver instalado; o fixture pula esses casos quando Tk retorna `TclError`. Para rodar intencionalmente apenas os testes sem interface (como no job Windows do CI):

```bash
python -m pytest -v --ignore=tests/gui
```

### Testes da interface gráfica

Os testes em `tests/gui/` exercitam seleção de processos, parâmetros, prévias, aplicar/desfazer/refazer, salvamento, compatibilidade entre imagens e processos, conversão para cinza e cortes de layout. Requerem Tkinter e uma sessão gráfica.

Em Linux sem monitor, instale Xvfb, Tkinter e a ferramenta de captura:

```bash
sudo apt-get update
sudo apt-get install -y xvfb python3-tk scrot
```

Com o ambiente virtual ativado e a raiz do projeto como diretório atual, use o script:

```bash
scripts/test_gui.sh                     # display virtual de 1920x1080x24
scripts/test_gui.sh 1366x768x24         # testa os cenários compatíveis com 1366x768
scripts/test_gui.sh 1920x1080x24 -v     # mesma resolução, com saída detalhada
```

O primeiro argumento do script é a resolução Xvfb; os argumentos seguintes são encaminhados ao pytest. Para executar diretamente em um display já disponível:

```bash
python -m pytest -v tests/gui/
```

Os testes de layout e de screenshots pedem uma janela exatamente em **1366×768** ou **1920×1080**. Eles pulam com uma mensagem explicativa se o display for menor ou se o gerenciador de janelas redimensionar a janela. Portanto, `skipped` nesses casos significa que a resolução necessária não estava disponível, não que um teste tenha falhado. No Xvfb de 1366×768, os casos que pedem 1920×1080 são pulados; para executar todos os cenários de layout e captura, use 1920×1080.

Os screenshots são salvos em `artifacts/screenshots/` com nomes que indicam cenário e resolução. Essa pasta está no `.gitignore`; os arquivos locais não entram no Git. O CI também envia as capturas como artifact, mesmo quando os testes falham. Para listar as capturas locais:

```bash
ls -lh artifacts/screenshots/
```

### CI

O workflow `.github/workflows/build.yml` tem um job `gui-tests` no Ubuntu que instala Xvfb e roda a suíte completa com display virtual de 1920×1080. O job Windows roda os testes sem interface com `python -m pytest --ignore=tests/gui`; os testes reais da GUI ficam no job Ubuntu. As capturas geradas no job são publicadas como artifact. Os builds Windows e Linux dependem dos testes GUI; o build Windows também roda a suíte sem GUI.

---

## Executáveis

Em tags `v*`, o workflow publica na seção **Releases**:

- `PixelLab.exe`: executável Windows único, mais simples de distribuir.
- `PixelLab-pasta.zip`: versão Windows em pasta (`onedir`), que abre mais rápido.
- `PixelLab-linux`: executável único para Linux.

Os artifacts de build também ficam disponíveis nas execuções do workflow. Para iniciar um binário baixado, execute-o no sistema operacional correspondente:

```bash
chmod +x PixelLab-linux
./PixelLab-linux
```

```powershell
.\PixelLab.exe
```

### Compilar e validar localmente no Windows

Na raiz do projeto, no PowerShell, com Python 3.12:

```powershell
python -m pip install -r requirements-dev.txt pyinstaller
pyinstaller --onefile --windowed --noconfirm --name PixelLab --icon src/assets/icon.png --paths src --add-data "src/assets;assets" --collect-submodules scipy src/main.py
pyinstaller --onedir --windowed --noconfirm --name PixelLab --distpath dist-onedir --workpath build-onedir --icon src/assets/icon.png --paths src --add-data "src/assets;assets" --collect-submodules scipy src/main.py
Compress-Archive -Path dist-onedir/PixelLab -DestinationPath PixelLab-pasta.zip -Force
.\dist\PixelLab.exe --selftest
.\dist-onedir\PixelLab\PixelLab.exe --selftest
```

### Compilar e validar localmente no Linux

Na raiz do projeto, com Python, Tkinter e as dependências de desenvolvimento instaladas:

```bash
python -m pip install -r requirements-dev.txt pyinstaller
pyinstaller --onefile --noconfirm --name PixelLab-linux --paths src --add-data "src/assets:assets" --collect-submodules scipy src/main.py
./dist/PixelLab-linux --selftest
```

O build Linux usa `:` em `--add-data`; no Windows, o separador é `;`. `requirements-dev.txt` contém as dependências de runtime, `pytest` e Pillow para capturas; PyInstaller é uma ferramenta de build. Nenhum deles é dependência de runtime.

---

## Estrutura do projeto

```
.
├── README.md
├── requirements.txt       # dependências Python
├── requirements-dev.txt   # requirements.txt + pytest + Pillow
├── .gitignore             # ignora ambientes, temporários e screenshots locais
├── .github/
│   └── workflows/
│       └── build.yml       # testes com Xvfb e builds Windows/Linux
├── scripts/
│   └── test_gui.sh         # pytest com display virtual Xvfb
├── tests/
│   ├── conftest.py
│   ├── test_processes.py   # registro, contratos, limites e janelas 8×8
│   ├── test_io.py          # leitura e gravação
│   ├── test_gui_logic.py   # lógica pura da interface
│   ├── test_evaluation_scenarios.py # referências independentes de processamento
│   └── gui/
│       ├── conftest.py
│       └── test_app.py     # testes de interface, layout e screenshots
├── artifacts/
│   └── screenshots/        # capturas geradas pelos testes; ignoradas pelo Git
├── docs/
│   └── ROTEIRO_AVALIACAO.md
└── src/
    ├── main.py            # ponto de entrada: inicia a interface
    ├── assets/            # ícone e imagem decorativa
    │   ├── icon.png
    │   └── flower.png
    ├── gui/
    │   ├── __init__.py
    │   ├── app.py         # interface Tkinter (categorias, prévia ao vivo, histórico)
    │   ├── logic.py       # regras puras de interface, sem Tkinter
    │   ├── theme.py       # cores, fontes e estilos
    │   └── loading.py     # tela "Carregando filtro..." e execução em segundo plano
    ├── core/              # infraestrutura: modelos, registro de processos, leitura/escrita
    │   ├── models.py      # ProcessResult, Param, Process, CATEGORIES
    │   ├── processes.py   # adaptadores run_*, lista PROCESSES (agrupada por categoria)
    │   ├── io.py          # load_image e save_image
    │   └── paths.py       # caminhos de recursos para código e PyInstaller
    └── ops/               # funções de processamento puras (NumPy/OpenCV/SciPy)
        ├── color.py       # detecção de cinza, conversão, decomposição RGB/HSV
        ├── intensity.py   # limiarização, log, gama, equalização, fatiamento
        ├── frequency.py   # filtros no domínio da frequência (gaussiano e Butterworth)
        ├── noise.py       # ruídos gaussiano e sal e pimenta
        ├── restoration.py # mediana adaptativa
        └── spatial.py     # filtros espaciais (gaussiano, mediana, mínimo, máximo, aguçamento, Laplaciano, Sobel)
```

`core/paths.py` resolve os arquivos em `src/assets/` durante a execução normal e dentro de `sys._MEIPASS` no executável PyInstaller.

---

## Arquitetura e filosofia

O projeto é dividido em **três camadas**, com dependência em um só sentido:

```
ops/  →  core/processes.py  →  interface (gui/app.py, gui/loading.py)
            ↑
      core/models.py
```

### 1. `ops/`: funções de processamento

- São funções **puras**: recebem um `np.ndarray` e parâmetros e devolvem o resultado.
- **Não conhecem a interface** nem `ProcessResult`. Não importam Tkinter e não abrem janelas.
- Devolvem o que é natural para o processo: uma imagem, ou uma tupla quando há mais de uma saída (por exemplo, `histogram_equalization` devolve `(imagem, hist_antes, hist_depois)`).
- Ficam organizadas por tema: `color.py`, `intensity.py`, `noise.py`, `spatial.py`, `restoration.py` e `frequency.py`.
- Devem ser fáceis de ler e de explicar: cada função documenta a fórmula e o efeito dos parâmetros.

### 2. `core/models.py`: contratos

| Classe | Papel |
|---|---|
| `ProcessResult` | O que todo processo devolve à interface: `image` (saída principal, pode ser `None`), `images` (imagens acessórias), `histograms` (arrays de 256 posições) e `info` (métricas em texto). |
| `Param` | Descreve um parâmetro ajustável: `name` (nome do argumento), `label` (texto exibido), `kind` (`"int"`, `"float"`, `"bool"`, `"choice"`), `default`, `min`, `max`, `step` e `choices`. Valores numéricos têm slider e campo editável sincronizados. |
| `Process` | Descreve um processo: `name` (nome no menu), `run` (função adaptadora), `params`, se está disponível para imagens em cinza (`gray`) e/ou coloridas (`color`), a `category` e a `description` mostrada na interface. |

`models.py` também define `CATEGORIES`, a tupla com as categorias exibidas no dropdown e no menu Processos (hoje: `Decomposição`, `Transformação`, `Filtros`, `Frequência` e `Ruído`). A ordem da tupla é a ordem de exibição.

### 3. `core/processes.py`: registro

- Cada função `run_*` **adapta** uma função de `ops/` ao formato `ProcessResult`. É aqui que se decide o que vai para a imagem principal, para as acessórias, para os histogramas e para as métricas.
- A lista `PROCESSES` é a **fonte única** de processos do programa. A interface monta o menu, os controles de parâmetros e a habilitação por tipo de imagem **somente** a partir dela.
- `available_processes(is_gray)` filtra os processos válidos para o tipo da imagem atual.
- A função auxiliar `_in("Categoria", Process(...), ...)` agrupa os processos e preenche `Process.category`. `PROCESSES` é montada com um bloco `*_in(...)` por categoria. Um processo fora de qualquer `_in` fica sem categoria e aparece apenas em **Todos**.
- Os processos de frequência guardam em memória a FFT da última imagem processada (veja [Desempenho](#desempenho-e-execução-em-segundo-plano)).
- `core/io.py` centraliza leitura e gravação de imagens; a seleção de arquivos e a interação com a pessoa usuária ficam na GUI.

**Consequência principal:** adicionar um processo **não exige mexer na interface**. Basta criar a função em `ops/`, o adaptador `run_*` e uma entrada em `PROCESSES`, dentro do bloco `_in(...)` da categoria certa.

---

## Convenções de imagem

Todas as camadas assumem estas regras:

- **Imagens são `np.ndarray` com `dtype=uint8`** (valores de 0 a 255).
- **Ordem de canais BGR** (padrão do OpenCV), não RGB. `image[:, :, 0]` é o **azul**.
- **Formato padronizado após `load_image`:**
  - imagem em cinza → array **2D** `(altura, largura)`
  - imagem colorida → array **3D** `(altura, largura, 3)`

  Uma imagem "cinza" salva com 3 canais iguais também vira 2D, e o canal alpha é descartado. Por isso, em todo o programa, **`image.ndim == 2` é o teste de "é cinza"**.
- Imagens de 16 bits são convertidas para 8 bits dividindo os valores por 257; outros tipos numéricos também são convertidos para `uint8`.
- **Indexação `image[y, x]`** (linha, coluna). O `shape` é `(altura, largura)`.
- **Não modificar a imagem de entrada.** Fatias do NumPy são visões, então use `.copy()` quando for alterar valores.
- **Cuidado com estouro de `uint8`**: `200 + 100` vira `44`. Faça contas em `float`/`int` e converta de volta com `np.clip` + `astype(np.uint8)`, ou use funções do OpenCV que saturam (`cv2.add` etc.).
- **Transformações ponto a ponto** (em que o novo valor depende só do valor do pixel) devem usar `_apply_lut` de `ops/intensity.py`: calcula-se a curva para os 256 valores possíveis e aplica-se com `cv2.LUT`. É rápido e funciona em cinza e em cor (a curva é aplicada em cada canal).
- **Formatos aceitos:** a leitura e a gravação aceitam PNG, JPG/JPEG e WebP. Para formatos com perda, `load_image` aceita uma diferença de até 3 níveis entre canais ao detectar imagens cinza, e para JPEG aplica a rotação EXIF. A interface oferece esses formatos ao salvar; prefira PNG quando quiser evitar perda.

---

## Processos implementados

Os nomes abaixo são os exibidos no menu. A coluna **Categoria** é a categoria em que o processo aparece.

| Categoria | Processo | Disponível para | Parâmetros | O que faz |
|---|---|---|---|---|
| Decomposição | Decomposição RGB | cor | — | Separa os canais R, G e B em três imagens em cinza, cada uma mostrando a intensidade daquele canal. |
| Decomposição | Decomposição HSV | cor | — | Converte para HSV e separa matiz (H), saturação (S) e valor (V). O H do OpenCV (0–179) é reescalado para 0–255 para exibição. |
| Transformação | Limiarização | cinza e cor | limiar `k` | Binariza a imagem: pixels com valor acima de `k` viram 255, os demais viram 0. Imagens coloridas são convertidas para cinza antes. |
| Transformação | Transformação logarítmica | cinza e cor | ganho `c` [0,01, 10], passo 0,01 | `s = c · log(1 + r)`, escalada por `255 / log(256)` para que `c = 1` ocupe toda a faixa [0, 255]. Expande os tons escuros e comprime os claros. |
| Transformação | Transformação de potência (gama) | cinza e cor | ganho `c` e gama `γ` [0,01, 10], passo 0,01 | `s = c · r^γ`, com `r` normalizado em [0, 1]. `γ < 1` clareia, `γ > 1` escurece. |
| Transformação | Equalização de histograma | cinza | — | Usa a distribuição acumulada como transformação, `s = round(255 · CDF(r))`, espalhando as intensidades pela faixa toda. Exibe os histogramas antes e depois e a média de intensidade. |
| Transformação | Fatiamento por intensidade | cinza e cor | faixa `[A, B]`, preservar fundo | Destaca os pixels em `[A, B]` com 255. Fora da faixa, mantém o valor original ou zera, conforme a opção. Imagens coloridas são convertidas para cinza antes. |
| Filtros | Média gaussiana | cinza e cor | kernel ímpar 1–51 (passo 2), sigma [0, 10] (passo 0,01) | Calcula a média ponderada dos pixels vizinhos, com pesos dados por uma função gaussiana bidimensional (pixels mais próximos do centro pesam mais). Serve para reduzir ruído e para atenuar aliasing antes de reduzir o tamanho de uma imagem. Com sigma = 0, o valor é calculado a partir do tamanho do kernel. |
| Filtros | Mediana, Mínimo e Máximo | cinza e cor | kernel ímpar 1–51 (passo 2) | Aplica operações de vizinhança não lineares: o mediano remove ruídos estilo "sal e pimenta" preservando bordas; o mínimo (erosão) escurece a imagem e reduz regiões claras; o máximo (dilatação) clareia a imagem e expande regiões claras. |
| Filtros | Máscara de aguçamento | cinza e cor | kernel ímpar 1–51 (passo 2), peso `w` [0, 10] (passo 0,01), sigma [0, 10] (passo 0,01) | Realça detalhes somando à imagem a diferença entre ela e uma versão suavizada pela gaussiana: `g = f + w · (f − suavizada)`. Pesos altos geram halos e amplificam o ruído. |
| Filtros | Realce por Laplaciano | cinza e cor | kernel ímpar 3–51 (passo 2), peso `c` [0, 5] (passo 0,01) | `g = f − c · ∇²f` (sinal negativo porque o centro do kernel é negativo). O kernel tem todos os coeficientes 1 e o centro `1 − n²`; em 3×3 é o kernel de 8 vizinhos do Gonzalez. O Laplaciano é multiplicado por `8 / (n² − 1)` para que todas as janelas tenham a escala do 3×3 (com 3×3 e `c = 1`, é exatamente a fórmula do livro). Exibe também o **Laplaciano ajustado**, reescalado por min-máx para [0, 255], como no Gonzalez. Em cor, cada canal é realçado separadamente. |
| Filtros | Gradiente de Sobel | cinza e cor | tamanho do kernel (3, 5 ou 7) | Calcula as derivadas `Gx` e `Gy` com os kernels de Sobel e a magnitude `M = √(Gx² + Gy²)`, que destaca as bordas. A saída principal é a magnitude reescalada para [0, 255]; `Gx` e `Gy` são exibidas como imagens acessórias (zero em cinza médio, positivo claro, negativo escuro), e a magnitude máxima real aparece nas informações. Imagens coloridas são convertidas para cinza antes, então o resultado é sempre em cinza. O limite de 3 a 7 é do `cv2.Sobel`. |
| Filtros | Mediana adaptativa | cinza e cor | janela máxima ímpar 3–51 (passo 2) | Para cada pixel, a janela cresce a partir de 3×3 até a mediana não ser um impulso (`zmin < zmed < zmax`) ou atingir o tamanho máximo, caso em que a saída é `zmed`. Se a mediana serve, o pixel é preservado quando `zmin < zxy < zmax` e trocado por `zmed` caso contrário. Remove sal e pimenta preservando mais detalhes que a mediana comum. Em cor, cada canal é filtrado separadamente. Exibe a quantidade de valores alterados. |
| Frequência | Passa-baixa e passa-alta gaussiano | cinza e cor | frequência de corte `D0` | Passa-baixa: `H = exp(−D² / 2·D0²)`, que suaviza a imagem sem ringing. Passa-alta: `1 − H`, que mantém bordas e detalhes. |
| Frequência | Passa-baixa e passa-alta Butterworth | cinza e cor | frequência de corte `D0`, ordem `n` [1, 20] (passo 1) | Passa-baixa: `H = 1 / (1 + (D/D0)^2n)`. Passa-alta: `1 − H`. Ordens altas tornam o corte mais abrupto e aumentam o ringing. |
| Ruído | Ruído gaussiano | cinza e cor | desvio padrão `σ` [0, 255], média `μ` [−255, 255], passo 0,1 | Soma a cada pixel um valor sorteado de uma normal `N(μ, σ²)` e satura em [0, 255]. Em cor, cada canal recebe ruído independente. Exibe a média e o desvio padrão do ruído efetivo (após a saturação). |
| Ruído | Ruído sal | cinza e cor | densidade [0, 1], passo 0,001 | Uma fração `densidade` dos pixels vira branco (255). |
| Ruído | Ruído pimenta | cinza e cor | densidade [0, 1], passo 0,001 | Uma fração `densidade` dos pixels vira preto (0). |
| Ruído | Ruído sal e pimenta | cinza e cor | densidade [0, 1] (passo 0,001), proporção de sal [0, 1] (passo 0,01) | Uma fração `densidade` dos pixels é afetada; entre eles, a `proporção de sal` define quantos viram 255 e o restante vira 0. Em cor, o pixel inteiro vira branco ou preto. Exibe a quantidade de pixels de sal e de pimenta. |

**Sobre os filtros de frequência:**

- `D0` é medido em pixels do espectro da imagem preenchida (`2M × 2N`), como no Gonzalez. O preenchimento é com **zeros**, então as bordas da imagem escurecem no passa-baixa e são realçadas no passa-alta. Na prática, o preenchimento é arredondado para um tamanho rápido para a FFT, e as frequências são convertidas de volta para a escala `2M × 2N`.
- Em cor, cada canal é filtrado separadamente.
- Imagens acessórias: espectro da entrada e espectro filtrado (centralizados, em escala logarítmica e média dos canais) e o filtro `H`. Os espectros são reduzidos ao tamanho da imagem, e cada um é reescalado separadamente para [0, 255].
- No passa-alta, os valores negativos são saturados em 0 na saída principal. O **Resultado ajustado** mostra também os negativos (zero em cinza médio).

---

## Desempenho e execução em segundo plano

### Filtros de frequência (`ops/frequency.py`)

A FFT da imagem não depende dos parâmetros do filtro, então o módulo separa o trabalho em duas partes:

```python
spectrum = image_spectrum(image)                  # FFT da imagem preenchida: uma vez por imagem
H = gaussian_transfer(image.shape, d0)            # a cada mudança de parâmetro (barato)
result = filter_spectrum(spectrum, H, image.shape)  # multiplicação por H e FFT inversa
```

- `core/processes.py` guarda a FFT (e o `|F|`) da última imagem processada. Ao mexer no `D0` ou na ordem, só `H` e a FFT inversa são refeitos. A FFT direta só é refeita quando a entrada muda (a comparação é por conteúdo, então uma cópia da mesma imagem também aproveita o cache).
- `gaussian_transfer` explora a separabilidade, `exp(−(u² + v²)/2D0²) = exp(−u²/2D0²) · exp(−v²/2D0²)`, e combina dois vetores com um produto externo, em vez de calcular uma exponencial por ponto do espectro.
- `butterworth_transfer` usa `(D/D0)^2n = (D²/D0²)^n`, sem raiz quadrada.
- `H` e os eixos de frequência são `float32`. Os eixos ficam em cache por tamanho de imagem.
- A FFT usa `scipy.fft` com `workers=-1`, em `float32`/`complex64`, com todos os canais juntos num único array. Só as `M` linhas reais entram na FFT de linhas, e só as `M` linhas recortadas passam pela FFT inversa de linhas (o preenchimento é feito implicitamente por `n=P`).
- O resultado difere do cálculo em `float64` apenas pela precisão do `float32` (da ordem de 1e-4 níveis de cinza).
- `apply_transfer(image, H)` continua existindo como atalho sem cache.

### Outros processos

- **Mediana adaptativa** (`ops/restoration.py`): em vez de percorrer pixel a pixel, calcula cada tamanho de janela para a imagem toda e o usa só nos pixels ainda pendentes. A imagem é dividida em blocos processados em paralelo (`ThreadPoolExecutor`).
- **Transformações ponto a ponto:** tabela de 256 valores (`_apply_lut` + `cv2.LUT`).
- **Filtros espaciais:** funções do OpenCV (`GaussianBlur`, `medianBlur`, `erode`, `dilate`, `boxFilter`, `Sobel`).

### Tela de carregamento (`gui/loading.py`)

Processos pesados rodam **fora da thread da interface**, para a janela não travar:

- `BackgroundRunner.submit(func, on_done, on_error)` executa `func` numa thread e entrega o resultado na thread do Tkinter (que não pode ser usado de outras threads).
- `LoadingOverlay` cobre a área das imagens com **"Carregando filtro..."** e reticências animadas em loop. Só aparece se o processo passar de **150 ms**, então filtros rápidos não fazem a tela piscar.
- Se o usuário pedir outro cálculo enquanto um está rodando (por exemplo, arrastando um slider), só o resultado do **último pedido** é aplicado. Os anteriores são descartados.
- Uma tela fechada durante o cálculo (fechar a imagem, sair do app) é ignorada com segurança. `BackgroundRunner.cancel()` descarta o pedido em andamento.
- O cálculo descartado continua até o fim em segundo plano (uma thread de Python não pode ser interrompida), mas o resultado é ignorado.

Consequência para quem escreve processos: **funções `run_*` e `ops/*` rodam numa thread secundária** e não podem usar Tkinter nem acessar widgets.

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

# processos de uma categoria
filtros = [p for p in PROCESSES if p.category == "Filtros"]
```

Regras:

- Os nomes dos argumentos em `apply(...)` são os `Param.name`, **não** os `label`s.
- `Process.apply` completa os parâmetros ausentes com os valores padrão.
- Verifique `available_for(is_gray)` antes de aplicar. Um processo fora do seu tipo de imagem pode falhar (a equalização, por exemplo, gera `ValueError` com imagem colorida).
- Para usar um processo exclusivo de cinza numa imagem colorida, converta antes com `ops.color.to_gray(image)`.
- `apply` pode ser chamado de uma thread secundária, como faz a interface.

### Encadeando processos em código

O resultado de um processo é a entrada do próximo. Só encadeie quando `result.image` não for `None` (a decomposição RGB/HSV, por exemplo, só devolve imagens acessórias):

```python
by_name = {p.name: p for p in PROCESSES}

noisy = by_name["Ruído sal e pimenta"].apply(image, density=0.05)
clean = by_name["Mediana"].apply(noisy.image, ksize=3)
```

Confira `available_for(...)` a cada etapa: depois de uma limiarização, por exemplo, a imagem passa a ser em cinza e os processos exclusivos de cor deixam de valer.

### Direto em `ops/` (testes rápidos e adaptadores)

```python
from ops import intensity

out = intensity.log_transformation(image, gain=1.5)
eq, hist_before, hist_after = intensity.histogram_equalization(image)
```

---

## Como adicionar um novo processo

São três passos, mais a escolha da categoria. Exemplo completo: **negativo da imagem** (`s = 255 − r`), uma transformação ponto a ponto.

### 1. Função de processamento em `ops/`

Escolha o módulo temático (aqui, `ops/intensity.py`) ou crie um novo, se o tema ainda não existir:

```python
def negative(image: np.ndarray) -> np.ndarray:
    """Negativo: s = 255 - r."""
    r = np.arange(256, dtype=np.float64)
    return _apply_lut(image, 255 - r)     # funciona em cinza e em cor
```

### 2. Adaptador `run_*` em `core/processes.py`

Coloque junto das funções do mesmo módulo:

```python
def run_negative(image):
    return ProcessResult(intensity.negative(image))
```

Os argumentos do `run_*` (além de `image`) devem ter os mesmos nomes dos `Param.name`. Se o módulo for novo, importe-o no topo (`from ops import novo_modulo`).

### 3. Entrada em `PROCESSES`, dentro da categoria

Acrescente o `Process` dentro do bloco `_in(...)` da categoria em que ele deve aparecer:

```python
*_in("Transformação",
    # ... processos existentes ...
    Process("Negativo", run_negative, description="Negativo: s = 255 − r."),
),
```

Todo processo precisa de uma descrição curta em português. Informe `description` diretamente no `Process(...)` ou inclua o nome em `_DESCRIPTIONS`, em `core/processes.py`.

Para um processo com parâmetros, descreva cada um com `Param`. Exemplo real (filtro da mediana, em `_in("Filtros", ...)`):

```python
Process("Mediana", run_median, [
    Param("ksize", "Tamanho do kernel", "int", default=3, min=1, max=51, step=2),
]),
```

Pronto: o processo aparece no menu, sob a categoria e em **Todos**, com os sliders, e o resultado é exibido e pode ser encadeado, **sem nenhuma alteração na interface**. A ordem na lista segue a ordem em `PROCESSES`.

### Nova categoria

1. Acrescente o nome em `CATEGORIES`, em `core/models.py`. A posição na tupla define a posição no dropdown e no menu.
2. Em `core/processes.py`, crie um bloco `*_in("Nome da categoria", ...)` com os processos.

A categoria aparece no dropdown mesmo quando nenhum processo dela é compatível com a imagem atual; seus processos incompatíveis ficam acinzentados na lista e desabilitados no menu **Processos**.

### Processo com saídas extras

Quando o processo precisa mostrar mais do que a imagem principal, o `run_*` preenche os demais campos do `ProcessResult`. Exemplo real (equalização):

```python
def run_equalization(image):
    eq, before, after = intensity.histogram_equalization(image)
    return ProcessResult(
        eq,
        histograms={"Antes": before, "Depois": after},
        info={"Média antes": round(float(image.mean()), 2),
              "Média depois": round(float(eq.mean()), 2)},
    )
```

Um processo que só gera imagens acessórias (como a decomposição RGB) devolve `ProcessResult(None, images={...})`. Nesse caso não há saída principal: na interface, cada imagem acessória ganha um botão **Aplicar** para ser usada como nova entrada.

### Checklist

- [ ] A função em `ops/` é pura, recebe e devolve `uint8` e não altera a entrada.
- [ ] A função trata imagens 2D (cinza) e, se fizer sentido, 3D (cor, em BGR).
- [ ] Nem a função em `ops/` nem o `run_*` usam Tkinter (eles rodam numa thread secundária).
- [ ] Os nomes em `Param.name` são **idênticos** aos argumentos do `run_*`.
- [ ] O `Process` está dentro do bloco `_in(...)` da categoria correta (senão aparece só em **Todos**).
- [ ] O `Process` tem uma descrição curta em `description` ou em `_DESCRIPTIONS`, exibida na interface.
- [ ] `gray` e `color` refletem quando o processo faz sentido (processos irrelevantes para um tipo de imagem ficam desabilitados).
- [ ] Saídas extras (canais, Laplaciano ajustado, espectros, histogramas, métricas) vão para `images`, `histograms` ou `info` do `ProcessResult`.
- [ ] **Filtros espaciais têm o parâmetro de tamanho da janela:** `kind="int"`, `step=2` e `min` ímpar, para que o slider só produza valores ímpares. Respeite os limites da função usada (o `cv2.Sobel`, por exemplo, só aceita 3, 5 e 7). Para garantir valor ímpar também em chamadas fora da interface, o `run_*` pode passar `ksize | 1` (como fazem `run_laplacian` e `run_sobel`).
- [ ] Parâmetros não numéricos usam `kind="bool"` ou `kind="choice"` (com `choices`).
- [ ] Se o processo for adicionado, atualize a tabela de [Processos implementados](#processos-implementados).
- [ ] Acrescente ou atualize os testes de contrato em `tests/test_processes.py`; para filtros espaciais, mantenha a verificação de janelas máximas em imagens 8×8.
- [ ] Para processos com fórmulas ou parâmetros avaliáveis, acrescente uma referência independente em `tests/test_evaluation_scenarios.py`.
- [ ] Se a mudança afetar a interface, inclua/atualize um caso em `tests/gui/test_app.py` e valide o layout em 1366×768 e 1920×1080.
- [ ] Rode os testes pertinentes e a suíte completa: `python -m pytest -v` (ou `scripts/test_gui.sh` para a GUI sem display físico).

### Mudanças no contrato

Se um processo precisar de algo que `ProcessResult`, `Param` ou `Process` não comportam, **adicione um campo com valor padrão** em `core/models.py` e trate-o na interface. Não altere o significado dos campos existentes nem crie formatos de retorno paralelos. `Process.category` e `Process.description` seguem esse padrão e não quebram construtores existentes.

---

## Interface

`gui/app.py` é a interface Tkinter do programa. A janela abre maximizada, com o ícone de `assets/icon.png` (se o arquivo faltar, usa o ícone padrão). Há três telas:

1. **Início:** apresenta o título **PixelLab**, o subtítulo **Laboratório de Processamento Digital de Imagens** e permite abrir uma imagem (PNG, JPG, JPEG ou WebP).
2. **Processos** (tela principal):
   - um **dropdown de categoria** (**Todos**, **Decomposição**, **Transformação**, **Filtros**, **Frequência**, **Ruído**) acima da lista de processos, que filtra a lista;
   - à esquerda, o tamanho da entrada atual, se ela é em cinza, o checkbox para convertê-la para cinza (libera os processos exclusivos), a lista de processos e a descrição do processo selecionado;
   - no centro, a **Imagem original** permanece sempre visível. Sem histórico, ela aparece ao lado da **Prévia**; após aplicar passos, também aparece a **Entrada atual (após N passos)**. A prévia tem **Salvar prévia...**;
   - abaixo das imagens, as imagens acessórias (cada uma com **Salvar...**, mais **Salvar todas...**), os histogramas fornecidos pelo processo e as métricas;
   - à direita, o painel **Parâmetros** (controles montados a partir de `Param`: slider com campo numérico, checkbox ou lista), com **Aplicar** e **Restaurar**, e o painel **Histórico** (veja abaixo).
3. **Passo:** revisão de um passo do histórico (duplo clique na lista). Mostra "Entrada" e "Filtrada" lado a lado, os parâmetros usados, as saídas acessórias e o botão **Salvar resultado...**.

A **barra de menus** (Arquivo, Editar, Exibir, Processos e Ajuda) fica disponível em todas as telas, e o menu **Processos** tem um submenu por categoria. A **barra de status** no rodapé mostra a última ação e os dados da imagem. Um `*` no título indica alterações não salvas; nesse caso, abrir outra imagem, fechar ou sair pergunta antes se deve salvar.

Atalhos: `Ctrl+O` abrir, `Ctrl+S` salvar, `Ctrl+W` fechar imagem, `Ctrl+Z` desfazer, `Ctrl+Y` ou `Ctrl+Shift+Z` refazer, `Ctrl+Enter` aplicar, `Esc` voltar da revisão de um passo, `F2` ampliar entrada, `F3` ampliar prévia, `F1` ajuda e `Ctrl+Q` sair.

Os valores dos parâmetros de cada processo são lembrados. Parâmetros numéricos têm um campo editável ao lado do slider: **Enter** ou perda de foco confirma, limita o valor à faixa do parâmetro e o ajusta ao passo; texto inválido restaura o valor anterior. Isso permite informar limiares e outros valores exatos. As imagens são reduzidas apenas para exibição; o tamanho máximo dos painéis principais acompanha a largura e a altura disponíveis (entre 200 e 640 px) e é recalculado ao redimensionar a janela. O processamento usa a imagem em tamanho original.

O menu **Exibir → Mostrar histogramas** (desligado por padrão) mostra, abaixo das imagens, os histogramas da entrada atual e da prévia. Imagens cinza usam barras; imagens coloridas mostram as curvas B, G e R sobrepostas. Esses histogramas são calculados em segundo plano e não substituem os histogramas extras de processos como a equalização.

A aparência (cores, fontes, sliders, campos numéricos e checkboxes) fica em `gui/theme.py`. Os `Frame` e `Label` do tema são do `tk`, e não do `ttk`, para a janela já nascer com a cor certa e a tela não piscar.

As descrições dos processos ocupam uma área de altura reservada para que a lista e os controles não mudem de posição ao trocar a seleção. A flor decorativa é ocultada quando a altura do painel não permite exibi-la.

### Visualização ampliada

Clicar em qualquer imagem (ou usar **Ampliar**, `F2` e `F3`) abre uma janela com zoom pela roda do mouse ou `+`/`-`, arraste para mover, `0` para ajustar à janela, `1` para 100% e a leitura do pixel sob o ponteiro. As janelas da entrada e da prévia acompanham os ajustes ao vivo. Ao ampliar, usa-se vizinho mais próximo, para ver os pixels reais. O zoom não altera a imagem processada.

### Prévia ao vivo

- Ao selecionar um processo, a prévia é calculada com os parâmetros atuais, **em segundo plano**. Se passar de 150 ms, aparece a tela **"Carregando filtro..."** sobre a área das imagens (veja a seção **Tela de carregamento**).
- Ao mexer num parâmetro, a prévia é recalculada **150 ms depois do último ajuste** (`PREVIEW_DELAY`), para não calcular a cada passo do slider.
- Se o usuário mexer de novo enquanto a prévia calcula, só o resultado do último ajuste é mostrado.
- O resultado fica em cache por `(processo, valores)`: se nada mudou, o **Aplicar** reaproveita a prévia em vez de recalcular. Em processos aleatórios (ruídos), isso garante que o passo confirmado é exatamente o ruído que estava na prévia. O cache é invalidado quando a entrada muda (aplicar, desfazer, refazer, conversão para cinza).
- Clicar em **Aplicar** (ou `Ctrl+Enter`, ou o **Aplicar** de uma imagem acessória) com a prévia ainda calculando **espera ela terminar** e então confirma o passo.
- Se o processo gerar erro (por exemplo, `ValueError` de parâmetro inválido), a mensagem aparece embaixo da área das imagens.
- A caixa de parâmetros e a área da descrição têm altura reservada para que botões, lista e imagens não mudem de posição ao trocar de processo.

### Categorias

- O dropdown e os submenus vêm de `CATEGORIES` e o filtro usa `Process.category`. A interface não conhece nenhum processo em particular.
- Todas as categorias de `CATEGORIES` aparecem no dropdown. A lista mostra todos os processos da categoria; os incompatíveis com a imagem atual ficam acinzentados e não podem ser selecionados. Uma tentativa informa na barra de status se o processo está disponível apenas para cinza (marque a conversão) ou apenas para imagens coloridas.
- Os itens incompatíveis também ficam desabilitados no menu **Processos**. Ao trocar de categoria, se o processo selecionado não pertencer a ela, a seleção é limpa.

### Encadeamento e histórico

Os processos podem ser aplicados em sequência, usando o resultado de um como entrada do próximo:

1. Escolha um processo e ajuste os parâmetros, acompanhando a prévia.
2. Clique em **Aplicar**. O resultado da prévia entra no histórico e passa a ser a **entrada atual**.
3. Escolha o próximo processo, que será aplicado sobre essa nova entrada.

No painel **Histórico**:

- cada linha mostra o número do passo, o processo e os parâmetros usados;
- **duplo clique** numa linha abre a tela de revisão daquele passo;
- **Desfazer** remove o último passo e restaura a entrada anterior, incluindo o estado do checkbox de conversão para cinza;
- **Refazer** reaplica o último passo desfeito (aplicar um passo novo limpa o refazer);
- **Reiniciar** descarta todo o histórico e volta à imagem original (pede confirmação).

Detalhes de comportamento:

- Processos que só geram imagens acessórias (decomposição RGB/HSV) não têm prévia de saída e deixam o **Aplicar** principal desabilitado. Cada imagem acessória tem seu próprio **Aplicar**, que a coloca no histórico (por exemplo, "Decomposição RGB: R") e a torna a entrada atual.
- A lista de processos acompanha a entrada atual. Depois de uma limiarização ou de um gradiente de Sobel, por exemplo, a imagem passa a ser em cinza e os processos exclusivos de cor ficam desabilitados.
- Ao confirmar um passo, o checkbox de conversão para cinza é desmarcado, pois o resultado já é a nova base.

Implementação: cada passo é um `Step` (`gui/app.py`) com o processo, os parâmetros, o `ProcessResult`, a imagem de entrada e o estado anterior (usado pelo desfazer). `App.working` guarda a entrada atual, `App.original` a imagem carregada do disco e `App.preview_result` o resultado em cache que o **Aplicar** confirma. `App.pending_key` identifica a prévia que está sendo calculada em segundo plano e `App.preview_waiters` guarda o que fazer quando ela terminar (por exemplo, confirmar o passo).

**Limitações conhecidas:**

- Desfazer e refazer andam um passo por vez.
- O histórico vive só na sessão e não pode ser salvo nem reaplicado em outra imagem.
- Cada passo guarda suas imagens em memória, então imagens grandes com muitos passos consomem bastante RAM. O cache da FFT guarda ainda o espectro da última imagem (cerca de 60 MB para uma imagem colorida Full HD).
- Um cálculo descartado (por exemplo, por um ajuste novo do slider) não é interrompido: ele termina em segundo plano e o resultado é ignorado.

---

## Pontos em aberto e limitações

- O histórico não é salvo como receita e só pode ser desfeito/refeito durante a sessão.
- O workflow gera executáveis Windows e Linux. Em tags `v*`, publica o executável Windows único, a pasta Windows compactada e o executável Linux na seção Releases. A execução ainda deve ser validada em outras máquinas e configurações antes da apresentação.

## Autores

Projeto desenvolvido no âmbito da disciplina **Introdução ao Processamento Digital de Imagens** (UFPB, CI, DSC). Os nomes individuais dos integrantes não estão registrados neste repositório.

---

## Diretrizes para contribuição (pessoas e assistentes de IA)

Esta seção resume como o projeto deve ser interpretado e estendido. Se você usa um assistente de IA para implementar partes do projeto, forneça este README como contexto.

### Princípios

1. **Separação de camadas.** Lógica de processamento fica em `ops/`, adaptação ao formato da interface em `core/processes.py` e exibição na interface. A interface **nunca** deve conter lógica específica de um processo (nada de `if processo == "Sobel": ...`). Isso vale também para categorias, histórico e tela de carregamento: eles usam apenas `Process.category`, `Process.apply` e `ProcessResult`.
2. **Registro como fonte única.** Todo processo existe porque está em `PROCESSES`. Menu, categorias, parâmetros e habilitação por tipo de imagem são derivados de lá.
3. **Contrato estável.** Todo `run_*` devolve `ProcessResult`. Toda imagem é `uint8`, em BGR (cor) ou 2D (cinza), padronizada por `load_image`.
4. **Sem Tkinter fora da interface.** `ops/` e `core/processes.py` rodam em threads secundárias e não podem tocar em widgets. Dados da interface (como a imagem atual ou os valores dos sliders) são lidos na thread principal e passados como argumentos.
5. **Clareza antes de otimização.** O código deve ser fácil de explicar. Prefira implementações claras, que sigam a definição do processo (as fórmulas do Gonzalez & Woods). Otimizações só entram quando têm ganho real e ficam **documentadas na docstring**, como a separabilidade do filtro gaussiano e o cache da FFT em `ops/frequency.py`. Quando usar uma função pronta do OpenCV ou do SciPy, entenda e documente o que ela faz.

### Estilo de código

- Nomes de funções, variáveis e arquivos em **inglês**. Docstrings, comentários e textos da interface em **português**.
- Anotações de tipo nas funções públicas (`image: np.ndarray`, `-> np.ndarray`).
- **Comentários curtos e objetivos:** docstrings com a fórmula, o efeito de cada parâmetro e o que é devolvido. Comente apenas trechos não óbvios. Evite comentários que repetem o código ou texto prolixo.
- Erros de parâmetros inválidos geram `ValueError` com mensagem em português, que a interface exibe ao usuário.
