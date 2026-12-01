# Roteiro de avaliação do PixelLab

Este roteiro cobre todos os processos registrados em `PROCESSES`. Use imagens de teste com áreas lisas, bordas, texturas e detalhes para tornar os efeitos fáceis de comparar.

## Demonstração sugerida

1. Abra uma imagem PNG colorida e mostre a imagem original ao lado da prévia.
2. Selecione **Limiarização** e digite `127` no campo numérico de `Limiar k`; pressione **Enter** para confirmar o valor exato.
3. Mostre o resultado binário e aplique o processo. A original continua visível e a entrada atual passa a ser o resultado aplicado.
4. Selecione **Desfazer** e depois **Refazer** para demonstrar o histórico.
5. Selecione **Equalização de histograma** após converter a entrada para cinza; mostre os histogramas antes/depois e as médias.
6. Salve a imagem resultante em PNG.

**Ajuste exato de parâmetros:** clique no campo numérico à direita do slider, digite o valor e pressione **Enter** ou saia do campo. O valor fica limitado à faixa permitida e alinhado ao passo do parâmetro. Uma entrada inválida restaura o valor anterior. A prévia é recalculada após o atraso normal da interface; aguarde a tela de carregamento em processos demorados.

## Decomposição

### Decomposição HSV

- **O que faz:** separa uma imagem colorida em matiz, saturação e valor.
- **Fórmula/ideia:** converte BGR para HSV; H do OpenCV (0–179) é reescalado para 0–255 para exibição.
- **Efeito de cada parâmetro:** não possui parâmetros.
- **Resultado esperado:** três imagens em cinza; H destaca matizes, S a intensidade da cor e V o brilho.
- **Pergunta provável + resposta curta:** *Por que o canal H é reescalado?* O OpenCV usa 0–179 para H, e o reescalonamento ocupa a faixa de exibição 0–255.

### Decomposição RGB

- **O que faz:** exibe separadamente os canais vermelho, verde e azul.
- **Fórmula/ideia:** extrai os canais R, G e B da imagem armazenada em BGR.
- **Efeito de cada parâmetro:** não possui parâmetros.
- **Resultado esperado:** três imagens em cinza; pixels claros têm intensidade alta naquele canal.
- **Pergunta provável + resposta curta:** *Por que a ordem interna é BGR?* É a ordem padrão de canais do OpenCV; a decomposição identifica explicitamente cada canal.

## Transformação

### Equalização de histograma

- **O que faz:** redistribui as intensidades de uma imagem em cinza para ampliar o contraste.
- **Fórmula/ideia:** usa a distribuição acumulada: `s = round(255 · CDF(r))`.
- **Efeito de cada parâmetro:** não possui parâmetros.
- **Resultado esperado:** contraste mais espalhado, histogramas antes/depois e médias da imagem.
- **Pergunta provável + resposta curta:** *O que representa a CDF?* A fração acumulada de pixels com intensidade menor ou igual a `r`.

### Fatiamento por intensidade

- **O que faz:** destaca uma faixa de intensidades.
- **Fórmula/ideia:** para `A ≤ r ≤ B`, gera branco; fora da faixa preserva `r` ou gera zero.
- **Efeito de cada parâmetro:** `a` define o início e `b` o fim da faixa; `keep_background` escolhe entre manter ou zerar o fundo.
- **Resultado esperado:** a faixa selecionada fica branca; a área restante conserva os tons originais ou fica preta.
- **Pergunta provável + resposta curta:** *O que acontece se A for maior que B?* A operação ordena os limites e usa a faixa entre eles.

### Limiarização

- **O que faz:** converte a imagem em uma imagem binária.
- **Fórmula/ideia:** `s = 255` se `r > k`; caso contrário, `s = 0`.
- **Efeito de cada parâmetro:** `k` define o limiar; valores maiores deixam menos pixels brancos.
- **Resultado esperado:** apenas preto e branco, separando regiões claras das escuras.
- **Pergunta provável + resposta curta:** *Um pixel igual ao limiar fica branco?* Não; a condição é estritamente maior que `k`.

### Transformação de potência

- **O que faz:** ajusta brilho e contraste por uma curva de potência.
- **Fórmula/ideia:** `s = c · r^γ`, com `r` normalizado entre 0 e 1.
- **Efeito de cada parâmetro:** `gain` (`c`) e `gamma` (`γ`) variam de 0,01 a 10, com passo 0,01. O ganho altera a saturação; gama abaixo de 1 clareia e acima de 1 escurece.
- **Resultado esperado:** tons escuros ou claros se expandem conforme a gama, sem alterar a geometria.
- **Pergunta provável + resposta curta:** *Por que normalizar r?* Para aplicar a potência em uma escala de 0 a 1 e depois converter de volta para 0–255.

### Transformação logarítmica

- **O que faz:** expande os tons escuros e comprime os claros.
- **Fórmula/ideia:** `s = c · log(1 + r)`, com escala `255/log(256)` para ganho unitário.
- **Efeito de cada parâmetro:** `gain` (`c`) varia de 0,01 a 10, com passo 0,01; valores maiores clareiam e podem saturar os tons claros.
- **Resultado esperado:** detalhes em regiões escuras ficam mais visíveis.
- **Pergunta provável + resposta curta:** *Por que a transformação log ajuda em regiões escuras?* A inclinação da curva é maior para intensidades pequenas.

## Filtros espaciais

### Gradiente de Sobel

- **O que faz:** detecta bordas usando derivadas nas direções horizontal e vertical.
- **Fórmula/ideia:** calcula `Gx`, `Gy` e `M = √(Gx² + Gy²)`; imagens coloridas são convertidas para cinza.
- **Efeito de cada parâmetro:** `ksize` escolhe o kernel (3, 5 ou 7); kernels maiores usam uma vizinhança maior.
- **Resultado esperado:** magnitude com bordas claras e interior homogêneo escuro; Gx e Gy aparecem como imagens acessórias.
- **Pergunta provável + resposta curta:** *O que significa uma magnitude alta?* Uma variação local forte de intensidade, típica de uma borda.

### Máscara de aguçamento

- **O que faz:** realça detalhes e bordas ao adicionar o componente de alta frequência.
- **Fórmula/ideia:** `g = f + w · (f − suavizada)`.
- **Efeito de cada parâmetro:** `ksize` é ímpar de 1 a 51; `weight` (`w`) varia de 0 a 10 e `sigma` de 0 a 10, ambos com passo 0,01. Sigma zero seleciona o valor automático.
- **Resultado esperado:** detalhes ficam mais nítidos; peso excessivo pode produzir halos e amplificar ruído.
- **Pergunta provável + resposta curta:** *Por que pesos altos geram halos?* A diferença entre imagem e versão suavizada é amplificada demais perto das bordas.

### Máximo

- **O que faz:** aplica o máximo da vizinhança em cada pixel.
- **Fórmula/ideia:** operação morfológica de dilatação com elemento retangular.
- **Efeito de cada parâmetro:** `ksize` é ímpar de 1 a 51; janelas maiores expandem mais as regiões claras.
- **Resultado esperado:** áreas claras e pontos brilhantes aumentam, enquanto detalhes escuros diminuem.
- **Pergunta provável + resposta curta:** *Por que o nome máximo?* Cada pixel de saída recebe o maior valor encontrado na janela.

### Média gaussiana

- **O que faz:** suaviza a imagem com uma média ponderada.
- **Fórmula/ideia:** convolução com kernel gaussiano; pixels próximos ao centro recebem mais peso.
- **Efeito de cada parâmetro:** `ksize` é ímpar de 1 a 51; `sigma` varia de 0 a 10, com passo 0,01, e zero usa o valor automático.
- **Resultado esperado:** ruído e detalhes finos são atenuados; kernels maiores suavizam áreas maiores.
- **Pergunta provável + resposta curta:** *Por que não é uma média uniforme?* A Gaussiana dá maior peso aos pixels próximos do centro.

### Mediana

- **O que faz:** substitui cada pixel pela mediana da vizinhança.
- **Fórmula/ideia:** filtro não linear de ordem estatística.
- **Efeito de cada parâmetro:** `ksize` é ímpar de 1 a 51; janelas maiores removem mais ruído, mas podem apagar detalhes.
- **Resultado esperado:** ruído sal e pimenta diminui mantendo bordas melhor que uma média.
- **Pergunta provável + resposta curta:** *Por que a mediana preserva bordas?* Ela escolhe um valor real da vizinhança, sem misturar os dois lados da borda como uma média.

### Mediana adaptativa

- **O que faz:** escolhe uma janela localmente para remover impulsos e preservar detalhes.
- **Fórmula/ideia:** aumenta a janela até `zmin < zmed < zmax`; então preserva `zxy` se estiver entre os extremos, caso contrário usa `zmed`.
- **Efeito de cada parâmetro:** `max_ksize` varia de 3 a 51, sempre ímpar; limites maiores tratam densidades de ruído maiores, com mais custo.
- **Resultado esperado:** impulsos são substituídos por medianas locais e áreas sem ruído permanecem mais preservadas.
- **Pergunta provável + resposta curta:** *Por que a janela cresce?* Para encontrar uma mediana válida quando a vizinhança pequena também está contaminada.

### Mínimo

- **O que faz:** aplica o menor valor da vizinhança em cada pixel.
- **Fórmula/ideia:** operação morfológica de erosão com elemento retangular.
- **Efeito de cada parâmetro:** `ksize` é ímpar de 1 a 51; janelas maiores reduzem mais regiões claras.
- **Resultado esperado:** regiões claras encolhem e a imagem tende a escurecer.
- **Pergunta provável + resposta curta:** *Qual a relação com erosão?* A erosão em escala de cinza seleciona o mínimo local.

### Realce por Laplaciano

- **O que faz:** realça detalhes usando a segunda derivada espacial.
- **Fórmula/ideia:** `g = f − c · ∇²f`; o Laplaciano é normalizado para a escala do kernel 3×3.
- **Efeito de cada parâmetro:** `ksize` é ímpar de 3 a 51; `weight` (`c`) varia de 0 a 5, com passo 0,01.
- **Resultado esperado:** bordas e detalhes ficam mais nítidos; uma imagem acessória mostra o Laplaciano reescalado por min-máx para [0, 255].
- **Pergunta provável + resposta curta:** *Por que subtrair o Laplaciano?* O kernel usado tem centro negativo, e a subtração produz o realce desejado.

## Frequência

### Passa-alta Butterworth

- **O que faz:** preserva mudanças rápidas e atenua componentes suaves.
- **Fórmula/ideia:** `H = 1 − 1/(1 + (D/D0)^(2n))`.
- **Efeito de cada parâmetro:** `d0` define a frequência de corte; `order` (`n`) varia de 1 a 20 e controla a inclinação. Ordens maiores tornam o corte mais abrupto.
- **Resultado esperado:** bordas e detalhes são realçados; o resultado principal satura valores negativos e uma imagem acessória mostra a versão ajustada.
- **Pergunta provável + resposta curta:** *O que muda ao aumentar a ordem?* O corte fica mais abrupto e pode aumentar ringing.

### Passa-alta gaussiano

- **O que faz:** atenua baixas frequências e destaca bordas sem uma transição abrupta.
- **Fórmula/ideia:** `H = 1 − exp(−D²/(2D0²))`.
- **Efeito de cada parâmetro:** `d0` altera a escala de corte; aumentar D0 deixa mais componentes de baixa frequência serem rejeitadas pelo passa-alta.
- **Resultado esperado:** áreas uniformes ficam escuras e bordas/detalhes aparecem; a saída ajustada também exibe valores negativos.
- **Pergunta provável + resposta curta:** *Por que o filtro gaussiano tende a não gerar ringing?* Sua resposta em frequência tem uma transição suave.

### Passa-baixa Butterworth

- **O que faz:** atenua altas frequências para suavizar a imagem.
- **Fórmula/ideia:** `H = 1/(1 + (D/D0)^(2n))`.
- **Efeito de cada parâmetro:** `d0` define a frequência de corte; `order` varia de 1 a 20 e controla quão abrupta é a transição.
- **Resultado esperado:** ruído e detalhes finos diminuem; ordens maiores podem produzir ringing mais visível.
- **Pergunta provável + resposta curta:** *Qual o efeito de D0 maior?* Mais frequências passam, então a imagem fica menos suavizada.

### Passa-baixa gaussiano

- **O que faz:** suaviza a imagem atenuando altas frequências.
- **Fórmula/ideia:** `H = exp(−D²/(2D0²))`.
- **Efeito de cada parâmetro:** `d0` controla a frequência de corte; valores maiores preservam mais detalhes.
- **Resultado esperado:** ruído de alta frequência diminui sem uma transição abrupta; o preenchimento com zeros pode escurecer bordas.
- **Pergunta provável + resposta curta:** *O que acontece com D0 muito grande?* A transferência se aproxima de 1 e o resultado fica próximo da imagem original.

## Ruído

### Ruído gaussiano

- **O que faz:** adiciona ruído aleatório normalmente distribuído.
- **Fórmula/ideia:** `g(x,y) = f(x,y) + η(x,y)`, com `η ~ N(μ, σ²)`; a saída é saturada em [0, 255].
- **Efeito de cada parâmetro:** `sigma` varia de 0 a 255 e `mean` de −255 a 255, ambos com passo 0,1. Sigma controla a intensidade; a média desloca o ruído.
- **Resultado esperado:** granulação aleatória; a interface informa média e desvio padrão do ruído efetivo.
- **Pergunta provável + resposta curta:** *O que significa sigma?* É o desvio padrão da distribuição, que controla a dispersão dos valores de ruído.

### Ruído sal

- **O que faz:** substitui pixels escolhidos aleatoriamente por branco.
- **Fórmula/ideia:** cada pixel selecionado recebe intensidade 255.
- **Efeito de cada parâmetro:** `density` varia de 0 a 1, com passo 0,001, e define a fração de pixels afetados.
- **Resultado esperado:** pontos brancos aleatórios; em cor, o pixel inteiro fica branco.
- **Pergunta provável + resposta curta:** *Qual é o valor do sal?* 255, o máximo da faixa de 8 bits.

### Ruído pimenta

- **O que faz:** substitui pixels escolhidos aleatoriamente por preto.
- **Fórmula/ideia:** cada pixel selecionado recebe intensidade 0.
- **Efeito de cada parâmetro:** `density` varia de 0 a 1, com passo 0,001, e define a fração de pixels afetados.
- **Resultado esperado:** pontos pretos aleatórios; em cor, o pixel inteiro fica preto.
- **Pergunta provável + resposta curta:** *Qual é o valor da pimenta?* 0, o mínimo da faixa de 8 bits.

### Ruído sal e pimenta

- **O que faz:** substitui pixels por impulsos brancos ou pretos.
- **Fórmula/ideia:** seleciona uma fração determinada por `density` e divide os impulsos entre 255 e 0.
- **Efeito de cada parâmetro:** `density` varia de 0 a 1, com passo 0,001; `salt_ratio` varia de 0 a 1, com passo 0,01, e define a proporção de sal.
- **Resultado esperado:** pontos claros e escuros; a interface informa a quantidade de cada tipo.
- **Pergunta provável + resposta curta:** *O que significa proporção de sal 0,5?* Metade dos pixels afetados recebe 255 e a outra metade recebe 0, em média.
