# Modelagem térmica de CPU com ruído, ADC e controle digital

## Visão geral

Este projeto contém dois estudos complementares, implementados em Python:

- [`simulacao.py`](simulacao.py) modela a temperatura de uma CPU simplificada e a cadeia de medição com sensor, ruído e conversor analógico-digital (A/D ou ADC). Não implementa controlador nem realimentação.
- [`simulacao_pid.py`](simulacao_pid.py) reutiliza a mesma planta térmica e a cadeia de medição, acrescentando controle digital P, PI e PID, saturação do atuador, anti-windup e análise da influência do período de amostragem.

Os dois scripts são simulações matemáticas, não controlam uma CPU ou um circuito real. O modelo térmico é de primeira ordem e representa a CPU por um único nó térmico equivalente.

## Planta térmica comum

A potência dissipada pela CPU é tratada como uma entrada térmica. O nó armazena energia e perde calor para um ambiente de temperatura constante. Definindo a elevação de temperatura como $\theta(t)=T(t)-T_a$, o balanço de energia é:

$$
C_{\mathrm{th}}\frac{d\theta(t)}{dt}+\frac{\theta(t)}{R_{\mathrm{th}}}=P(t).
$$

A função de transferência contínua entre potência e elevação de temperatura é:

$$
G(s)=\frac{\Theta(s)}{P(s)}
=\frac{R_{\mathrm{th}}}{R_{\mathrm{th}}C_{\mathrm{th}}s+1}
$$

Parâmetros nominais comuns aos dois scripts:

| Parâmetro            |      Valor | Significado                                     |
| --------------------- | ---------: | ----------------------------------------------- |
| $R_{\mathrm{th}}$            | 0,30 °C/W | Resistência térmica entre o nó e o ambiente. |
| $C_{\mathrm{th}}$            |   50 J/°C | Capacitância térmica equivalente.             |
| $T_a$               |     25 °C | Temperatura ambiente.                           |
| $P$                 |      100 W | Potência dissipada nominal.                    |
| $\tau=R_{\mathrm{th}}C_{\mathrm{th}}$ |       15 s | Constante de tempo da planta.                   |

O modelo contínuo tem polo em $-1/\tau\approx-0{,}0667\ \text{s}^{-1}$, não tem zeros finitos e é estável. Com 100 W constantes, a elevação de temperatura em regime é $R_{\mathrm{th}}P=30\ \text{°C}$, resultando em temperatura absoluta de 55 °C.

O primeiro script analisa as respostas contínuas ao impulso e a degraus e compara os resultados numéricos com as soluções analíticas. O segundo discretiza a mesma planta pelo método de retenção de ordem zero (ZOH), para executar uma simulação de controle digital.

## Figuras da planta e da malha de controle

As imagens abaixo são figuras já geradas pelos scripts, não esquemáticos novos:

**Planta térmica (`figuras/01_sistema.png`):**

![Diagrama da planta térmica do modelo original](figuras/01_sistema.png)

**Malha fechada do controle digital (`figuras_pid/01_malha_fechada.png`):**

![Diagrama da malha fechada com controlador, atuador, planta e aquisição](figuras_pid/01_malha_fechada.png)

## Sensor, ruído e conversor A/D

Os dois scripts usam a mesma cadeia de aquisição idealizada:

### Sensor

O sensor é modelado linearmente com sensibilidade de 10 mV/°C, inspirada no LM35:

$$
V_{\mathrm{sensor}}=0{,}010\,T
$$

com $T$ em °C. Não são simulados offset, tolerância, dinâmica ou não linearidades de um sensor físico.

### Ruído

É adicionado ruído gaussiano de média zero, com desvio-padrão equivalente de 0,20 °C. A semente pseudoaleatória é 42 para permitir a reprodução das simulações.

Em `simulacao.py`, o ruído é adicionado à tensão do sensor antes da conversão. Em `simulacao_pid.py`, uma amostra de ruído em °C é gerada para cada instante de amostragem e afeta a leitura que retorna ao controlador. Os cenários realistas usam a mesma sequência de ruído para comparar os controladores sob as mesmas condições.

### ADC

O conversor é unipolar, de 10 bits, com faixa de 0 a 5 V:

- 1024 níveis e códigos de 0 a 1023;
- passo de $5/1024\approx4{,}883\ \text{mV}$;
- resolução equivalente de aproximadamente 0,4883 °C por nível com o sensor adotado.

A tensão de entrada é quantizada com `floor` e o código é limitado à faixa do conversor. A temperatura reconstruída é obtida a partir do código digital. Essa quantização por truncamento pode introduzir viés; o erro total da medição também depende do ruído.

## Controle digital em `simulacao_pid.py`

### Discretização da planta

O período de amostragem nominal é $T_s=1\ \text{s}$. A planta contínua é discretizada por ZOH. Com os parâmetros nominais:

$$
a=e^{-T_s/\tau}\approx0{,}935507,\qquad
b=R_{\mathrm{th}}(1-a)\approx0{,}019348.
$$

A atualização da elevação de temperatura é:

$$
\theta[k+1]=a\theta[k]+b\big(P-u[k]\big),
$$

em que $P$ é a potência térmica dissipada e $u[k]$ é a potência de resfriamento removida pelo atuador. A função de transferência discreta é $G(z)=b/(z-a)$. A planta discretizada é estável quando seu polo está dentro do círculo unitário.

A simulação PID dura 150 s, com 151 amostras. A referência é $T_{\mathrm{ref}}=45\ \text{°C}$, equivalente a uma elevação de 20 °C acima do ambiente. A potência de 100 W é tratada como perturbação térmica.

### Leis de controle e ganhos

O erro é calculado como temperatura medida menos referência, $e[k]=y[k]-T_{\mathrm{ref}}$. Assim, quando a temperatura está acima da referência, o erro positivo aumenta a potência de resfriamento. Os três controladores usam:

| Controlador | $K_p$ (W/°C) | $K_i$ (W/(°C·s)) | $K_d$ (W·s/°C) |
| ----------- | --------------: | -------------------: | -----------------: |
| P           |             5,0 |                    0 |                  0 |
| PI          |             5,0 |                  0,6 |                  0 |
| PID         |             5,0 |                  0,6 |                5,0 |

O termo integral acumula o erro amostrado. A derivada é calculada sobre a medição de temperatura, evitando o impulso derivativo causado por uma mudança instantânea da referência. O caso PID realista também é executado com filtro discreto da derivada:

$$
d_f[k]=\alpha d_f[k-1]+(1-\alpha)\frac{y[k]-y[k-1]}{T_s},
\qquad \alpha=0{,}8.
$$

Com derivada filtrada, a contribuição derivativa fica menos sensível a variações rápidas causadas por ruído e quantização. O caso ideal PID usa derivada sem filtro; os casos realistas incluem PID com derivada bruta e filtrada.

### Dois cenários de malha fechada

1. **Linear ideal:** sem ruído, ADC ou saturação. P, PI e PID são comparados com a malha aberta. As respostas são validadas contra a simulação das funções de transferência em $z$ com `scipy.signal.dlsim`. Como não há limites físicos para o sinal de controle, $u$ pode ser negativo — o que equivaleria a aquecer, não a resfriar.
2. **Realista:** usa a temperatura digitalizada pelo sensor e ADC no cálculo do erro; limita o atuador a $0\leq u\leq80\ \text{W}$; e aplica anti-windup por integração condicional. Quando a saída satura no mesmo sentido do erro, a atualização do integrador é suspensa para evitar seu acúmulo excessivo.

O atuador é um modelo abstrato de remoção de calor; não representa um ventilador ou outro componente físico específico.

### Resultados nominais registrados

No cenário linear ideal, os resultados de [`resultados_pid.txt`](resultados_pid.txt) incluem:

| Caso         | Temperatura final | Erro em regime | Sobressinal | Acomodação a 2% |
| ------------ | ----------------: | -------------: | ----------: | ----------------: |
| Malha aberta |            55 °C |        +10 °C |          0% |              59 s |
| P            |            49 °C |         +4 °C |          0% |              23 s |
| PI           |            45 °C |          0 °C |      30,27% |              45 s |
| PID          |            45 °C |          0 °C |      30,52% |              47 s |

No cenário realista, as médias são calculadas no intervalo $t\geq100\ \text{s}$. Os valores abaixo são específicos dos parâmetros e da sequência de ruído deste projeto:

| Caso                   | Temperatura média | Erro médio | Desvio-padrão da temperatura | Resfriamento médio |
| ---------------------- | -----------------: | ----------: | ----------------------------: | ------------------: |
| P                      |          49,16 °C |   +4,16 °C |                     0,033 °C |             19,52 W |
| PI                     |          45,29 °C |   +0,29 °C |                     0,045 °C |             32,42 W |
| PID, derivada bruta    |          45,27 °C |   +0,27 °C |                     0,057 °C |             32,56 W |
| PID, derivada filtrada |          45,26 °C |   +0,26 °C |                     0,064 °C |             32,58 W |

No cenário ideal, P mantém erro de regime porque não tem ação integral. PI e PID eliminam esse erro, mas apresentam sobressinal nos ganhos escolhidos. No cenário realista, a leitura quantizada, o ruído e a saturação modificam as respostas e os indicadores. Esses resultados ilustram uma configuração específica; não são uma otimização ou garantia de desempenho para um sistema físico.

O script também verifica a estabilidade pelas raízes da equação característica em $z$: os polos de malha fechada nominais estão dentro do círculo unitário. A análise do período de amostragem mostra que ganhos estáveis em $T_s=1\ \text{s}$ não são necessariamente estáveis para qualquer período: por exemplo, PI e PID ficam instáveis no relatório para $T_s=20\ \text{s}$, e os três controladores para $T_s=40\ \text{s}$.

## Experimentos de `simulacao.py`

O script sem controlador usa 2401 amostras entre 0 e 120 s (passo de 0,05 s) e:

1. calcula respostas ao impulso, ao degrau unitário e ao degrau de 100 W;
2. compara as respostas numéricas e analíticas, com tolerância máxima de $10^{-9}$;
3. verifica o polo e a ausência de zeros finitos;
4. calcula tempos de subida de 10% a 90% e acomodação a 2%;
5. simula sensor, ruído e ADC e calcula os erros RMS, absoluto médio e absoluto máximo;
6. varia resistência térmica, capacitância térmica e potência, alterando um parâmetro por vez.

## Figuras geradas

Cada script salva as figuras em PNG e PDF na pasta correspondente. Os nomes abaixo referem-se à parte do nome compartilhada pelos dois formatos.

### `figuras/` — modelo térmico e aquisição

| Figura                 | Conteúdo                                                           |
| ---------------------- | ------------------------------------------------------------------- |
| `01_sistema`         | Diagrama da CPU, nó térmico e ambiente.                           |
| `02_polos_zeros`     | Polo e zeros finitos do modelo contínuo.                           |
| `03_impulso`         | Resposta ao impulso numérica e analítica.                         |
| `04_degrau_unitario` | Resposta ao degrau unitário e indicadores transitórios.           |
| `05_degrau_100w`     | Temperatura absoluta para potência de 100 W.                       |
| `06_sensibilidade`   | Variação da resposta com resistência, capacitância e potência. |
| `07_aquisicao_ad`    | Temperatura simulada e leitura após ruído e ADC.                  |
| `08_erro_aquisicao`  | Erro entre leitura digitalizada e temperatura do modelo.            |

### `figuras_pid/` — controle digital

| Figura                      | Conteúdo                                                      |
| --------------------------- | -------------------------------------------------------------- |
| `01_malha_fechada`        | Diagrama de blocos da malha fechada.                           |
| `02_plano_z`              | Polos da planta e das malhas P, PI e PID no plano $z$.       |
| `03_degrau_discreto`      | Resposta discreta ao degrau e comparação com a contínua.    |
| `04_comparacao_linear`    | Temperatura em malha aberta e malha fechada ideal.             |
| `05_controle_linear`      | Sinais de controle no caso linear ideal.                       |
| `06_realista_temperatura` | Temperaturas com ADC, ruído, saturação e anti-windup.       |
| `07_realista_controle`    | Sinais de controle do caso realista e ampliação em regime.   |
| `08_sensibilidade_ts`     | Maior módulo dos polos em função do período de amostragem. |

## Requisitos e execução

Requisitos: Python, NumPy, SciPy e Matplotlib. As versões fixadas estão em [`requirements.txt`](requirements.txt). No Windows, na raiz do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python simulacao.py
python simulacao_pid.py
```

Se a política de execução do PowerShell impedir a ativação do ambiente virtual:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe simulacao.py
.\.venv\Scripts\python.exe simulacao_pid.py
```

Os scripts usam o backend `Agg` do Matplotlib e geram as figuras sem abrir janelas gráficas.

## Arquivos de saída

- `simulacao.py` atualiza `figuras/` e `resultados.txt`. O relatório contém a validação e a análise de sensibilidade; as métricas da aquisição são mostradas no console.
- `simulacao_pid.py` atualiza `figuras_pid/` e `resultados_pid.txt`. O relatório contém os parâmetros discretos, polos, resultados ideais e realistas e análise do período de amostragem.

## Diferenças entre os scripts

| Aspecto                     | `simulacao.py`                                                  | `simulacao_pid.py`                                                                               |
| --------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Objetivo                    | Analisar a planta térmica e a cadeia de aquisição.             | Controlar a temperatura simulada e avaliar malhas P, PI e PID.                                     |
| Modelo temporal             | Planta contínua; respostas amostradas para cálculo e gráficos. | Planta discretizada por ZOH, com atualização a cada $T_s=1\ \text{s}$.                         |
| Controlador                 | Não implementado; potência é uma entrada definida.             | P, PI e PID discretos com ganhos fixos.                                                            |
| Realimentação             | Não há.                                                         | A temperatura medida/digitalizada retorna ao cálculo do erro.                                     |
| Atuador                     | Não modelado.                                                    | Potência de resfriamento limitada a 0–80 W no cenário realista.                                 |
| Ruído e ADC                | Afetam a leitura e o erro de aquisição, sem afetar a planta.    | Afetam a medição usada pelo controlador no cenário realista.                                    |
| Não idealidades adicionais | Ruído e quantização.                                           | Ruído, quantização, saturação do atuador e anti-windup; também compara um caso linear ideal. |
| Sensibilidade               | Varia $R_{\mathrm{th}}$, $C_{\mathrm{th}}$ e potência.                         | Varia $T_s$ e observa o maior módulo dos polos.                                                 |
| Saídas                     | `figuras/` e `resultados.txt`.                                | `figuras_pid/` e `resultados_pid.txt`.                                                         |

Em resumo, `simulacao.py` descreve e valida o comportamento térmico e a medição sem controle. `simulacao_pid.py` acrescenta uma malha fechada digital e permite comparar como P, PI e PID seguem a referência sob modelos ideais e com limitações de medição e atuador.
