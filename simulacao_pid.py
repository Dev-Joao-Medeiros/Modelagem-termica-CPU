"""Controle digital (P, PI e PID) do modelo térmico de primeira ordem da CPU.

Etapas: discretização da planta (ZOH), função de transferência em Z, polos e
zeros, resposta ao degrau em tempo discreto, estabilidade e comparação entre
malha aberta e malha fechada com P, PI e PID.

Duas simulações em malha fechada:
  1) Linear ideal (sem ruído, sem ADC, sem saturação): validada contra a
     solução por função de transferência em Z (dlsim).
  2) Realista: sensor LM35 + ruído + ADC de 10 bits + saturação do atuador
     + anti-windup, reaproveitando a cadeia de aquisição de simulacao.py.

Execute: python simulacao_pid.py (dependências em requirements.txt).
Saídas: pasta figuras_pid/ e arquivo resultados_pid.txt.
"""

from pathlib import Path

import matplotlib
import numpy as np
from scipy import signal

# Configura o backend antes de importar pyplot, permitindo execução sem GUI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# ---------------------------------------------------------------------------
# Parâmetros da planta (os mesmos do modelo em simulacao.py)
# ---------------------------------------------------------------------------
R = 0.30      # Resistência térmica (°C/W)
C = 50.0      # Capacitância térmica (J/°C)
TA = 25.0     # Temperatura ambiente (°C)
P = 100.0     # Potência dissipada pela CPU, tratada como perturbação (W)
TAU = R * C   # Constante de tempo (s)

# ---------------------------------------------------------------------------
# Parâmetros do controle digital
# ---------------------------------------------------------------------------
TS = 1.0                # Período de amostragem (s)
TEMPO_FINAL = 150.0     # Duração da simulação (s)
T_REF = 45.0            # Temperatura de referência (°C)
THETA_REF = T_REF - TA  # Elevação de referência (°C)
U_MAX = 80.0            # Potência máxima removida pelo atuador (W)
ALFA_DERIV = 0.8        # Polo do filtro da derivada (0 = sem filtro)

# Ganhos (Kp em W/°C, Ki em W/(°C·s), Kd em W·s/°C)
GANHOS = {
    "P": (5.0, 0.0, 0.0),
    "PI": (5.0, 0.6, 0.0),
    "PID": (5.0, 0.6, 5.0),
}

# Cadeia de aquisição (idêntica a simulacao.py)
SENSIBILIDADE_SENSOR = 0.010   # V/°C
VREF_ADC = 5.0                 # V
BITS_ADC = 10
NIVEIS_ADC = 2 ** BITS_ADC
PASSO_ADC = VREF_ADC / NIVEIS_ADC
RUIDO_SIGMA = 0.20             # °C
SEMENTE_RUIDO = 42

TOLERANCIA_ERRO = 1e-9

N = int(round(TEMPO_FINAL / TS)) + 1
T_VET = np.arange(N) * TS

OUT = Path(__file__).resolve().parent / "figuras_pid"
COR_PRINCIPAL = "0.15"
COR_ANALITICA = "0.55"
ESTILOS = {
    "Malha aberta": ("0.55", "-", 1.6),
    "P": ("0.15", "--", 1.5),
    "PI": ("0.15", "-", 1.8),
    "PID": ("0.45", "-.", 1.8),
}


# ---------------------------------------------------------------------------
# Utilitários de figura (mesmo padrão de simulacao.py)
# ---------------------------------------------------------------------------
def configurar_graficos():
    """Define a aparência dos gráficos e cria a pasta de saída."""
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "figure.dpi": 160,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
    })


def save(fig, name):
    """Exporta uma figura em PDF e PNG e libera seus recursos."""
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(
        OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.08,
    )
    plt.close(fig)


def axis(size=(6.2, 2.9)):
    """Cria uma figura com a configuração de eixos do artigo."""
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.grid(alpha=0.22)
    return fig, ax


# ---------------------------------------------------------------------------
# Planta no domínio Z
# ---------------------------------------------------------------------------
def planta_discreta():
    """Discretiza G(s) = R/(tau*s + 1) por ZOH e confere com a forma fechada.

    G(z) = b/(z - a), com a = exp(-Ts/tau) e b = R*(1 - a).
    A função é estritamente própria (zero em infinito); em potências de z^-1
    equivale a G = b z^-1 / (1 - a z^-1), com zero em z = 0.
    """
    num_d, den_d, _ = signal.cont2discrete(([R], [TAU, 1]), TS, method="zoh")
    b = float(np.ravel(num_d)[-1])
    a = -float(np.ravel(den_d)[-1])

    a_ref = np.exp(-TS / TAU)
    b_ref = R * (1.0 - a_ref)
    assert abs(a - a_ref) < 1e-12 and abs(b - b_ref) < 1e-12
    assert abs(a) < 1.0  # polo dentro do círculo unitário
    return a, b


def degrau_discreto(a, b):
    """Resposta ao degrau de 1 W: numérica (dstep) x analítica x contínua."""
    k = np.arange(N)
    _, (numerica,) = signal.dstep(([b], [1.0, -a], TS), n=N)
    numerica = np.ravel(numerica)
    analitica = R * (1.0 - a ** k)            # theta[k] = K (1 - a^k)
    continua = R * (1.0 - np.exp(-T_VET / TAU))  # ZOH é exato nas amostras

    erro_dstep = np.max(np.abs(numerica - analitica))
    erro_continua = np.max(np.abs(continua - analitica))
    assert erro_dstep < TOLERANCIA_ERRO and erro_continua < TOLERANCIA_ERRO
    return analitica, erro_dstep, erro_continua


# ---------------------------------------------------------------------------
# Controlador digital em Z
# ---------------------------------------------------------------------------
def controlador_tf(kp, ki, kd, ts):
    """Retorna (n_pi, n_c, d_c) do controlador C(z) = n_c/d_c.

    Integral retangular (u_I[k] = Ki*Ts*soma e[j], j<=k):
        C_PI(z) = Kp + Ki*Ts*z/(z - 1)
    Derivada sobre a medição, sem chute inicial:
        C_D(z)  = Kd*(z - 1)/(Ts*z)
    n_pi é o numerador da parte que atua sobre o erro (usado na referência);
    n_c inclui também a derivada (usado na malha).
    """
    if ki == 0 and kd == 0:
        n = np.array([kp], dtype=float)
        return n, n, np.array([1.0])
    if kd == 0:
        n = np.array([kp + ki * ts, -kp], dtype=float)
        return n, n, np.array([1.0, -1.0])
    n_pi = np.polyadd(kp * ts * np.array([1.0, -1.0, 0.0]),
                      ki * ts ** 2 * np.array([1.0, 0.0, 0.0]))
    n_d = kd * np.polymul([1.0, -1.0], [1.0, -1.0])
    n_c = np.polyadd(n_pi, n_d)
    d_c = ts * np.array([1.0, -1.0, 0.0])
    return n_pi, n_c, d_c


def malha_fechada(a, b, ctrl):
    """Funções de malha fechada para theta = T - Ta, com u = C (theta - ref).

    theta = [b N_pi * ref + b D_c * P] / [(z - a) D_c + b N_c]
    Retorna (num_ref, num_dist, den).
    """
    n_pi, n_c, d_c = ctrl
    den = np.polyadd(np.polymul([1.0, -a], d_c), b * n_c)
    return b * n_pi, b * d_c, den


def parametros_equivalentes(polos):
    """Converte polos em Z para parâmetros contínuos equivalentes (s = ln z/Ts)."""
    texto = []
    for p in polos:
        if abs(p) < 1e-9:
            texto.append("polo em z = 0 (atraso de uma amostra da derivada)")
            continue
        s = np.log(complex(p)) / TS
        if p.imag > 1e-9:
            wn = abs(s)
            zeta = -s.real / wn
            texto.append(
                f"par complexo |z| = {abs(p):.4f}: wn = {wn:.4f} rad/s, "
                f"zeta = {zeta:.3f}"
            )
        elif p.imag >= -1e-9:
            if p.real > 0:
                texto.append(
                    f"polo real z = {p.real:.4f}: tau equivalente = "
                    f"{-TS / np.log(p.real):.2f} s"
                )
            else:
                texto.append(f"polo real negativo z = {p.real:.4f} (alternante)")
    return texto


# ---------------------------------------------------------------------------
# Aquisição (sensor + ruído + ADC) e laço de controle
# ---------------------------------------------------------------------------
def ler_adc(temperatura, ruido_c):
    """Sensor linear de 10 mV/°C, ruído aditivo e ADC unipolar de 10 bits.

    A quantização por floor, como em simulacao.py, introduz viés médio de
    -0,5 LSB (cerca de -0,24 °C) na leitura.
    """
    tensao = SENSIBILIDADE_SENSOR * (temperatura + ruido_c)
    codigo = int(np.clip(np.floor(tensao / PASSO_ADC), 0, NIVEIS_ADC - 1))
    return codigo * PASSO_ADC / SENSIBILIDADE_SENSOR


def simular_malha(kp, ki, kd, a, b, realista=False, ruido=None, alfa=0.0):
    """Simula o laço fechado: theta[k+1] = a theta[k] + b (P - u[k]).

    u[k] = Kp e[k] + Ki Ts soma(e) + Kd * (derivada filtrada de y), com
    e = y - T_ref (ação reversa: temperatura alta gera mais remoção de calor).
    No modo realista, y vem do ADC, u é saturado em [0, U_MAX] e a integral
    é congelada quando saturar no mesmo sentido do erro (anti-windup).
    """
    theta = np.zeros(N)
    u = np.zeros(N)
    y = np.zeros(N)
    soma = 0.0
    y_ant = None
    d_f = 0.0

    for k in range(N):
        y_k = TA + theta[k]
        if realista:
            y_k = ler_adc(y_k, ruido[k])
        y[k] = y_k
        if y_ant is None:
            y_ant = y_k                      # sem chute derivativo em k = 0

        e = y_k - T_REF
        soma_nova = soma + e
        d_f = alfa * d_f + (1.0 - alfa) * (y_k - y_ant) / TS
        u_bruto = kp * e + ki * TS * soma_nova + kd * d_f

        if realista:
            u_k = min(max(u_bruto, 0.0), U_MAX)
            if u_k != u_bruto and (u_bruto - u_k) * e > 0:
                soma_nova = soma             # anti-windup (integração condicional)
        else:
            u_k = u_bruto

        soma = soma_nova
        u[k] = u_k
        y_ant = y_k
        if k < N - 1:
            theta[k + 1] = a * theta[k] + b * (P - u_k)
    return theta, u, y


def indicadores(theta):
    """Sobressinal, pico, acomodação (2%) e erro em regime de uma resposta."""
    final = theta[-1]
    mp = max(0.0, (theta.max() - final) / abs(final - theta[0]) * 100.0)
    tp = T_VET[int(np.argmax(theta))] if mp > 1e-9 else None
    fora = np.where(np.abs(theta - final) > 0.02 * abs(final))[0]
    ts = (fora[-1] + 1) * TS if fora.size else 0.0
    return {
        "final": TA + final,
        "erro": TA + final - T_REF,
        "mp": mp,
        "tp": tp,
        "ts": ts,
    }


# ---------------------------------------------------------------------------
# Simulações
# ---------------------------------------------------------------------------
def simular_linear(a, b):
    """Malha aberta e malha fechada ideais, validadas por dlsim."""
    k = np.arange(N)
    resp = {"Malha aberta": (R * P * (1.0 - a ** k), None, None)}
    polos = {}
    erros = {}

    for nome, (kp, ki, kd) in GANHOS.items():
        ctrl = controlador_tf(kp, ki, kd, TS)
        num_ref, num_dist, den = malha_fechada(a, b, ctrl)

        theta, u, _ = simular_malha(kp, ki, kd, a, b)

        _, y_ref = signal.dlsim((num_ref, den, TS), np.full(N, THETA_REF))
        _, y_dist = signal.dlsim((num_dist, den, TS), np.full(N, P))
        teorico = np.ravel(y_ref) + np.ravel(y_dist)

        erros[nome] = np.max(np.abs(theta - teorico))
        assert erros[nome] < TOLERANCIA_ERRO

        raizes = np.roots(den)
        assert np.all(np.abs(raizes) < 1.0), f"{nome} instável"
        polos[nome] = raizes
        resp[nome] = (theta, u, den)
    return resp, polos, erros


def simular_realista(a, b):
    """Laço com ruído, ADC, saturação e anti-windup (mesmo ruído para todos)."""
    rng = np.random.default_rng(SEMENTE_RUIDO)
    ruido = rng.normal(0.0, RUIDO_SIGMA, size=N)

    casos = [
        ("P", GANHOS["P"], 0.0),
        ("PI", GANHOS["PI"], 0.0),
        ("PID (derivada bruta)", GANHOS["PID"], 0.0),
        ("PID (derivada filtrada)", GANHOS["PID"], ALFA_DERIV),
    ]
    saida = {}
    for nome, (kp, ki, kd), alfa in casos:
        theta, u, y = simular_malha(
            kp, ki, kd, a, b, realista=True, ruido=ruido, alfa=alfa
        )
        saida[nome] = (theta, u, y)
    return saida


def raios_espectrais(ts_lista):
    """Maior módulo dos polos de malha fechada em função de Ts."""
    saida = {nome: [] for nome in ["Planta"] + list(GANHOS)}
    for ts in ts_lista:
        a = np.exp(-ts / TAU)
        b = R * (1.0 - a)
        saida["Planta"].append(a)
        for nome, (kp, ki, kd) in GANHOS.items():
            _, _, den = malha_fechada(a, b, controlador_tf(kp, ki, kd, ts))
            saida[nome].append(np.max(np.abs(np.roots(den))))
    return saida


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def plotar_diagrama():
    """Diagrama de blocos da malha fechada."""
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set(xlim=(0, 12), ylim=(0, 4))
    ax.axis("off")

    def bloco(x, y, largura, texto):
        ax.add_patch(FancyBboxPatch(
            (x, y), largura, 1.0, boxstyle="round,pad=.05",
            facecolor="white", edgecolor=COR_PRINCIPAL, linewidth=1.2,
        ))
        ax.text(x + largura / 2, y + 0.5, texto, ha="center",
                va="center", fontsize=8)

    def seta(p0, p1):
        ax.annotate("", xy=p1, xytext=p0,
                    arrowprops={"arrowstyle": "->", "color": COR_PRINCIPAL})

    bloco(1.0, 1.9, 1.8, "Erro\n$e=T-T_{ref}$")
    bloco(3.4, 1.9, 1.8, "PID\ndigital")
    bloco(5.8, 1.9, 1.8, "Atuador\n$0\\leq u\\leq u_{max}$")
    bloco(8.3, 1.9, 2.4, "Planta térmica\n$G(z)$, $T=T_a+\\theta$")
    bloco(8.3, 0.2, 2.4, "Sensor + ruído\n+ ADC 10 bits")

    seta((0.1, 2.4), (0.95, 2.4))
    ax.text(0.1, 2.65, "$T_{ref}$", fontsize=8)
    seta((2.85, 2.4), (3.35, 2.4))
    seta((5.25, 2.4), (5.75, 2.4))
    seta((7.65, 2.4), (8.25, 2.4))
    ax.text(7.7, 2.65, "$-u$", fontsize=8)
    seta((9.5, 3.7), (9.5, 2.95))
    ax.text(9.65, 3.35, "$P(t)$", fontsize=8)
    seta((9.5, 1.85), (9.5, 1.25))
    ax.text(9.65, 1.5, "$T(t)$", fontsize=8)
    ax.plot([8.25, 1.9], [0.7, 0.7], color=COR_PRINCIPAL, lw=1)
    seta((1.9, 0.7), (1.9, 1.85))
    ax.text(2.6, 0.85, "$y[k]$ (temperatura digitalizada)", fontsize=8)
    save(fig, "01_malha_fechada")


def plotar_plano_z(a, polos):
    """Polos no plano Z: planta em malha aberta e malhas fechadas."""
    fig, eixos = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    marcadores = {"P": "o", "PI": "s", "PID": "^"}
    theta = np.linspace(0, 2 * np.pi, 400)

    for i, ax in enumerate(eixos):
        ax.plot(np.cos(theta), np.sin(theta), color="0.5", lw=0.9)
        ax.axhline(0, color="0.35", lw=0.7)
        ax.axvline(0, color="0.35", lw=0.7)
        ax.plot([a], [0], "x", color=COR_PRINCIPAL, ms=9, mew=2,
                label=f"Planta: z = {a:.4f}".replace(".", ","))
        for nome, raizes in polos.items():
            ax.plot(raizes.real, raizes.imag, marcadores[nome], ms=6,
                    mfc="none", color=COR_PRINCIPAL, mew=1.3,
                    label=f"Malha fechada {nome}")
        ax.grid(alpha=0.22)
        ax.set_xlabel("Parte real")
        ax.set_ylabel("Parte imaginária")
        if i == 0:
            ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect="equal")
            ax.set_title("(a) Plano Z", fontsize=10)
            ax.text(-1.05, -1.05, "Sem zeros finitos na planta", fontsize=7)
        else:
            ax.set(xlim=(0.6, 1.02), ylim=(-0.25, 0.25))
            ax.set_title("(b) Ampliação perto de z = 1", fontsize=10)
            ax.legend(loc="lower left", fontsize=7)
    save(fig, "02_plano_z")


def plotar_degrau_discreto(analitica):
    """Resposta ao degrau de 1 W em tempo discreto."""
    fig, ax = axis((6.2, 3.0))
    t_fino = np.linspace(0, TEMPO_FINAL, 1501)
    ax.plot(t_fino, R * (1.0 - np.exp(-t_fino / TAU)), "--",
            color=COR_ANALITICA, lw=1, label="Contínua $K(1-e^{-t/\\tau})$")
    ax.plot(T_VET, analitica, "o", color=COR_PRINCIPAL, ms=2.6,
            label="Discreta $K(1-a^k)$, $T_s$ = 1 s")
    ax.axhline(R, color="0.35", ls=":", label="Valor final: 0,30 °C")
    ax.set(xlim=(0, TEMPO_FINAL), ylim=(0, 0.33), xlabel="Tempo (s)",
           ylabel="Elevação de temperatura (°C)")
    ax.legend(loc="lower right")
    save(fig, "03_degrau_discreto")


def plotar_comparacao_linear(resp):
    """Temperatura em malha aberta e com P, PI e PID (caso linear ideal)."""
    fig, ax = axis((6.4, 3.4))
    for nome, (theta, _, _) in resp.items():
        cor, estilo, largura = ESTILOS[nome]
        ax.plot(T_VET, TA + theta, color=cor, ls=estilo, lw=largura,
                label=nome)
    ax.axhline(T_REF, color="0.35", ls=":", label=f"Referência: {T_REF:.0f} °C")
    ax.set(xlim=(0, TEMPO_FINAL), xlabel="Tempo (s)",
           ylabel="Temperatura (°C)")
    ax.legend(loc="lower right", ncol=2)
    save(fig, "04_comparacao_linear")


def plotar_controle_linear(resp):
    """Sinal de controle do caso linear ideal."""
    fig, ax = axis((6.4, 3.0))
    for nome in GANHOS:
        _, u, _ = resp[nome]
        cor, estilo, largura = ESTILOS[nome]
        ax.plot(T_VET, u, color=cor, ls=estilo, lw=largura, label=nome)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set(xlim=(0, TEMPO_FINAL), xlabel="Tempo (s)",
           ylabel="Potência removida $u$ (W)")
    ax.legend(loc="upper right")
    save(fig, "05_controle_linear")


def plotar_realista(saida):
    """Temperatura e sinal de controle do caso com ADC, ruído e saturação."""
    estilos = {
        "P": ("0.15", "--"),
        "PI": ("0.15", "-"),
        "PID (derivada bruta)": ("0.65", "-"),
        "PID (derivada filtrada)": ("0.40", "-."),
    }
    fig, ax = axis((6.4, 3.3))
    for nome, (theta, _, _) in saida.items():
        cor, estilo = estilos[nome]
        ax.plot(T_VET, TA + theta, color=cor, ls=estilo, lw=1.5, label=nome)
    ax.axhline(T_REF, color="0.35", ls=":", label=f"Referência: {T_REF:.0f} °C")
    ax.set(xlim=(0, TEMPO_FINAL), xlabel="Tempo (s)",
           ylabel="Temperatura real (°C)")
    ax.legend(loc="lower right", ncol=2)
    save(fig, "06_realista_temperatura")

    fig, eixos = plt.subplots(2, 1, figsize=(6.4, 4.6),
                              layout="constrained")
    for nome in ("PI", "PID (derivada bruta)", "PID (derivada filtrada)"):
        _, u, _ = saida[nome]
        cor, estilo = estilos[nome]
        eixos[0].plot(T_VET, u, color=cor, ls=estilo, lw=1.2, label=nome)
        eixos[1].plot(T_VET, u, color=cor, ls=estilo, lw=1.2, label=nome)
    eixos[0].axhline(U_MAX, color="0.4", ls=":", lw=0.9)
    eixos[0].text(2, U_MAX - 8, "$u_{max}$", fontsize=8)
    eixos[0].set(xlim=(0, TEMPO_FINAL))
    eixos[0].set_title("(a) Sinal de controle completo", fontsize=10)
    eixos[1].set_title("(b) Ampliação em regime", fontsize=10)
    eixos[1].set(xlim=(90, TEMPO_FINAL), ylim=(15, 55))
    for ax in eixos:
        ax.set_ylabel("$u$ (W)")
        ax.grid(alpha=0.22)
        ax.legend(loc="upper right", fontsize=7)
    eixos[0].set_xlabel("Tempo (s)")
    eixos[1].set_xlabel("Tempo (s)")
    save(fig, "07_realista_controle")


def plotar_sensibilidade_ts(ts_lista, raios):
    """Maior módulo dos polos de malha fechada em função de Ts."""
    fig, ax = axis((6.2, 3.0))
    estilos = {"Planta": ("0.55", "-"), "P": ("0.15", "--"),
               "PI": ("0.15", "-"), "PID": ("0.45", "-.")}
    for nome, valores in raios.items():
        cor, estilo = estilos[nome]
        rotulo = "Planta (malha aberta)" if nome == "Planta" else nome
        ax.semilogx(ts_lista, valores, color=cor, ls=estilo, lw=1.5,
                    marker="o", ms=3, label=rotulo)
    ax.axhline(1.0, color="0.3", ls=":", label="Limite de estabilidade")
    ax.axvline(TS, color="0.6", ls=":", lw=0.9)
    ax.set(xlabel="Período de amostragem $T_s$ (s)",
           ylabel="Maior $|z|$ dos polos")
    ax.legend(loc="lower left", fontsize=7)
    save(fig, "08_sensibilidade_ts")


# ---------------------------------------------------------------------------
# Relatório
# ---------------------------------------------------------------------------
def montar_relatorio(a, b, erro_dstep, erro_continua, resp, polos, erros,
                     saida, ts_lista, raios):
    """Monta o texto de resultados_pid.txt."""
    L = []
    L.append("PLANTA DISCRETIZADA (ZOH)")
    L.append(f"R = {R} °C/W; C = {C} J/°C; tau = {TAU} s; Ts = {TS} s")
    L.append(f"G(z) = {b:.6f}/(z - {a:.6f})")
    L.append("Polo: z = %.6f (|z| < 1, estável); sem zeros finitos "
             "(zero em z = 0 se escrita em z^-1)" % a)
    L.append(f"Degrau discreto theta[k] = K(1 - a^k), K = {R}")
    L.append(f"Erro máximo dstep x analítica: {erro_dstep:.3e} °C")
    L.append(f"Erro máximo contínua x discreta nas amostras: "
             f"{erro_continua:.3e} °C")

    L.append("\nCONTROLE (referência %.0f °C, perturbação P = %.0f W, "
             "theta(0) = 0)" % (T_REF, P))
    L.append("Caso linear ideal, validado contra dlsim (erro máximo):")
    for nome, (kp, ki, kd) in GANHOS.items():
        L.append(f"  {nome}: Kp = {kp}, Ki = {ki}, Kd = {kd}; "
                 f"erro vs função de transferência = {erros[nome]:.3e} °C")

    L.append("\nPolos de malha fechada:")
    for nome, raizes in polos.items():
        mods = ", ".join(f"{abs(p):.4f}" for p in raizes)
        L.append(f"  {nome}: polos = {np.round(raizes, 4)}; |z| = {mods}")
        for linha in parametros_equivalentes(raizes):
            L.append(f"    - {linha}")

    L.append("\nINDICADORES (caso linear ideal)")
    L.append("Controlador | T final (°C) | Erro regime (°C) | Mp (%) | "
             "Tp (s) | Ts 2% (s) | |u| máx (W)")
    for nome, (theta, u, _) in resp.items():
        ind = indicadores(theta)
        tp = f"{ind['tp']:.0f}" if ind["tp"] is not None else "-"
        umax = f"{np.max(np.abs(u)):.1f}" if u is not None else "-"
        L.append(f"{nome} | {ind['final']:.2f} | {round(ind['erro'], 2) + 0.0:+.2f} | "
                 f"{ind['mp']:.2f} | {tp} | {ind['ts']:.0f} | {umax}")
    L.append("Obs.: no caso linear u pode ficar negativo (aquecer), o que "
             "não é fisicamente realizável; o caso realista corrige isso.")

    L.append("\nCASO REALISTA (sensor + ruído + ADC + saturação + anti-windup)")
    L.append(f"ADC: {BITS_ADC} bits, 0-{VREF_ADC} V, "
             f"{PASSO_ADC / SENSIBILIDADE_SENSOR:.4f} °C por nível; "
             f"ruído sigma = {RUIDO_SIGMA} °C; u em [0, {U_MAX}] W; "
             f"filtro da derivada alfa = {ALFA_DERIV}")
    L.append("Janela de regime: t >= 100 s")
    L.append("Controlador | T média (°C) | Erro médio (°C) | "
             "Desvio-padrão T (°C) | u médio (W) | Desvio-padrão u (W)")
    regime = T_VET >= 100.0
    for nome, (theta, u, _) in saida.items():
        temp = TA + theta[regime]
        L.append(
            f"{nome} | {temp.mean():.2f} | {temp.mean() - T_REF:+.2f} | "
            f"{temp.std():.3f} | {u[regime].mean():.2f} | {u[regime].std():.2f}"
        )
    for nome, (theta, u, _) in saida.items():
        ind = indicadores(theta)
        L.append(f"Ts 2% (realista) {nome}: {ind['ts']:.0f} s; "
                 f"Mp: {ind['mp']:.2f}%")

    L.append("\nINFLUÊNCIA DO PERÍODO DE AMOSTRAGEM (maior |z| dos polos)")
    L.append("Ts (s) | Planta | P | PI | PID")
    for i, ts in enumerate(ts_lista):
        L.append(f"{ts:g} | {raios['Planta'][i]:.4f} | {raios['P'][i]:.4f} | "
                 f"{raios['PI'][i]:.4f} | {raios['PID'][i]:.4f}")
    return "\n".join(L) + "\n"


def main():
    """Executa todas as etapas do estudo."""
    configurar_graficos()
    a, b = planta_discreta()
    analitica, erro_dstep, erro_continua = degrau_discreto(a, b)
    resp, polos, erros = simular_linear(a, b)
    saida = simular_realista(a, b)

    ts_lista = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0]
    raios = raios_espectrais(ts_lista)

    plotar_diagrama()
    plotar_plano_z(a, polos)
    plotar_degrau_discreto(analitica)
    plotar_comparacao_linear(resp)
    plotar_controle_linear(resp)
    plotar_realista(saida)
    plotar_sensibilidade_ts(ts_lista, raios)

    relatorio = montar_relatorio(a, b, erro_dstep, erro_continua, resp, polos,
                                 erros, saida, ts_lista, raios)
    (OUT.parent / "resultados_pid.txt").write_text(relatorio, encoding="utf-8")
    print(relatorio)


if __name__ == "__main__":
    main()