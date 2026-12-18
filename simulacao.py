"""Modelo térmico de primeira ordem: gráficos e validação por scipy.signal.

Execute: python simulacao.py (dependências em requirements.txt).
"""

from pathlib import Path

import matplotlib
import numpy as np
from scipy import signal

# Configura o backend antes de importar pyplot, permitindo execução sem GUI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# Parâmetros físicos e configurações da simulação
R = 0.30  # Resistência térmica (°C/W)
C = 50.0  # Capacitância térmica (J/°C)
TA = 25.0  # Temperatura ambiente (°C)
P = 100.0  # Potência térmica (W)
TAU = R * C  # Constante de tempo (s)

TEMPO_FINAL = 120
NUM_AMOSTRAS = 2401
TOLERANCIA_ERRO = 1e-9
TOLERANCIA_TEMPO = 0.001

# Cadeia de aquisição: sensor LM35 e conversor A/D de 10 bits
SENSIBILIDADE_SENSOR = 0.010  # V/°C (10 mV/°C)
VREF_ADC = 5.0                 # Tensão de referência do ADC (V)
BITS_ADC = 10
NIVEIS_ADC = 2 ** BITS_ADC
RUIDO_SIGMA = 0.20             # Desvio-padrão equivalente em °C
SEMENTE_RUIDO = 42             # Reprodutibilidade da simulação

OUT = Path(__file__).resolve().parent / "figuras"
COR_PRINCIPAL = "0.15"
COR_ANALITICA = "0.55"


def configurar_graficos():
    """Define a aparência original dos gráficos e cria a pasta de saída."""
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
        OUT / f"{name}.png",
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)


def axis(size=(6.2, 2.75)):
    """Cria uma figura com a configuração de eixos utilizada no artigo."""
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.grid(alpha=0.22)
    return fig, ax


def calcular_respostas(t):
    """Calcula e valida as respostas numéricas e analíticas do modelo."""
    sistema = signal.TransferFunction([R], [TAU, 1])

    # Respostas numéricas obtidas diretamente da função de transferência.
    _, impulso = signal.impulse(sistema, T=t)
    _, degrau = signal.step(sistema, T=t)
    _, degrau_100w, _ = signal.lsim(
        sistema, U=np.full(t.shape, P), T=t
    )

    # Soluções analíticas de referência.
    impulso_analitico = np.exp(-t / TAU) / C
    degrau_analitico = R * (-np.expm1(-t / TAU))

    erros = [
        np.max(np.abs(impulso - impulso_analitico)),
        np.max(np.abs(degrau - degrau_analitico)),
        np.max(np.abs(degrau_100w - P * degrau_analitico)),
    ]
    assert max(erros) < TOLERANCIA_ERRO

    zeros, polos, _ = signal.tf2zpk(sistema.num, sistema.den)
    assert len(zeros) == 0 and np.all(polos.real < 0)

    return (
        impulso, degrau, degrau_100w,
        impulso_analitico, degrau_analitico, erros, zeros, polos,
    )


def calcular_indicadores(t, degrau):
    """Calcula os tempos transitórios e confere-os por interpolação."""
    t10 = -TAU * np.log(0.9)
    t90 = -TAU * np.log(0.1)
    tr = t90 - t10
    ts = -TAU * np.log(0.02)

    t10n, t90n, tsn = np.interp([0.1 * R, 0.9 * R, 0.98 * R], degrau, t)
    assert (
        abs((t90n - t10n) - tr) < TOLERANCIA_TEMPO
        and abs(tsn - ts) < TOLERANCIA_TEMPO
    )

    return t10, t90, tr, ts, t10n, t90n, tsn


def plotar_sistema():
    """Representa o balanço térmico em um único nó equivalente."""
    fig, ax = plt.subplots(figsize=(6.1, 1.4))
    ax.set(xlim=(0, 10), ylim=(0, 2))
    ax.axis("off")

    blocos = [
        (0.2, 2.1, "CPU\n$P(t)$ (W)"),
        (3.6, 3.0, "Nó térmico\n$C_{th}$; $T(t)$"),
        (7.8, 2.0, "Ambiente\n$T_a$ constante"),
    ]

    for x, largura, texto in blocos:
        ax.add_patch(FancyBboxPatch(
            (x, 0.45), largura, 1,
            boxstyle="round,pad=.06",
            facecolor="white",
            edgecolor=COR_PRINCIPAL,
            linewidth=1.3,
        ))
        ax.text(x + largura / 2, 0.95, texto, ha="center", va="center")

    ax.annotate(
        "", xy=(3.55, 0.95), xytext=(2.35, 0.95),
        arrowprops={"arrowstyle": "->", "color": COR_PRINCIPAL},
    )
    ax.text(2.95, 1.18, "calor", ha="center", fontsize=8)

    ax.annotate(
        "", xy=(7.75, 0.95), xytext=(6.65, 0.95),
        arrowprops={"arrowstyle": "->", "color": COR_PRINCIPAL},
    )
    ax.text(7.2, 1.22, r"$\theta/R_{th}$", ha="center", fontsize=9)
    save(fig, "01_sistema")


def plotar_polos_zeros(polos):
    """Localiza o polo do sistema no plano complexo."""
    fig, ax = axis((5.7, 2.6))
    ax.axhline(0, color="0.35", lw=0.9)
    ax.axvline(0, color="0.35", lw=0.9)
    ax.plot(
        polos.real, polos.imag, "x", color=COR_PRINCIPAL,
        ms=10, mew=2, label="Polo",
    )
    ax.annotate(
        f"p = {polos[0].real:.4f} + j0".replace(".", ","),
        xy=(polos[0].real, 0),
        xytext=(-0.112, 0.023),
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    ax.text(0.005, -0.027, "Sem zeros finitos", fontsize=9)
    ax.set(
        xlim=(-0.13, 0.055), ylim=(-0.04, 0.04),
        xlabel="Parte real (1/s)", ylabel="Parte imaginária (1/s)",
    )
    ax.legend(loc="upper right")
    save(fig, "02_polos_zeros")


def plotar_impulso(t, impulso, impulso_analitico):
    """Compara a resposta ao impulso com a solução analítica."""
    fig, ax = axis()
    ax.plot(t, impulso, color=COR_PRINCIPAL, lw=2, label="SciPy")
    ax.plot(
        t, impulso_analitico, "--", color=COR_ANALITICA,
        lw=1, label="Solução analítica",
    )
    ax.scatter([0], [1 / C], color=COR_PRINCIPAL, zorder=3)
    ax.axvline(TAU, ls=":", color="0.4", label="τ = 15 s")
    ax.set(xlim=(0, 120), ylim=(0, 0.022),
           xlabel="Tempo (s)", ylabel="h(t) (°C/J)")
    ax.legend()
    save(fig, "03_impulso")


def plotar_degrau_unitario(t, degrau, degrau_analitico, t10, t90, ts):
    """Apresenta a resposta de 1 W e os indicadores transitórios."""
    fig, ax = axis((6.2, 3.15))
    ax.plot(t, degrau, color=COR_PRINCIPAL, lw=2, label="SciPy")
    ax.plot(
        t, degrau_analitico, "--", color=COR_ANALITICA,
        lw=1, label="Solução analítica",
    )
    ax.axhline(R, color="0.35", ls=":", label="Valor final: 0,30 °C")
    ax.axhspan(
        0.98 * R, 1.02 * R, color=COR_PRINCIPAL,
        alpha=0.10, label="Faixa de 2%",
    )
    ax.axvline(ts, ls="--", color="0.4", lw=0.9)
    ax.scatter(
        [t10, t90, ts], [0.1 * R, 0.9 * R, 0.98 * R],
        s=19, color=COR_PRINCIPAL, zorder=3,
    )
    ax.annotate("10%", (t10, 0.1 * R), xytext=(9, 0.035),
                arrowprops={"arrowstyle": "-"})
    ax.annotate("90%", (t90, 0.9 * R), xytext=(25, 0.20),
                arrowprops={"arrowstyle": "-"})
    ax.annotate("Ts = 58,68 s", (ts, 0.98 * R), xytext=(64, 0.22),
                arrowprops={"arrowstyle": "-"})
    ax.set(
        xlim=(0, 120), ylim=(0, 0.33), xlabel="Tempo (s)",
        ylabel="Elevação de temperatura (°C)",
    )
    ax.legend(loc="lower right")
    save(fig, "04_degrau_unitario")


def plotar_degrau_100w(t, degrau_100w, degrau_analitico, ts):
    """Apresenta a temperatura absoluta para a potência nominal de 100 W."""
    fig, ax = axis()
    ax.plot(t, TA + degrau_100w, color=COR_PRINCIPAL, lw=2, label="SciPy")
    ax.plot(
        t, TA + P * degrau_analitico, "--", color=COR_ANALITICA,
        lw=1, label="Solução analítica",
    )
    ax.axhline(TA + P * R, color="0.35", ls=":", label="Regime: 55 °C")
    ax.axhspan(
        TA + 0.98 * P * R, TA + 1.02 * P * R,
        color=COR_PRINCIPAL, alpha=0.12, label="Faixa de 2% da elevação",
    )
    ax.axvline(ts, color="0.4", ls="--", lw=0.9)
    ax.set(
        xlim=(0, 120), ylim=(24, 57), xlabel="Tempo (s)",
        ylabel="Temperatura absoluta (°C)",
    )
    ax.legend(loc="lower right")
    save(fig, "05_degrau_100w")


def registrar_resultados(polos, zeros, erros, indicadores):
    """Grava o relatório da validação nominal em resultados.txt."""
    t10, t90, tr, ts, t10n, t90n, tsn = indicadores

    relatorio = (
        "VALIDAÇÃO NUMÉRICA (SciPy)\n"
        f"R = {R} °C/W; C = {C} J/°C; tau = {TAU} s\n"
        f"Polos: {polos}; zeros: {zeros}\n"
        f"t10 = {t10:.6f} s; t90 = {t90:.6f} s\n"
        f"Tr = {tr:.6f} s; Ts (2%) = {ts:.6f} s\n"
        "Tp: sem pico finito; Mp: 0% (resposta monótona)\n"
        f"Tr numérico (interpolação): {t90n - t10n:.6f} s; "
        f"Ts numérico: {tsn:.6f} s\n"
        f"Regime: {R:.2f} °C (1 W); {TA + P * R:.2f} °C absolutos (100 W)\n"
        "Erros absolutos máximos em 0–120 s, passo 0,05 s:\n"
        f"Impulso: {erros[0]:.3e} °C/J\n"
        f"Degrau unitário: {erros[1]:.3e} °C\n"
        f"Degrau 100 W: {erros[2]:.3e} °C\n"
    )
    (OUT.parent / "resultados.txt").write_text(relatorio, encoding="utf-8")
    print(relatorio)


def analisar_sensibilidade(t):
    """Varia um parâmetro por vez e valida cada cenário de simulação."""
    cenarios = [
        ("Resistência térmica", [
            (r, C, P, f"R = {r:.2f} °C/W") for r in (0.20, 0.30, 0.40)
        ]),
        ("Capacitância térmica", [
            (R, c, P, f"C = {c:.0f} J/°C") for c in (30.0, 50.0, 70.0)
        ]),
        ("Potência de entrada", [
            (R, C, p, f"P = {p:.0f} W") for p in (50.0, 100.0, 150.0)
        ]),
    ]

    fig = plt.figure(figsize=(7.0, 4.7), layout="constrained")
    grade = fig.add_gridspec(2, 2)
    eixos = [
        fig.add_subplot(grade[0, 0]),
        fig.add_subplot(grade[0, 1]),
        fig.add_subplot(grade[1, :]),
    ]
    cores = ["0.15", "0.40", "0.15"]
    estilos = ["--", "-", "-."]
    linhas = [
        "\nANÁLISE DE SENSIBILIDADE",
        "R (°C/W) | C (J/°C) | P (W) | T final (°C) | Ts (s) | "
        "erro máximo (°C)",
    ]

    for indice, (ax, (titulo, casos)) in enumerate(zip(eixos, cenarios)):
        for idx, (r, c, p, rotulo) in enumerate(casos):
            # Cada cenário possui sua própria função de transferência LIT.
            tau_local = r * c
            sistema_local = signal.TransferFunction([r], [tau_local, 1])
            _, resposta, _ = signal.lsim(
                sistema_local, U=np.full_like(t, p), T=t
            )
            esperado = r * p * (-np.expm1(-t / tau_local))
            erro = np.max(np.abs(resposta - esperado))
            assert erro < TOLERANCIA_ERRO

            ax.plot(
                t, TA + resposta, label=rotulo, lw=1.5,
                color=cores[idx], linestyle=estilos[idx],
            )
            linhas.append(
                f"{r:.2f} | {c:.0f} | {p:.0f} | {TA + r * p:.2f} | "
                f"{-tau_local * np.log(0.02):.2f} | {erro:.3e}"
            )

        ax.set_title(f"({chr(97 + indice)}) {titulo}", loc="center", fontsize=10)
        ax.set_ylabel("T (°C)")
        ax.grid(alpha=0.22)
        ax.legend(loc="lower right")

    for ax in eixos:
        ax.set_xlabel("Tempo (s)")
        ax.set_xlim(0, 120)

    save(fig, "06_sensibilidade")

    with (OUT.parent / "resultados.txt").open("a", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(linhas) + "\n")

    print("\n".join(linhas))



def simular_aquisicao_ad(t, temperatura):
    """Adiciona ruído de medição e modela a conversão A/D do sensor."""
    rng = np.random.default_rng(SEMENTE_RUIDO)

    # Modelo linear simplificado do sensor: 10 mV/°C.
    tensao_ideal = SENSIBILIDADE_SENSOR * temperatura

    # Ruído gaussiano aditivo referido à entrada do sensor.
    ruido_v = rng.normal(
        0.0, RUIDO_SIGMA * SENSIBILIDADE_SENSOR, size=temperatura.shape
    )
    tensao_ruidosa = tensao_ideal + ruido_v

    # ADC unipolar: quantização uniforme e saturação entre 0 V e Vref.
    passo_adc = VREF_ADC / NIVEIS_ADC
    codigo_adc = np.clip(
        np.floor(tensao_ruidosa / passo_adc),
        0, NIVEIS_ADC - 1,
    ).astype(int)
    tensao_digital = codigo_adc * passo_adc
    temperatura_digital = tensao_digital / SENSIBILIDADE_SENSOR

    erro = temperatura_digital - temperatura
    erro_rms = np.sqrt(np.mean(erro ** 2))
    erro_abs_medio = np.mean(np.abs(erro))
    erro_abs_maximo = np.max(np.abs(erro))

    fig, ax = axis((6.4, 3.2))
    ax.plot(t, temperatura, color=COR_ANALITICA, lw=2,
            label="Temperatura do modelo")
    ax.plot(t, temperatura_digital, color=COR_PRINCIPAL, lw=0,
            marker=".", ms=2.2, markevery=12, alpha=0.8,
            label="Leitura após ruído e ADC")
    ax.set(
        xlim=(0, 120), xlabel="Tempo (s)",
        ylabel="Temperatura (°C)",
    )
    ax.legend(loc="lower right")
    save(fig, "07_aquisicao_ad")

    fig, ax = axis((6.4, 2.7))
    ax.plot(t, erro, color=COR_PRINCIPAL, lw=0.9)
    ax.axhline(0, color="0.4", ls=":")
    ax.set(
        xlim=(0, 120), xlabel="Tempo (s)",
        ylabel="Erro de medição (°C)",
    )
    save(fig, "08_erro_aquisicao")

    relatorio = (
        "\\nAQUISIÇÃO, RUÍDO E CONVERSÃO A/D\\n"
        f"Sensor: sensibilidade = {SENSIBILIDADE_SENSOR*1000:.1f} mV/°C\\n"
        f"Ruído gaussiano: média = 0 °C; desvio-padrão = {RUIDO_SIGMA:.2f} °C\\n"
        f"ADC: {BITS_ADC} bits; faixa = 0 a {VREF_ADC:.1f} V; "
        f"níveis = {NIVEIS_ADC}\\n"
        f"Resolução do ADC: {passo_adc*1000:.3f} mV = "
        f"{passo_adc/SENSIBILIDADE_SENSOR:.4f} °C por nível\\n"
        f"Erro RMS da temperatura digitalizada: {erro_rms:.4f} °C\\n"
        f"Erro absoluto médio: {erro_abs_medio:.4f} °C\\n"
        f"Erro absoluto máximo: {erro_abs_maximo:.4f} °C\\n"
        f"Código ADC mínimo/máximo observado: "
        f"{codigo_adc.min()}/{codigo_adc.max()}\\n"
    )
    with (OUT.parent / "resultados.txt").open("a", encoding="utf-8") as arquivo:
        arquivo.write(relatorio)
    print(relatorio)


def main():
    """Executa todas as etapas da modelagem e da validação."""
    configurar_graficos()
    t = np.linspace(0, TEMPO_FINAL, NUM_AMOSTRAS)

    (
        impulso, degrau, degrau_100w,
        impulso_analitico, degrau_analitico, erros, zeros, polos,
    ) = calcular_respostas(t)
    indicadores = calcular_indicadores(t, degrau)
    t10, t90, _, ts, _, _, _ = indicadores

    plotar_sistema()
    plotar_polos_zeros(polos)
    plotar_impulso(t, impulso, impulso_analitico)
    plotar_degrau_unitario(t, degrau, degrau_analitico, t10, t90, ts)
    plotar_degrau_100w(t, degrau_100w, degrau_analitico, ts)
    simular_aquisicao_ad(t, TA + degrau_100w)

    registrar_resultados(polos, zeros, erros, indicadores)
    analisar_sensibilidade(t)


if __name__ == "__main__":
    main()
