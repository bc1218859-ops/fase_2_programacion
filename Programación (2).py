"""
Módulo de vigas - Viga simplemente apoyada (apoyo en A y en B)
Basado en la hoja de SMath "Hoja_de_trabajo3_proyecto.sm"

Datos de entrada : L, P, a, q
Cálculos         : Q = q·L, X_Q = L/2, R_B, R_A, comprobación de equilibrio
Gráficos         : DCL (carga real y carga equivalente), diagramas V(x) y M(x)

Ejecutar en PyCharm (Terminal):
    streamlit run modulo_vigas.py

Para integrarlo a tu app principal:
    from modulo_vigas import modulo_vigas
    modulo_vigas()

Convención: P y q POSITIVAS actúan HACIA ABAJO. Reacciones positivas hacia ARRIBA.
Unidades: kN y m.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import streamlit as st

# Colores
C_P = "#d62728"    # carga puntual
C_Q = "#1f77b4"    # carga distribuida
C_EQ = "#ff7f0e"   # carga equivalente
C_R = "#2ca02c"    # reacciones


# ----------------------------------------------------------------------
# CÁLCULOS (mismos pasos de la hoja de SMath)
# ----------------------------------------------------------------------
def calcular_viga(L, P, a, q):
    Q = q * L                       # Q := q*L
    xQ = L / 2                      # X.Q := L/2
    RB = (P * a + Q * xQ) / L       # ΣM_A = 0
    RA = P + Q - RB                 # ΣFy = 0
    return {
        "Q": Q, "xQ": xQ, "RB": RB, "RA": RA,
        "sumFy": RA + RB - P - Q,
        "sumMA": RB * L - P * a - Q * xQ,
        "sumMB": RA * L - P * (L - a) - Q * (L - xQ),
    }


def diagramas_V_M(L, P, a, q, RA):
    """V(x) y M(x). El tramo se parte en 'a' para que se vea el salto de P."""
    x1 = np.linspace(0, a, 200)
    x2 = np.linspace(a, L, 200)
    V1 = RA - q * x1
    V2 = RA - P - q * x2
    M1 = RA * x1 - q * x1 ** 2 / 2
    M2 = RA * x2 - P * (x2 - a) - q * x2 ** 2 / 2
    return (np.concatenate([x1, x2]),
            np.concatenate([V1, V2]),
            np.concatenate([M1, M2]))


# ----------------------------------------------------------------------
# DIBUJO DEL DCL
# ----------------------------------------------------------------------
def _flecha(ax, x, y_cola, y_punta, color, lw=2.6):
    ax.annotate("", xy=(x, y_punta), xytext=(x, y_cola),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                mutation_scale=16, shrinkA=0, shrinkB=0))


def _cota(ax, x0, x1, y, texto):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.1,
                                shrinkA=0, shrinkB=0))
    ax.plot([x0, x0], [y - 0.12, y + 0.12], color="black", lw=0.8)
    ax.plot([x1, x1], [y - 0.12, y + 0.12], color="black", lw=0.8)
    ax.text((x0 + x1) / 2, y + 0.15, texto, ha="center", va="bottom", fontsize=10)


def dibujar_dcl(L, P, a, q, res, equivalente=False):
    """
    DCL de la viga. Los apoyos se reemplazan por sus reacciones.
    equivalente=False -> carga distribuida real
    equivalente=True  -> carga distribuida reemplazada por Q en X_Q
    """
    Q, xQ, RA, RB = res["Q"], res["xQ"], res["RA"], res["RB"]
    fig, ax = plt.subplots(figsize=(10, 4.6))

    TOP, BOT = 0.1, -0.1          # cara superior / inferior de la viga
    HMAX = 1.5                    # longitud máxima de flecha
    HQ = 0.8                      # altura del bloque de carga distribuida
    fmax = max(abs(P), abs(Q), abs(RA), abs(RB), 1e-9)

    def largo(F):
        return 0.0 if abs(F) < 1e-9 else max(0.35, HMAX * abs(F) / fmax)

    # Viga
    ax.add_patch(Rectangle((0, BOT), L, TOP - BOT, fc="#b8bfcc", ec="black", lw=1.5, zorder=3))
    ax.plot([0, L], [0, 0], "ko", ms=5, zorder=5)
    ax.text(-0.03 * L, 0.0, "A", ha="right", va="center", fontsize=13, fontweight="bold")
    ax.text(1.03 * L, 0.0, "B", ha="left", va="center", fontsize=13, fontweight="bold")
    ax.text(-0.03 * L, -0.55, "Aₓ = 0", ha="right", va="center", fontsize=9)

    # --- Carga distribuida (real o equivalente) ---
    q_arriba = q >= 0           # q>0 actúa hacia abajo -> se dibuja arriba
    sgn = 1 if q_arriba else -1
    y_borde = TOP if q_arriba else BOT
    hay_q = abs(q) > 1e-9

    if hay_q and not equivalente:
        y_top = y_borde + sgn * HQ
        ax.add_patch(Polygon([[0, y_borde], [0, y_top], [L, y_top], [L, y_borde]],
                             closed=True, fc=C_Q, alpha=0.12, ec="none", zorder=1))
        ax.plot([0, L], [y_top, y_top], color=C_Q, lw=2)
        for xi in np.linspace(0, L, 13):
            _flecha(ax, xi, y_top, y_borde, C_Q, lw=1.4)
        ax.text(L / 2, y_top + sgn * 0.12, f"q = {abs(q):.2f} kN/m", color=C_Q,
                ha="center", va="bottom" if q_arriba else "top", fontsize=11, fontweight="bold")

    if hay_q and equivalente:
        h = largo(Q)
        y_cola = y_borde + sgn * h
        _flecha(ax, xQ, y_cola, y_borde, C_EQ, lw=3.2)
        ax.text(xQ, y_cola + sgn * 0.12, f"Q = q·L = {abs(Q):.2f} kN", color=C_EQ,
                ha="center", va="bottom" if q_arriba else "top", fontsize=11, fontweight="bold")
        ax.plot([xQ, xQ], [BOT - 0.05, BOT - 0.3], color="gray", lw=0.8, ls="--")

    # --- Carga puntual P ---
    if abs(P) > 1e-9:
        p_arriba = P >= 0
        s = 1 if p_arriba else -1
        yb = TOP if p_arriba else BOT
        # si comparte lado con q real, se sube para no taparla
        extra = HQ if (hay_q and not equivalente and p_arriba == q_arriba) else 0.0
        y_cola = yb + s * (extra + largo(P))
        _flecha(ax, a, y_cola, yb, C_P, lw=3.2)
        ax.text(a, y_cola + s * 0.12, f"P = {abs(P):.2f} kN", color=C_P,
                ha="center", va="bottom" if p_arriba else "top", fontsize=11, fontweight="bold")

    # --- Reacciones (siempre dibujadas "hacia arriba" si son positivas) ---
    for x, R, nombre in ((0, RA, "R_A"), (L, RB, "R_B")):
        if abs(R) < 1e-9:
            continue
        h = largo(R)
        if R >= 0:      # hacia arriba, aplicada desde abajo
            _flecha(ax, x, BOT - h, BOT, C_R, lw=3.2)
            ax.text(x, BOT - h - 0.12, f"{nombre} = {R:.2f} kN", color=C_R,
                    ha="center", va="top", fontsize=11, fontweight="bold")
        else:           # reacción negativa -> apunta hacia abajo
            _flecha(ax, x, TOP + h, TOP, C_R, lw=3.2)
            ax.text(x, TOP + h + 0.12, f"{nombre} = {abs(R):.2f} kN (↓)", color=C_R,
                    ha="center", va="bottom", fontsize=11, fontweight="bold")

    # --- Cotas ---
    y_c1 = -2.45
    if 1e-9 < a < L - 1e-9:
        _cota(ax, 0, a, y_c1, f"a = {a:.2f} m")
        _cota(ax, a, L, y_c1, f"L − a = {L - a:.2f} m")
    if equivalente and hay_q and abs(xQ - a) > 1e-9:
        _cota(ax, 0, xQ, y_c1 - 0.75, f"X_Q = {xQ:.2f} m")
        _cota(ax, 0, L, y_c1 - 1.5, f"L = {L:.2f} m")
        ymin = y_c1 - 1.9
    else:
        _cota(ax, 0, L, y_c1 - 0.75, f"L = {L:.2f} m")
        ymin = y_c1 - 1.2

    ax.set_xlim(-0.14 * L, 1.14 * L)
    ax.set_ylim(ymin, 3.5)
    ax.axis("off")
    ax.set_title("DCL – carga distribuida equivalente" if equivalente else
                 "DCL – cargas reales y reacciones", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def dibujar_VM(L, P, a, q, RA):
    x, V, M = diagramas_V_M(L, P, a, q, RA)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(x, V, color="#1f77b4", lw=2)
    ax1.fill_between(x, V, 0, color="#1f77b4", alpha=0.2)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_ylabel("V (kN)")
    ax1.set_title("Diagrama de fuerza cortante V(x)", fontweight="bold")
    ax1.grid(alpha=0.3)

    ax2.plot(x, M, color="#d62728", lw=2)
    ax2.fill_between(x, M, 0, color="#d62728", alpha=0.2)
    ax2.axhline(0, color="black", lw=0.8)
    i = int(np.argmax(np.abs(M)))
    ax2.plot(x[i], M[i], "ko")
    ax2.annotate(f"M máx = {M[i]:.2f} kN·m\nen x = {x[i]:.2f} m",
                 (x[i], M[i]), textcoords="offset points", xytext=(15, 10), fontsize=9)
    ax2.set_ylabel("M (kN·m)")
    ax2.set_xlabel("x (m)")
    ax2.set_title("Diagrama de momento flector M(x)", fontweight="bold")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig, (x[i], M[i])


# ----------------------------------------------------------------------
# INTERFAZ STREAMLIT
# ----------------------------------------------------------------------
def modulo_vigas():
    st.header("🏗️ Módulo de vigas – Viga simplemente apoyada")
    st.caption("P y q positivas actúan hacia abajo · reacciones positivas hacia arriba · "
               "unidades: kN y m")

    col_in, col_out = st.columns([1, 2.6], gap="large")

    # ---------------- Datos de entrada ----------------
    with col_in:
        st.subheader("Datos")
        L = st.number_input("Longitud de la viga, L (m)", min_value=0.1, value=15.0, step=0.5)
        P = st.number_input("Carga puntual, P (kN)", value=20.0, step=1.0,
                            help="Positiva = hacia abajo. Negativa = hacia arriba.")
        a = st.number_input("Posición de P desde A, a (m)", min_value=0.0, max_value=float(L),
                            value=min(5.0, float(L)), step=0.5)
        q = st.number_input("Carga distribuida, q (kN/m)", value=10.0, step=1.0,
                            help="Se aplica sobre toda la longitud L. Positiva = hacia abajo.")

    res = calcular_viga(L, P, a, q)
    Q, xQ, RA, RB = res["Q"], res["xQ"], res["RA"], res["RB"]

    # ---------------- Resultados ----------------
    with col_out:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Q = q·L", f"{Q:.2f} kN")
        m2.metric("X_Q = L/2", f"{xQ:.2f} m")
        m3.metric("R_A", f"{RA:.2f} kN")
        m4.metric("R_B", f"{RB:.2f} kN")

        tab_dcl, tab_calc, tab_vm = st.tabs(["📐 DCL", "🧮 Cálculo paso a paso", "📈 V y M"])

        # ---- DCL ----
        with tab_dcl:
            fig1 = dibujar_dcl(L, P, a, q, res, equivalente=False)
            st.pyplot(fig1)
            plt.close(fig1)
            fig2 = dibujar_dcl(L, P, a, q, res, equivalente=True)
            st.pyplot(fig2)
            plt.close(fig2)

        # ---- Cálculo ----
        with tab_calc:
            st.markdown("**Carga distribuida equivalente**")
            st.latex(rf"Q = q\cdot L = {q:.2f}\cdot{L:.2f} = {Q:.2f}\ \text{{kN}}")
            st.latex(rf"X_Q = \dfrac{{L}}{{2}} = \dfrac{{{L:.2f}}}{{2}} = {xQ:.2f}\ \text{{m}}")

            st.markdown("**Reacciones**")
            st.latex(r"\Sigma M_A = 0:\quad R_B\,L - P\,a - Q\,X_Q = 0")
            st.latex(rf"R_B = \dfrac{{P\,a + Q\,X_Q}}{{L}} = "
                     rf"\dfrac{{{P:.2f}\cdot{a:.2f} + {Q:.2f}\cdot{xQ:.2f}}}{{{L:.2f}}} = "
                     rf"{RB:.4f}\ \text{{kN}}")
            st.latex(r"\Sigma F_y = 0:\quad R_A + R_B - P - Q = 0")
            st.latex(rf"R_A = P + Q - R_B = {P:.2f} + {Q:.2f} - {RB:.4f} = {RA:.4f}\ \text{{kN}}")

            st.markdown("**Comprobación de equilibrio**")
            st.latex(rf"\Sigma F_y = R_A + R_B - P - Q = {res['sumFy']:.6f}")
            st.latex(rf"\Sigma M_A = R_B L - P a - Q X_Q = {res['sumMA']:.6f}")
            st.latex(rf"\Sigma M_B = R_A L - P(L-a) - Q(L-X_Q) = {res['sumMB']:.6f}")
            if max(abs(res["sumFy"]), abs(res["sumMA"]), abs(res["sumMB"])) < 1e-6:
                st.success("✅ La viga está en equilibrio (ΣFy = 0, ΣM_A = 0, ΣM_B = 0).")
            else:
                st.error("❌ No se cumple el equilibrio.")

            with st.expander("ℹ️ Diferencia con la hoja de SMath"):
                st.markdown(
                    "En la hoja, con P y q negativas (hacia abajo), `R.B := (P·a + Q·X.Q)/L` "
                    "da **−81.67** y luego `R.A = 251.67`. Esa pareja cumple ΣFy = 0, pero "
                    "`M.A := R.B·L + P·a + Q·X.Q` queda en **−2450 ≠ 0**, es decir, "
                    "**no hay equilibrio de momentos**. Al tomar momentos respecto de A, "
                    "el signo de R_B debe ser el contrario: R_B = **+81.67 kN** y "
                    "R_A = **88.33 kN**. Este módulo usa esa corrección, y con ella "
                    "ΣM_A = 0."
                )

        # ---- V y M ----
        with tab_vm:
            fig3, (x_m, M_m) = dibujar_VM(L, P, a, q, RA)
            st.pyplot(fig3)
            plt.close(fig3)
            st.info(f"Momento flector máximo (en valor absoluto): "
                    f"**{M_m:.2f} kN·m** en x = {x_m:.2f} m")


if __name__ == "__main__":
    st.set_page_config(page_title="Módulo de vigas", page_icon="🏗️", layout="wide")
    modulo_vigas()