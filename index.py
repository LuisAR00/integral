"""
=============================================================
  ConnectHub — Estimación de Almacenamiento en Red Social
  Método Numérico: Simpson 3/8 Compuesto
  Universidad del Sinú - Elías Bechara Zainúm
=============================================================
  Ejecutar con:  streamlit run app.py
=============================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.integrate import quad
import streamlit as st
import pandas as pd

# ── Configuración de la página ──────────────────────────────
st.set_page_config(
    page_title="ConnectHub — Almacenamiento",
    page_icon="📦",
    layout="wide",
)

# ── Estilo personalizado ────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h1 { font-size: 1.7rem !important; font-weight: 600 !important; }
    h2 { font-size: 1.15rem !important; font-weight: 500 !important; color: #555; }
    .metric-card {
        background: #f8f9fb;
        border: 1px solid #e4e6ea;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-label { font-size: 0.78rem; color: #888; margin-bottom: 4px; }
    .metric-value { font-size: 1.6rem; font-weight: 600; color: #1a1a2e; }
    .metric-sub   { font-size: 0.72rem; color: #aaa; margin-top: 2px; }
    .warn { color: #c0392b !important; }
    .ok   { color: #27ae60 !important; }
    .formula-box {
        background: #f0f4ff;
        border-left: 4px solid #4a6fa5;
        border-radius: 6px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0 1rem;
        font-family: monospace;
        font-size: 0.9rem;
        color: #2c3e50;
    }
    .stButton > button {
        background-color: #4a6fa5;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-size: 1rem;
        font-weight: 500;
        width: 100%;
    }
    .stButton > button:hover { background-color: #3a5f95; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
# FUNCIONES DEL MODELO MATEMÁTICO
# ═══════════════════════════════════════════════════════════

def U(t, u0, b):
    """Usuarios activos: crecimiento exponencial."""
    return u0 * np.exp(b * t)

def s(t, s0, amp):
    """Contenido por usuario (MB/mes): variación estacional."""
    return s0 + amp * np.sin(np.pi * t / 6)

def f(t, u0, b, s0, amp):
    """Integrando: almacenamiento generado en t (MB/mes)."""
    return U(t, u0, b) * s(t, s0, amp)


# ═══════════════════════════════════════════════════════════
# MÉTODO NUMÉRICO: SIMPSON 3/8 COMPUESTO
# ═══════════════════════════════════════════════════════════

def simpson_3_8(fn, a, b2, n):
    """
    Regla de Simpson 3/8 Compuesta.
    Requiere n múltiplo de 3. Aproxima ∫[a,b] fn(x) dx.
    """
    if n % 3 != 0:
        n = max(3, round(n / 3) * 3)

    h = (b2 - a) / n
    x = np.linspace(a, b2, n + 1)
    y = np.array([fn(xi) for xi in x])

    # Coeficientes: 1, 3, 3, 2, 3, 3, 2, ..., 3, 3, 1
    coef = np.ones(n + 1)
    for i in range(1, n):
        coef[i] = 2 if i % 3 == 0 else 3

    return (3 * h / 8) * np.dot(coef, y)


# ═══════════════════════════════════════════════════════════
# ENCABEZADO
# ═══════════════════════════════════════════════════════════

col_title, col_logo = st.columns([5, 1])
with col_title:
    st.markdown("## 📦 ConnectHub")
    st.markdown("**Estimación del almacenamiento acumulado generado por usuarios en una red social**")
    st.caption("Universidad del Sinú · Cálculo e Introducción a los Métodos Numéricos · Simpson 3/8 Compuesto")

st.divider()

# ═══════════════════════════════════════════════════════════
# PANEL DE PARÁMETROS (sidebar)
# ═══════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### ⚙️ Parámetros del modelo")
    st.markdown("---")

    st.markdown("**Función de usuarios activos**")
    st.markdown('<div class="formula-box">U(t) = U₀ · e^(b·t)</div>', unsafe_allow_html=True)

    u0 = st.number_input(
        "Usuarios iniciales U₀",
        min_value=1_000, max_value=10_000_000,
        value=50_000, step=1_000,
        help="Número de usuarios al inicio (t = 0)"
    )
    b = st.slider(
        "Tasa de crecimiento b (mensual)",
        min_value=0.01, max_value=0.30,
        value=0.08, step=0.01,
        format="%.2f",
        help="Qué tan rápido crece la plataforma mes a mes"
    )

    st.markdown("---")
    st.markdown("**Función de contenido por usuario**")
    st.markdown('<div class="formula-box">s(t) = s₀ + A·sen(πt/6)</div>', unsafe_allow_html=True)

    s0 = st.number_input(
        "Contenido base s₀ (MB/usuario/mes)",
        min_value=10, max_value=5_000,
        value=200, step=10,
        help="Cuánto sube el almacenamiento en picos estacionales"
    )
    amp = st.slider(
        "Amplitud estacional A (MB)",
        min_value=0, max_value=500,
        value=80, step=5,
        help="Variación de contenido en temporadas altas (Navidad, etc.)"
    )

    st.markdown("---")
    st.markdown("**Configuración de proyección**")

    T = st.slider(
        "Meses a proyectar",
        min_value=3, max_value=36,
        value=12, step=1
    )
    cap_tb = st.number_input(
        "Capacidad actual de servidores (TB)",
        min_value=1.0, max_value=10_000.0,
        value=10.0, step=1.0,
        help="Límite de almacenamiento disponible actualmente"
    )

    st.markdown("---")
    st.markdown("**Método numérico**")
    n_sub = st.select_slider(
        "Subintervalos n (múltiplo de 3)",
        options=[3, 6, 12, 30, 60, 150, 300, 600],
        value=300,
        help="Más subintervalos → mayor precisión"
    )

    calcular = st.button("▶ Calcular", use_container_width=True)


# ═══════════════════════════════════════════════════════════
# CÁLCULO PRINCIPAL
# ═══════════════════════════════════════════════════════════

if calcular or True:   # ejecutar siempre (se recalcula al mover sliders)

    fn = lambda t: f(t, u0, b, s0, amp)

    # Almacenamiento acumulado y mensual
    meses_arr   = list(range(1, T + 1))
    acumulado   = []
    mensual_gen = []

    for m in meses_arr:
        acc  = simpson_3_8(fn, 0, m, n_sub) / 1e6
        prev = simpson_3_8(fn, 0, m - 1, n_sub) / 1e6 if m > 1 else 0.0
        acumulado.append(acc)
        mensual_gen.append(acc - prev)

    total_tb = acumulado[-1]

    # Referencia "exacta" con scipy
    ref_exacto, _ = quad(fn, 0, T)
    ref_tb        = ref_exacto / 1e6
    error_pct     = abs(ref_tb - total_tb) / abs(ref_tb) * 100 if ref_tb != 0 else 0

    # Mes en que supera capacidad
    ruptura_mes = next((i + 1 for i, v in enumerate(acumulado) if v > cap_tb), None)

    usuarios_final = int(U(T, u0, b))

    # ── Métricas principales ──────────────────────────────
    st.markdown("### Resultados principales")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("📦 Almacenamiento total", f"{total_tb:.2f} TB", f"al mes {T}")
    with c2:
        st.metric("👥 Usuarios al final", f"{usuarios_final:,}", f"mes {T}")
    with c3:
        color_err = "normal"
        st.metric("🎯 Error relativo", f"{error_pct:.6f}%", f"n = {n_sub}")
    with c4:
        if ruptura_mes:
            st.metric("⚠️ Supera capacidad", f"Mes {ruptura_mes}", f"límite: {cap_tb} TB", delta_color="inverse")
        else:
            st.metric("✅ Capacidad", "No superada", f"en {T} meses")

    st.divider()

    # ═══════════════════════════════════════════════════════
    # GRÁFICAS
    # ═══════════════════════════════════════════════════════

    st.markdown("### Visualizaciones")

    # Colores por estado (rojo si supera, azul si no)
    bar_colors = ["#c0392b" if v > cap_tb else "#4a6fa5" for v in acumulado]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"ConnectHub · Proyección de almacenamiento a {T} meses\nSimpon 3/8 Compuesto  |  n = {n_sub}",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.subplots_adjust(hspace=0.45, wspace=0.35)

    # --- Gráfica 1: U(t) y s(t) en ejes duales ---
    ax1  = axes[0, 0]
    ax1b = ax1.twinx()
    t_cont = np.linspace(0, T, 400)
    ax1.plot(t_cont, U(t_cont, u0, b), color="#4a6fa5", lw=2, label="U(t) — Usuarios")
    ax1b.plot(t_cont, s(t_cont, s0, amp), color="#e67e22", lw=2, ls="--", label="s(t) — MB/usuario")
    ax1.set_xlabel("Tiempo (meses)", fontsize=9)
    ax1.set_ylabel("Usuarios activos", fontsize=9, color="#4a6fa5")
    ax1b.set_ylabel("MB / usuario / mes", fontsize=9, color="#e67e22")
    ax1.set_title("Funciones del modelo", fontsize=10, fontweight="bold")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1000:.0f}k" if x >= 1000 else f"{x:.0f}"))
    ax1.legend(loc="upper left", fontsize=8)
    ax1b.legend(loc="lower right", fontsize=8)
    ax1.grid(True, alpha=0.25)

    # --- Gráfica 2: Integrando f(t) con área sombreada ---
    ax2   = axes[0, 1]
    f_vals = f(t_cont, u0, b, s0, amp) / 1e6
    ax2.fill_between(t_cont, f_vals, alpha=0.25, color="#27ae60")
    ax2.plot(t_cont, f_vals, color="#27ae60", lw=2)
    # Marcar nodos de Simpson
    t_nodos = np.linspace(0, T, min(n_sub + 1, 31))
    ax2.plot(t_nodos, f(t_nodos, u0, b, s0, amp) / 1e6, "o",
             color="#1e8449", ms=3.5, label="Nodos Simpson", zorder=5)
    ax2.set_xlabel("Tiempo (meses)", fontsize=9)
    ax2.set_ylabel("TB generados / mes", fontsize=9)
    ax2.set_title("Integrando  f(t) = U(t) · s(t)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.25)

    # --- Gráfica 3: Barras acumuladas por mes ---
    ax3 = axes[1, 0]
    bars = ax3.bar(meses_arr, acumulado, color=bar_colors, edgecolor="white", linewidth=0.5)
    ax3.axhline(y=cap_tb, color="#c0392b", ls="--", lw=1.5, label=f"Capacidad: {cap_tb} TB")
    ax3.set_xlabel("Mes", fontsize=9)
    ax3.set_ylabel("TB acumulados", fontsize=9)
    ax3.set_title("Almacenamiento acumulado por mes", fontsize=10, fontweight="bold")
    ax3.set_xticks(meses_arr)
    ax3.set_xticklabels([f"M{m}" for m in meses_arr], fontsize=7.5)
    for bar, val in zip(bars, acumulado):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + cap_tb * 0.01,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    patch_ok   = mpatches.Patch(color="#4a6fa5", label="Dentro de capacidad")
    patch_warn = mpatches.Patch(color="#c0392b", label="Supera capacidad")
    ax3.legend(handles=[patch_ok, patch_warn,
               plt.Line2D([0],[0], color="#c0392b", ls="--", lw=1.5, label=f"Capacidad: {cap_tb} TB")],
               fontsize=7.5)
    ax3.grid(True, alpha=0.25, axis="y")

    # --- Gráfica 4: Convergencia del error ---
    ax4 = axes[1, 1]
    ns_conv  = [3, 6, 12, 30, 60, 150, 300, 600]
    err_conv = []
    for ni in ns_conv:
        approx = simpson_3_8(fn, 0, T, ni) / 1e6
        err_conv.append(abs(ref_tb - approx) / abs(ref_tb) * 100 if ref_tb != 0 else 0)
    ax4.loglog(ns_conv, err_conv, "o-", color="#8e44ad", lw=2, ms=5)
    ax4.axvline(x=n_sub, color="#e67e22", ls="--", lw=1, label=f"n actual = {n_sub}")
    ax4.set_xlabel("Número de subintervalos n", fontsize=9)
    ax4.set_ylabel("Error relativo (%)", fontsize=9)
    ax4.set_title("Convergencia de Simpson 3/8", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=8)
    ax4.grid(True, which="both", alpha=0.25)
    for ni, err in zip(ns_conv, err_conv):
        ax4.annotate(f"n={ni}", (ni, err), textcoords="offset points",
                     xytext=(4, 4), fontsize=7, color="#555")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()

    # ═══════════════════════════════════════════════════════
    # TABLAS DE RESULTADOS
    # ═══════════════════════════════════════════════════════

    col_t1, col_t2 = st.columns([3, 2])

    with col_t1:
        st.markdown("### 📋 Tabla detallada por mes")

        filas = []
        for i, m in enumerate(meses_arr):
            t_mid   = m - 0.5
            u_mes   = int(U(m, u0, b))
            s_mes   = round(s(t_mid, s0, amp), 2)
            gen_mes = round(mensual_gen[i], 4)
            acu_mes = round(acumulado[i], 4)
            estado  = "⚠️ Supera capacidad" if acumulado[i] > cap_tb else "✅ OK"
            filas.append({
                "Mes": m,
                "Usuarios activos": f"{u_mes:,}",
                "MB/usuario/mes": s_mes,
                "Generado (TB)": gen_mes,
                "Acumulado (TB)": acu_mes,
                "Estado": estado,
            })

        df = pd.DataFrame(filas)

        def colorear(row):
            color = "background-color: #fdecea; color: #922b21;" \
                    if "Supera" in row["Estado"] else ""
            return [color] * len(row)

        st.dataframe(
            df.style.apply(colorear, axis=1),
            use_container_width=True,
            hide_index=True
        )

    with col_t2:
        st.markdown("### 🔬 Convergencia del método")

        filas_conv = []
        for ni, err in zip(ns_conv, err_conv):
            approx = simpson_3_8(fn, 0, T, ni) / 1e6
            filas_conv.append({
                "n": ni,
                "Resultado (TB)": round(approx, 6),
                "Error relativo (%)": f"{err:.8f}",
            })

        df_conv = pd.DataFrame(filas_conv)
        st.dataframe(df_conv, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("**Modelo matemático**")
        st.latex(r"U(t) = U_0 \cdot e^{b \cdot t}")
        st.latex(r"s(t) = s_0 + A \cdot \sin\!\left(\frac{\pi t}{6}\right)")
        st.latex(r"S(T) = \int_0^T U(t)\cdot s(t)\, dt")
        st.markdown("**Fórmula de Simpson 3/8 compuesto:**")
        st.latex(r"\int_a^b f(x)\,dx \approx \frac{3h}{8}\left[f(x_0)+3f(x_1)+3f(x_2)+2f(x_3)+\cdots+f(x_n)\right]")

    st.divider()
    st.caption("ConnectHub · Universidad del Sinú — Elías Bechara Zainúm · Cálculo e Introducción a los Métodos Numéricos")