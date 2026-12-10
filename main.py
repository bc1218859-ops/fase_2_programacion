from io import StringIO
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


st.set_page_config(
    page_title="Motor Matricial de Cerchas — Fase 2 ABP",
    layout="wide",
)


def datos_patron_oro():
    """Datos del Patrón Oro de Fase2_Cerchas_Final.sm."""
    # [ID_Nudo, X (m), Y (m), Cx (kN), Cy (kN), ApoyoX, ApoyoY]
    nodos = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        [2.0, 3.0, 4.0, 0.0, -8.0, 0.0, 0.0],
        [3.0, 6.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ], dtype=float)

    # [ID_Barra, N1, N2]
    barras = np.array([
        [1.0, 1.0, 2.0],
        [2.0, 2.0, 3.0],
        [3.0, 1.0, 3.0],
    ], dtype=float)

    return nodos, barras


def parsear_texto_cercha(contenido: str):
    """
    Lee un texto o archivo cercha.txt con secciones NODOS y BARRAS.
    Acepta comas, punto y coma, tabulaciones o espacios, y comentarios con #.
    """
    seccion = None
    filas_nodos = []
    filas_barras = []

    for linea in contenido.splitlines():
        limpia = linea.split("#", 1)[0].strip()
        if not limpia:
            continue
        upper = limpia.upper()
        if "NODOS" in upper and len(limpia) <= 20:
            seccion = "NODOS"
            continue
        if "BARRAS" in upper and len(limpia) <= 20:
            seccion = "BARRAS"
            continue

        partes = [p.strip() for p in limpia.replace(";", ",").replace("\t", " ").split(",")]
        if len(partes) == 1 and " " in partes[0]:
            partes = partes[0].split()

        if seccion == "NODOS" and len(partes) == 7:
            filas_nodos.append([float(x) for x in partes])
        elif seccion == "BARRAS" and len(partes) == 3:
            filas_barras.append([float(x) for x in partes])

    if not filas_nodos or not filas_barras:
        raise ValueError("No se encontraron filas válidas de NODOS (7 cols) y BARRAS (3 cols).")

    return np.array(filas_nodos, dtype=float), np.array(filas_barras, dtype=float)


def analizar_cercha(nodos: np.ndarray, barras: np.ndarray, tol: float = 1e-3, tol_det: float = 1e-12):
    rep = {}

    # 1. Dimensiones
    err_dim = 0
    if nodos.ndim != 2 or barras.ndim != 2 or np.isnan(nodos).any() or np.isnan(barras).any():
        err_dim = 1
    else:
        j, col_n = nodos.shape
        m, col_b = barras.shape
        if col_n != 7 or col_b != 3 or j < 2 or m < 1:
            err_dim = 1

    rep["CHK_DIM"] = (
        "OK: DIMENSIONES VÁLIDAS (7 y 3 cols; j≥2, m≥1)"
        if err_dim == 0
        else "DETENIDO: DIMENSIONES INVÁLIDAS EN NODOS O BARRAS"
    )

    # 2. IDs consecutivos de nudos (1..j)
    err_id = 0
    if err_dim == 0:
        j = nodos.shape[0]
        for i in range(1, j + 1):
            if nodos[i - 1, 0] != i:
                err_id += 1
    else:
        err_id = 1
    rep["CHK_ID"] = (
        "OK: IDs DE NUDOS CONSECUTIVOS (1..j)"
        if err_id == 0
        else "DETENIDO: IDs DE NUDOS NO CONSECUTIVOS"
    )

    # 3. IDs consecutivos de barras (1..m)
    err_id_bar = 0
    if err_dim == 0:
        m = barras.shape[0]
        for k in range(1, m + 1):
            if barras[k - 1, 0] != k:
                err_id_bar += 1
    else:
        err_id_bar = 1
    rep["CHK_ID_BAR"] = (
        "OK: IDs DE BARRAS CONSECUTIVOS (1..m)"
        if err_id_bar == 0
        else "DETENIDO: IDs DE BARRAS NO CONSECUTIVOS"
    )

    # 4. Apoyos válidos en {0, 1}
    err_apoyos = 0
    if err_dim == 0:
        j = nodos.shape[0]
        for i in range(j):
            ax, ay = nodos[i, 5], nodos[i, 6]
            if (ax not in (0.0, 1.0)) or (ay not in (0.0, 1.0)):
                err_apoyos += 1
    else:
        err_apoyos = 1
    rep["CHK_APOYOS"] = (
        "OK: APOYOS VÁLIDOS (0 o 1)"
        if err_apoyos == 0
        else "DETENIDO: APOYO DISTINTO DE 0 O 1"
    )

    # 5. Nudos existentes, enteros y distintos
    err_nodos = 0
    if err_dim == 0:
        j = nodos.shape[0]
        m = barras.shape[0]
        for k in range(m):
            n1, n2 = barras[k, 1], barras[k, 2]
            if n1 < 1 or n1 > j or round(n1) != n1:
                err_nodos += 1
            if n2 < 1 or n2 > j or round(n2) != n2:
                err_nodos += 1
            if n1 == n2:
                err_nodos += 1
    else:
        err_nodos = 1
    rep["CHK_NODOS"] = (
        "OK: NUDOS EXISTENTES Y ENTEROS (N1 ≠ N2)"
        if err_nodos == 0
        else "DETENIDO: NUDO INEXISTENTE, DECIMAL O N1=N2"
    )

    # 6. Coordenadas sin superposición
    err_coord = 0
    if err_dim == 0:
        j = nodos.shape[0]
        for i1 in range(j - 1):
            for i2 in range(i1 + 1, j):
                d = math.hypot(nodos[i2, 1] - nodos[i1, 1], nodos[i2, 2] - nodos[i1, 2])
                if d <= tol:
                    err_coord += 1
    else:
        err_coord = 1
    rep["CHK_COORD"] = (
        "OK: SIN NUDOS SUPERPUESTOS"
        if err_coord == 0
        else "DETENIDO: NUDOS CON COORDENADAS DUPLICADAS"
    )

    # 7. Longitudes válidas (L > tol)
    err_long = 0
    if err_dim == 0 and err_nodos == 0:
        m = barras.shape[0]
        for k in range(m):
            n1 = int(barras[k, 1]) - 1
            n2 = int(barras[k, 2]) - 1
            lk = math.hypot(nodos[n2, 1] - nodos[n1, 1], nodos[n2, 2] - nodos[n1, 2])
            if lk <= tol:
                err_long += 1
    else:
        err_long = 1
    rep["CHK_LONG"] = (
        "OK: LONGITUDES VÁLIDAS (L > tol)"
        if err_long == 0
        else "DETENIDO: BARRA DE LONGITUD CERO O NUDO INVÁLIDO"
    )

    # 8. Sin barras duplicadas
    err_dup = 0
    if err_dim == 0:
        m = barras.shape[0]
        if m > 1:
            for k1 in range(m - 1):
                a1, a2 = barras[k1, 1], barras[k1, 2]
                for k2 in range(k1 + 1, m):
                    b1, b2 = barras[k2, 1], barras[k2, 2]
                    if (a1 == b1 and a2 == b2) or (a1 == b2 and a2 == b1):
                        err_dup += 1
    else:
        err_dup = 1
    rep["CHK_DUP"] = (
        "OK: SIN BARRAS DUPLICADAS"
        if err_dup == 0
        else "DETENIDO: BARRA DUPLICADA O DIMENSIÓN INVÁLIDA"
    )

    # 9. Reacciones r y grado de hiperestaticidad GH
    if err_dim == 0 and err_apoyos == 0:
        j = nodos.shape[0]
        m = barras.shape[0]
        r = int(np.sum(nodos[:, 5]) + np.sum(nodos[:, 6]))
        gh = m + r - 2 * j
    else:
        r = "DETENIDO"
        gh = "DETENIDO"

    rep["r"] = r
    rep["GH"] = gh

    if isinstance(r, int):
        err_r = 0 if r >= 3 else 1
        rep["CHK_R"] = (
            "OK: REACCIONES MÍNIMAS (r ≥ 3)"
            if err_r == 0
            else "DETENIDO: APOYOS INSUFICIENTES (r < 3)"
        )
    else:
        err_r = 1
        rep["CHK_R"] = "DETENIDO: REVISAR DIMENSIONES O APOYOS"

    if isinstance(gh, int):
        if gh == 0:
            err_iso = 0
            rep["CHK_ISO"] = "OK: CERCHA ISOSTÁTICA (GH = 0)"
        elif gh < 0:
            err_iso = 1
            rep["CHK_ISO"] = "DETENIDO: HIPOSTÁTICA O MECANISMO (GH < 0)"
        else:
            err_iso = 1
            rep["CHK_ISO"] = "DETENIDO: HIPERESTÁTICA (GH > 0)"
    else:
        err_iso = 1
        rep["CHK_ISO"] = "DETENIDO: REVISAR DIMENSIONES O APOYOS"

    err_top = err_dim + err_id + err_id_bar + err_apoyos + err_nodos
    err_est = err_coord + err_long + err_dup + err_r + err_iso
    valido = 1 if (err_top + err_est) == 0 else 0

    rep["VALIDO"] = valido
    rep["CHK_VALIDO"] = (
        "OK: DATOS VÁLIDOS — CONTINUAR CÁLCULO"
        if valido == 1
        else "DETENIDO: CORREGIR ERRORES DE ENTRADA"
    )

    if valido != 1:
        rep["DICTAMEN"] = "DETENIDO / RECHAZADO: REVISAR VALIDACIONES, ESTABILIDAD O EQUILIBRIO"
        return rep

    j = nodos.shape[0]
    m = barras.shape[0]

    # 3. Geometría
    geom = np.zeros((m, 4), dtype=float)
    for k in range(m):
        n1 = int(barras[k, 1]) - 1
        n2 = int(barras[k, 2]) - 1
        dx = nodos[n2, 1] - nodos[n1, 1]
        dy = nodos[n2, 2] - nodos[n1, 2]
        lk = math.hypot(dx, dy)
        geom[k, 0] = barras[k, 0]
        geom[k, 1] = lk
        geom[k, 2] = dx / lk
        geom[k, 3] = dy / lk

    # 3.1 Matriz A y vector b
    A = np.zeros((2 * j, 2 * j), dtype=float)
    for k in range(m):
        n1 = int(barras[k, 1]) - 1
        n2 = int(barras[k, 2]) - 1
        cx, cy = geom[k, 2], geom[k, 3]
        A[2 * n1, k] += cx
        A[2 * n1 + 1, k] += cy
        A[2 * n2, k] -= cx
        A[2 * n2 + 1, k] -= cy

    col = m
    for i in range(j):
        if int(nodos[i, 5]) == 1:
            A[2 * i, col] = 1.0
            col += 1
        if int(nodos[i, 6]) == 1:
            A[2 * i + 1, col] = 1.0
            col += 1

    b = np.zeros((2 * j, 1), dtype=float)
    for i in range(j):
        b[2 * i, 0] = -nodos[i, 3]
        b[2 * i + 1, 0] = -nodos[i, 4]

    # 4. Estabilidad y solución
    det_A = float(np.linalg.det(A))
    estable = 1 if abs(det_A) > tol_det else 0

    rep["GEOM"] = geom
    rep["A"] = A
    rep["b"] = b
    rep["detA"] = det_A
    rep["ESTABLE"] = estable
    rep["CHK_ESTAB"] = (
        "OK: ESTABLE GEOMÉTRICAMENTE"
        if estable == 1
        else "DETENIDO: INESTABLE O MECANISMO"
    )

    if estable != 1:
        rep["DICTAMEN"] = "DETENIDO / RECHAZADO: REVISAR VALIDACIONES, ESTABILIDAD O EQUILIBRIO"
        return rep

    X = np.linalg.solve(A, b)

    # 5. Fuerzas internas
    fuerzas = []
    for k in range(m):
        fk = float(X[k, 0])
        if abs(fk) <= tol:
            fk = 0.0
            estado = "FUERZA CERO"
        elif fk > 0:
            estado = "TRACCIÓN"
        else:
            estado = "COMPRESIÓN"
        fuerzas.append({
            "Barra": int(barras[k, 0]),
            "N1": int(barras[k, 1]),
            "N2": int(barras[k, 2]),
            "Fuerza (kN)": round(fk, 4),
            "Estado": estado,
        })

    # 6. Reacciones
    reacciones = []
    idx = 0
    for i in range(j):
        nid = int(nodos[i, 0])
        if int(nodos[i, 5]) == 1:
            val = float(X[m + idx, 0])
            idx += 1
            if abs(val) <= tol:
                val = 0.0
            reacciones.append({"Nudo": nid, "Dirección": "Rx", "Reacción (kN)": round(val, 4)})
        if int(nodos[i, 6]) == 1:
            val = float(X[m + idx, 0])
            idx += 1
            if abs(val) <= tol:
                val = 0.0
            reacciones.append({"Nudo": nid, "Dirección": "Ry", "Reacción (kN)": round(val, 4)})

    # 7.1 Equilibrio nodal
    err_eq = float(np.max(np.abs(A @ X - b)))
    ok_nodal = 1 if err_eq <= tol else 0

    # 7.2 Equilibrio global externo
    sfx = float(np.sum(nodos[:, 3]))
    sfy = float(np.sum(nodos[:, 4]))
    smo = float(np.sum(nodos[:, 1] * nodos[:, 4] - nodos[:, 2] * nodos[:, 3]))

    idx_g = 0
    for i in range(j):
        xi, yi = nodos[i, 1], nodos[i, 2]
        if int(nodos[i, 5]) == 1:
            rx = float(X[m + idx_g, 0])
            idx_g += 1
            sfx += rx
            smo -= yi * rx
        if int(nodos[i, 6]) == 1:
            ry = float(X[m + idx_g, 0])
            idx_g += 1
            sfy += ry
            smo += xi * ry

    if abs(sfx) <= tol:
        sfx = 0.0
    if abs(sfy) <= tol:
        sfy = 0.0
    if abs(smo) <= tol:
        smo = 0.0

    eq_global = np.array([[sfx, sfy, smo]], dtype=float)
    ok_global = 1 if (abs(sfx) <= tol and abs(sfy) <= tol and abs(smo) <= tol) else 0

    ok_total = valido + estable + ok_nodal + ok_global
    dictamen = (
        "APROBADO: PATRÓN ORO VERIFICADO (GH = 0, ESTABLE Y EN EQUILIBRIO)"
        if ok_total == 4
        else "DETENIDO / RECHAZADO: REVISAR VALIDACIONES, ESTABILIDAD O EQUILIBRIO"
    )

    rep.update({
        "X": X,
        "FUERZAS": fuerzas,
        "REACCIONES": reacciones,
        "err_eq": err_eq,
        "CHK_EQUIL": "OK: EQUILIBRIO NODAL VERIFICADO" if ok_nodal == 1 else "ERROR: NO CUMPLE EQUILIBRIO NODAL",
        "EQ_GLOBAL": eq_global,
        "CHK_EQ_GLOBAL": "OK: EQUILIBRIO GLOBAL VERIFICADO" if ok_global == 1 else "ERROR: NO CUMPLE EQUILIBRIO GLOBAL",
        "DICTAMEN": dictamen,
    })
    return rep


def graficar_cercha(nodos: np.ndarray, barras: np.ndarray, rep: dict):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Diagrama de Cercha y Fuerzas Axiales (kN)")

    fuerzas_map = {f["Barra"]: f for f in rep.get("FUERZAS", [])}

    for k in range(barras.shape[0]):
        bid = int(barras[k, 0])
        n1 = int(barras[k, 1]) - 1
        n2 = int(barras[k, 2]) - 1
        x1, y1 = nodos[n1, 1], nodos[n1, 2]
        x2, y2 = nodos[n2, 1], nodos[n2, 2]

        f_info = fuerzas_map.get(bid)
        if f_info:
            estado = f_info["Estado"]
            fk = f_info["Fuerza (kN)"]
            color = "#1f77b4" if estado == "TRACCIÓN" else ("#d62728" if estado == "COMPRESIÓN" else "#7f7f7f")
            etiqueta = f"B{bid}: {fk:+.2f} kN"
        else:
            color = "#333333"
            etiqueta = f"B{bid}"

        ax.plot([x1, x2], [y1, y2], color=color, linewidth=2.5, zorder=2)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, etiqueta, fontsize=8.5, ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, alpha=0.85), zorder=4)

    for i in range(nodos.shape[0]):
        nid = int(nodos[i, 0])
        xi, yi = nodos[i, 1], nodos[i, 2]
        cx, cy = nodos[i, 3], nodos[i, 4]
        ax_ap, ay_ap = int(nodos[i, 5]), int(nodos[i, 6])

        ax.scatter([xi], [yi], color="black", s=55, zorder=5)
        ax.text(xi, yi - 0.25, f"N{nid} ({xi:g},{yi:g})", fontsize=8.5, fontweight="bold", ha="center", va="top")

        if ax_ap == 1:
            ax.scatter([xi], [yi], marker="^", s=140, facecolors="none", edgecolors="green", linewidths=1.8, zorder=3)
        if ay_ap == 1:
            ax.scatter([xi], [yi], marker="s", s=110, facecolors="none", edgecolors="green", linewidths=1.8, zorder=3)

        if abs(cx) > 0 or abs(cy) > 0:
            ax.quiver(xi, yi, cx, cy, angles="xy", scale_units="xy", scale=4.0, color="darkorange", width=0.008, zorder=6)

    plt.tight_layout()
    return fig


def render_app():
    st.title("Motor Matricial de Análisis de Cerchas Planas Isostáticas (GH = 0)")
    st.caption("Unidades: m y kN | Ejes: +X derecha, +Y arriba | Tracción (+), Compresión (-)")

    nodos_def, barras_def = datos_patron_oro()

    with st.sidebar:
        st.header("Entrada y Tolerancias")
        fuente = st.radio("Origen de datos:", ["Patrón Oro (por defecto)", "Subir archivo cercha.txt"])
        tol = st.number_input("Tolerancia (tol)", value=0.001, format="%.6f")
        tol_det = st.number_input("Tolerancia singularidad (tol_det)", value=1e-12, format="%.1e")

        if fuente == "Subir archivo cercha.txt":
            archivo = st.file_uploader("Selecciona cercha.txt", type=["txt"])
            if archivo is not None:
                try:
                    nodos_def, barras_def = parsear_texto_cercha(archivo.getvalue().decode("utf-8"))
                    st.success("Archivo cargado correctamente.")
                except Exception as e:
                    st.error(f"Error al leer archivo: {e}")

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        st.subheader("1. NODOS [ID, X, Y, Cx, Cy, ApoyoX, ApoyoY]")
        df_nodos = st.data_editor(
            nodos_def,
            column_config={
                0: st.column_config.NumberColumn("ID_Nudo", step=1),
                1: st.column_config.NumberColumn("X (m)"),
                2: st.column_config.NumberColumn("Y (m)"),
                3: st.column_config.NumberColumn("Cx (kN)"),
                4: st.column_config.NumberColumn("Cy (kN)"),
                5: st.column_config.NumberColumn("ApoyoX", step=1),
                6: st.column_config.NumberColumn("ApoyoY", step=1),
            },
            num_rows="dynamic",
            use_container_width=True,
            key="editor_nodos",
        )

    with col_in2:
        st.subheader("2. BARRAS [ID_Barra, N1, N2]")
        df_barras = st.data_editor(
            barras_def,
            column_config={
                0: st.column_config.NumberColumn("ID_Barra", step=1),
                1: st.column_config.NumberColumn("N1", step=1),
                2: st.column_config.NumberColumn("N2", step=1),
            },
            num_rows="dynamic",
            use_container_width=True,
            key="editor_barras",
        )

    nodos = np.array(df_nodos, dtype=float)
    barras = np.array(df_barras, dtype=float)

    rep = analizar_cercha(nodos, barras, tol=tol, tol_det=tol_det)

    st.divider()
    st.subheader("Dictamen Técnico Final")
    if "APROBADO" in rep["DICTAMEN"]:
        st.success(rep["DICTAMEN"])
    else:
        st.error(rep["DICTAMEN"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reacciones (r)", str(rep["r"]))
    m2.metric("Grado Hiperestaticidad (GH)", str(rep["GH"]))
    m3.metric("det(A)", f"{rep['detA']:.4f}" if "detA" in rep else "—")
    m4.metric("Máx residuo |A·X - b|", f"{rep['err_eq']:.2e}" if "err_eq" in rep else "—")

    with st.expander("Ver todas las validaciones de entrada e isostaticidad"):
        for k in [
            "CHK_DIM", "CHK_ID", "CHK_ID_BAR", "CHK_APOYOS", "CHK_NODOS",
            "CHK_COORD", "CHK_LONG", "CHK_DUP", "CHK_R", "CHK_ISO", "CHK_VALIDO",
        ]:
            st.write(f"- **{k}:** {rep[k]}")

    if rep.get("VALIDO") == 1 and rep.get("ESTABLE") == 1:
        st.divider()
        col_g, col_t = st.columns([1.25, 1])

        with col_g:
            st.subheader("Diagrama de Cercha")
            fig = graficar_cercha(nodos, barras, rep)
            st.pyplot(fig)

        with col_t:
            st.subheader("Fuerzas Internas en Barras")
            st.dataframe(rep["FUERZAS"], use_container_width=True, hide_index=True)

            st.subheader("Reacciones en Apoyos")
            st.dataframe(rep["REACCIONES"], use_container_width=True, hide_index=True)

            st.subheader("Equilibrio Nodal y Global")
            st.write(f"- {rep['CHK_EQUIL']} (`max |A·X - b| = {rep['err_eq']:.6g}`)")
            sfx, sfy, smo = rep["EQ_GLOBAL"][0]
            st.write(f"- {rep['CHK_EQ_GLOBAL']} (`[ΣFx, ΣFy, ΣMo] = [{sfx:.4f}, {sfy:.4f}, {smo:.4f}]`)")

        with st.expander("Ver matrices GEOM, A, b y vector solución X"):
            st.write("**GEOM [ID_Barra, L (m), cos θ, sen θ]**")
            st.dataframe(np.round(rep["GEOM"], 4), use_container_width=True)
            st.write("**Matriz A**")
            st.dataframe(np.round(rep["A"], 4), use_container_width=True)
            st.write("**Vector b**")
            st.dataframe(np.round(rep["b"], 4), use_container_width=True)
            st.write("**Vector solución X**")
            st.dataframe(np.round(rep["X"], 4), use_container_width=True)


render_app()