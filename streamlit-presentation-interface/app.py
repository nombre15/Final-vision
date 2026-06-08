"""
Presentación del Proyecto Final - Visión por Computador e IA.

Interfaz conectada a Final-vision: lee el dataset YOLO, las metricas de
entrenamiento, los pesos y las detecciones ya ejecutadas desde esa carpeta.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from final_vision_data import build_project_snapshot


# --------------------------------------------------------------------------- #
# Configuracion general
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Detección de Basura Marina · YOLO",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta
TEAL = "#2dd4bf"
BLUE = "#3b82f6"
AMBER = "#f59e0b"
GREEN = "#a3e635"
PINK = "#f472b6"
SLATE = "#94a3b8"
GRID = "rgba(148,163,184,0.15)"


# --------------------------------------------------------------------------- #
# Estilos
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.2rem; max-width: 1200px; }
      .hero-title { font-size: 2.6rem; font-weight: 800; line-height: 1.1;
                    margin-bottom: .4rem; letter-spacing: -0.02em; }
      .hero-sub { font-size: 1.05rem; color: #94a3b8; max-width: 780px; }
      .pill { display:inline-block; padding: 4px 12px; border-radius: 999px;
              background: rgba(45,212,191,0.12); color:#2dd4bf;
              font-size:.8rem; font-weight:600; margin-bottom: 1rem;
              border: 1px solid rgba(45,212,191,0.3);}
      .metric-card { background:#121c2e; border:1px solid rgba(148,163,184,0.15);
                     border-radius:8px; padding:1.05rem 1.15rem; height:100%;}
      .metric-label { color:#94a3b8; font-size:.78rem; font-weight:600;
                      text-transform:uppercase; letter-spacing:.04em;}
      .metric-value { font-size:1.85rem; font-weight:800; line-height:1.12; margin-top:.2rem;}
      .metric-help { color:#64748b; font-size:.78rem; margin-top:.35rem;}
      .section-h { font-size:1.55rem; font-weight:700; margin: .2rem 0 .2rem;}
      .muted { color:#94a3b8; }
      .chip { display:inline-block; padding:3px 10px; border-radius:8px;
              font-size:.78rem; font-weight:600; margin:2px 4px 2px 0;}
      .source { color:#64748b; font-size:.78rem; word-break:break-word; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=10)
def load_project() -> dict[str, object]:
    return build_project_snapshot()


try:
    project = load_project()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

df: pd.DataFrame = project["results"]
classes = project["classes"]
dataset = project["dataset"]
artifacts = project["artifacts"]
train_args = project["args"]

last = df.iloc[-1]
last_epoch = int(last["epoch"])
best_map = float(df["metrics/mAP50(B)"].max())
best_map_epoch = int(df.loc[df["metrics/mAP50(B)"].idxmax(), "epoch"])
best_map_5095 = float(df["metrics/mAP50-95(B)"].max())
precision = float(last["metrics/precision(B)"])
recall = float(last["metrics/recall(B)"])
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
results_updated = datetime.fromtimestamp(float(project["results_mtime"])).strftime("%d/%m/%Y %I:%M %p")


def display_path(path: object) -> str:
    if not path:
        return "No disponible"
    path = Path(path)
    for base in (ROOT.parent, ROOT):
        try:
            return str(path.relative_to(base))
        except ValueError:
            continue
    return str(path)


def metric_card(col, label: str, value: str, help_text: str = "") -> None:
    col.markdown(
        f"""<div class="metric-card">
              <div class="metric-label">{label}</div>
              <div class="metric-value">{value}</div>
              <div class="metric-help">{help_text}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def line_chart(traces, title: str, y_title: str, x_title: str = "Época"):
    fig = go.Figure()
    for name, ycol, color in traces:
        if ycol not in df.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=df["epoch"],
                y=df[ycol],
                mode="lines",
                name=name,
                line=dict(color=color, width=2.5),
            )
        )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title=x_title, gridcolor=GRID, zeroline=False),
        yaxis=dict(title=y_title, gridcolor=GRID, zeroline=False),
    )
    return fig


def bar_chart(dataframe: pd.DataFrame, x_col: str, y_col: str, title: str):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=dataframe[x_col], y=dataframe[y_col], marker_color=TEAL))
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=340,
        margin=dict(l=10, r=10, t=50, b=10),
        xaxis=dict(gridcolor=GRID, zeroline=False),
        yaxis=dict(gridcolor=GRID, zeroline=False),
    )
    return fig


def first_label_example() -> str:
    dataset_dir = Path(project["dataset_dir"])
    for split in ("val", "train"):
        label_dir = dataset_dir / "labels" / split
        if not label_dir.exists():
            continue
        for label_file in sorted(label_dir.glob("*.txt")):
            text = label_file.read_text(encoding="utf-8").strip()
            if text:
                return f"{label_file.name}\n\n{text.splitlines()[0]}\n" + "\n".join(text.splitlines()[1:4])
    return "No se encontraron etiquetas con objetos."


def image_grid(paths: list[Path], captions: list[str] | None = None, limit: int = 6, columns: int = 3) -> None:
    shown = paths[:limit]
    if not shown:
        st.info("No hay imágenes disponibles en esta fuente.")
        return

    cols = st.columns(columns)
    for index, path in enumerate(shown):
        col = cols[index % columns]
        col.image(str(path), use_container_width=True)
        caption = captions[index] if captions and index < len(captions) else path.name
        col.caption(caption)


# --------------------------------------------------------------------------- #
# Sidebar / navegacion
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🌊 Basura Marina · YOLO")
    st.caption("Visión por Computador e IA · Proyecto Final (Guía 5)")
    section = st.radio(
        "Secciones de la presentación",
        [
            "Portada",
            "1 · Dataset",
            "2 · Modelo de IA",
            "3 · Entrenamiento",
            "4 · Validación (métricas)",
            "5 · Resultados",
            "Conclusiones",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Resumen real**")
    st.markdown(
        f"- Modelo base: **{train_args.get('model', 'YOLO')}**\n"
        f"- Clases: **{len(classes)}**\n"
        f"- Imágenes dataset: **{int(dataset['total_images'])}**\n"
        f"- Épocas en resultados: **{last_epoch}**\n"
        f"- Mejor mAP@50: **{best_map:.3f}**"
    )
    st.divider()
    st.markdown("**Fuentes conectadas**")
    st.markdown(f"<div class='source'>{display_path(project['results_csv'])}</div>", unsafe_allow_html=True)
    st.caption(f"Actualizado: {results_updated}")
    if st.button("Recargar datos"):
        load_project.clear()
        st.rerun()


# =========================================================================== #
# PORTADA
# =========================================================================== #
if section == "Portada":
    st.markdown('<span class="pill">PROYECTO FINAL · PARCIAL 2</span>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown(
            '<div class="hero-title">Detección de basura marina con visión por computador</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """<p> 
            Modelo de <b>aprendizaje profundo (deep learning)</b> basado en la
            arquitectura <b>YOLO</b> para detectar y clasificar residuos en
            imágenes de costas y cuerpos de agua: latas, espuma, plástico, botellas
            plásticas y objetos desconocidos. El objetivo es apoyar tareas de monitoreo
            ambiental y limpieza automatizada.
            </p>""",
            unsafe_allow_html=True,
        )
        st.write("")
        m = st.columns(4)
        metric_card(m[0], "Clases", str(len(classes)), "Leídas desde data.yaml")
        metric_card(m[1], "Dataset", str(int(dataset["total_images"])), "Imágenes train + val")
        metric_card(m[2], "mAP@50", f"{best_map:.3f}", f"Mejor · época {best_map_epoch}")
        metric_card(m[3], "Detecciones", str(project["prediction_count"]), "runs/detect/predict")
    with c2:
        hero = artifacts.get("hero")
        if hero:
            st.image(str(hero), use_container_width=True)
            st.caption(f"Imagen real tomada de {display_path(hero)}")

    st.divider()
    st.markdown("#### Estructura de la presentación")
    cols = st.columns(5)
    items = [
        ("1 · Dataset", "Conteos, clases y distribución real del dataset YOLO."),
        ("2 · Modelo", "Arquitectura, configuración y pesos encontrados."),
        ("3 · Entrenamiento", "Curvas de pérdida y proceso."),
        ("4 · Validación", "Precisión, recall, mAP, F1."),
        ("5 · Resultados", "Detecciones e interpretación."),
    ]
    for col, (title, desc) in zip(cols, items):
        col.markdown(f"**{title}**")
        col.caption(desc)


# =========================================================================== #
# 1 · DATASET
# =========================================================================== #
elif section == "1 · Dataset":
    st.markdown('<div class="section-h">1 · Conjunto de datos (Dataset)</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">El dataset se toma desde <b>Final-vision/marine-debris-yolo</b>. '
        "La interfaz cuenta imágenes, etiquetas y objetos directamente desde las carpetas "
        "<code>images/</code> y <code>labels/</code>.</p>",
        unsafe_allow_html=True,
    )

    splits = dataset["splits"]
    c = st.columns(4)
    metric_card(c[0], "Train", str(int(splits["train"]["images"])), "Imágenes")
    metric_card(c[1], "Validación", str(int(splits["val"]["images"])), "Imágenes")
    metric_card(c[2], "Objetos", str(int(dataset["total_objects"])), "Etiquetas YOLO")
    metric_card(c[3], "Clases", str(len(classes)), "Desde data.yaml")

    st.write("")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Clases anotadas")
        for key, label, color in classes:
            st.markdown(
                f'<span class="chip" style="background:{color}22;color:{color};'
                f'border:1px solid {color}55;">{label} · <code>{key}</code></span>',
                unsafe_allow_html=True,
            )
        st.write("")
        class_df = pd.DataFrame(dataset["class_distribution"])
        st.plotly_chart(bar_chart(class_df, "Traduccion", "Objetos", "Objetos por clase"), use_container_width=True)

    with right:
        st.markdown("#### Splits detectados")
        split_df = pd.DataFrame(
            [
                {
                    "Split": split,
                    "Imágenes": values["images"],
                    "Archivos label": values["label_files"],
                    "Imágenes con objetos": values["annotated_images"],
                    "Objetos": values["objects"],
                }
                for split, values in splits.items()
            ]
        )
        st.dataframe(split_df, hide_index=True, use_container_width=True)
        st.markdown("#### Ubicación real")
        st.markdown(f"<div class='source'>{display_path(project['dataset_dir'])}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='source'>{display_path(project['data_yaml'])}</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Distribución por clase")
    st.dataframe(pd.DataFrame(dataset["class_distribution"]), hide_index=True, use_container_width=True)

    with st.expander("Ver fragmento de una etiqueta YOLO real"):
        st.code(first_label_example(), language="text")
        st.caption("Formato: <clase> <x_centro> <y_centro> <ancho> <alto>, normalizado de 0 a 1.")

    labels_plot = artifacts.get("labels_plot")
    if labels_plot:
        st.markdown("#### Diagnóstico de etiquetas generado por YOLO")
        st.image(str(labels_plot), use_container_width=True)


# =========================================================================== #
# 2 · MODELO
# =========================================================================== #
elif section == "2 · Modelo de IA":
    st.markdown('<div class="section-h">2 · Modelo seleccionado: YOLO</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <p>
        Se eligió <b>YOLO (You Only Look Once)</b>, una red neuronal
        convolucional de detección de objetos en una sola pasada.
        </p>

        <p>
        La selección se sustenta por razones de <b>tarea</b>,
        <b>arquitectura</b> y <b>matemáticas</b>.
        </p>
        """,
        unsafe_allow_html=True,
    )

    a, b, c = st.columns(3)
    with a:
        st.markdown("#### Por la tarea")
        st.markdown(
            "No basta con clasificar una imagen completa: cada escena puede tener varios "
            "objetos. YOLO entrega **clase + caja** para cada residuo."
        )
    with b:
        st.markdown("#### Por la arquitectura")
        st.markdown(
            "YOLO es un detector *single-stage*: predice cajas y clases en una sola pasada, "
            "lo que lo hace rápido para video, cámaras o drones."
        )
    with c:
        st.markdown("#### Por la optimización")
        st.latex(r"\mathcal{L} = \mathcal{L}_{box} + \mathcal{L}_{cls} + \mathcal{L}_{dfl}")
        st.markdown("Combina localización, clasificación y precisión de bordes.")

    st.divider()
    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Configuración encontrada")
        config_rows = [
            ("Modelo base", train_args.get("model", "No disponible")),
            ("Tamaño de imagen", train_args.get("imgsz", "No disponible")),
            ("Batch", train_args.get("batch", "No disponible")),
            ("Dispositivo", train_args.get("device", "No disponible")),
            ("Optimizador", train_args.get("optimizer", "No disponible")),
            ("Preentrenado", train_args.get("pretrained", "No disponible")),
        ]
        st.dataframe(pd.DataFrame(config_rows, columns=["Campo", "Valor"]), hide_index=True, use_container_width=True)
        if project.get("args_file"):
            st.caption(f"Fuente: {display_path(project['args_file'])}")

    with right:
        st.markdown("#### Pesos del modelo")
        weights = project.get("weights")
        if weights:
            metric_card(st.columns(1)[0], "best.pt", f"{project['weights_size_mb']} MB", display_path(weights))
        else:
            st.warning("No se encontraron pesos best.pt o last.pt.")

    st.divider()
    st.markdown("#### Comparación con otras técnicas")
    cmp = pd.DataFrame(
        {
            "Técnica": ["CNN de clasificación", "Faster R-CNN", "YOLO"],
            "Localiza varios objetos": ["No", "Sí", "Sí"],
            "Velocidad": ["Alta", "Baja", "Alta"],
            "Apto para tiempo real": ["No", "Limitado", "Sí"],
            "Idoneidad": ["Insuficiente", "Pesado", "Elegido"],
        }
    )
    st.dataframe(cmp, hide_index=True, use_container_width=True)


# =========================================================================== #
# 3 · ENTRENAMIENTO
# =========================================================================== #
elif section == "3 · Entrenamiento":
    st.markdown('<div class="section-h">3 · Entrenamiento del modelo</div>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="muted">Las curvas se leen desde <b>{display_path(project["results_csv"])}</b>. '
        f"El archivo de resultados contiene <b>{last_epoch} épocas</b> registradas.</p>",
        unsafe_allow_html=True,
    )

    total_min = float(last["time"]) / 60.0
    c = st.columns(4)
    metric_card(c[0], "Épocas", str(last_epoch), "Registradas en results.csv")
    metric_card(c[1], "Tiempo total", f"{total_min:.0f} min", f"≈ {total_min / 60:.1f} h")
    metric_card(
        c[2],
        "box_loss",
        f"{df['train/box_loss'].iloc[0]:.2f} → {df['train/box_loss'].iloc[-1]:.2f}",
        "Entrenamiento",
    )
    metric_card(
        c[3],
        "cls_loss",
        f"{df['train/cls_loss'].iloc[0]:.2f} → {df['train/cls_loss'].iloc[-1]:.2f}",
        "Entrenamiento",
    )

    st.write("")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            line_chart(
                [
                    ("train/box_loss", "train/box_loss", BLUE),
                    ("train/cls_loss", "train/cls_loss", TEAL),
                    ("train/dfl_loss", "train/dfl_loss", AMBER),
                ],
                "Pérdidas de entrenamiento",
                "Pérdida",
            ),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            line_chart(
                [
                    ("val/box_loss", "val/box_loss", BLUE),
                    ("val/cls_loss", "val/cls_loss", TEAL),
                    ("val/dfl_loss", "val/dfl_loss", AMBER),
                ],
                "Pérdidas de validación",
                "Pérdida",
            ),
            use_container_width=True,
        )

    st.plotly_chart(
        line_chart([("learning rate", "lr/pg0", TEAL)], "Tasa de aprendizaje", "lr"),
        use_container_width=True,
    )

    results_plot = artifacts.get("results_plot")
    if results_plot:
        st.markdown("#### Resumen gráfico generado por YOLO")
        st.image(str(results_plot), use_container_width=True)

    train_batches = artifacts.get("train_batches", [])
    if train_batches:
        st.markdown("#### Batches reales de entrenamiento")
        image_grid(train_batches, limit=3, columns=3)


# =========================================================================== #
# 4 · VALIDACIÓN
# =========================================================================== #
elif section == "4 · Validación (métricas)":
    st.markdown('<div class="section-h">4 · Validación del modelo</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="muted">Se muestran métricas estándar de detección: precisión, recall, '
        "mAP@50, mAP@50-95 y F1 derivado de precisión/recall.</p>",
        unsafe_allow_html=True,
    )

    c = st.columns(5)
    metric_card(c[0], "Precisión", f"{precision:.3f}", "Última época")
    metric_card(c[1], "Recall", f"{recall:.3f}", "Última época")
    metric_card(c[2], "F1-score", f"{f1:.3f}", "Derivado")
    metric_card(c[3], "mAP@50", f"{float(last['metrics/mAP50(B)']):.3f}", "Última época")
    metric_card(c[4], "mAP@50-95", f"{float(last['metrics/mAP50-95(B)']):.3f}", "Última época")

    st.write("")
    st.markdown("#### Evolución de métricas")
    st.plotly_chart(
        line_chart(
            [
                ("Precisión", "metrics/precision(B)", BLUE),
                ("Recall", "metrics/recall(B)", TEAL),
                ("mAP@50", "metrics/mAP50(B)", AMBER),
                ("mAP@50-95", "metrics/mAP50-95(B)", GREEN),
            ],
            "Métricas de validación por época",
            "Valor",
        ),
        use_container_width=True,
    )

    st.divider()
    st.markdown("#### Matriz de confusión y curvas reales")
    tab_matrix, tab_curves, tab_batches = st.tabs(["Matriz", "Curvas", "Lotes val"])
    with tab_matrix:
        imgs = [artifacts.get("confusion_matrix"), artifacts.get("confusion_matrix_normalized")]
        cols = st.columns(2)
        for col, path in zip(cols, imgs):
            if path:
                col.image(str(path), use_container_width=True)
                col.caption(path.name)
    with tab_curves:
        curve_paths = [
            artifacts.get("pr_curve"),
            artifacts.get("f1_curve"),
            artifacts.get("precision_curve"),
            artifacts.get("recall_curve"),
        ]
        image_grid([path for path in curve_paths if path], limit=4, columns=2)
    with tab_batches:
        pairs = artifacts.get("validation_pairs", [])
        if pairs:
            tabs = st.tabs([f"Lote {index + 1}" for index in range(len(pairs))])
            for tab, pair in zip(tabs, pairs):
                with tab:
                    left, right = st.columns(2)
                    left.image(str(pair["labels"]), use_container_width=True)
                    left.caption("Etiquetas reales")
                    right.image(str(pair["pred"]), use_container_width=True)
                    right.caption("Predicción del modelo")
        else:
            st.info("No se encontraron lotes val_batch*_pred en resultados.")

    with st.expander("Ver tabla de métricas por época"):
        show = df[
            [
                "epoch",
                "metrics/precision(B)",
                "metrics/recall(B)",
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)",
            ]
        ].rename(
            columns={
                "epoch": "Época",
                "metrics/precision(B)": "Precisión",
                "metrics/recall(B)": "Recall",
                "metrics/mAP50(B)": "mAP@50",
                "metrics/mAP50-95(B)": "mAP@50-95",
            }
        )
        st.dataframe(show, hide_index=True, use_container_width=True, height=360)


# =========================================================================== #
# 5 · RESULTADOS
# =========================================================================== #
elif section == "5 · Resultados":
    st.markdown('<div class="section-h">5 · Resultados obtenidos</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <p>
        El modelo <b>detecta</b> y <b>clasifica</b> múltiples
        residuos por imagen, dibujando una caja y la clase sobre cada objeto.
        </p>
        """,
        unsafe_allow_html=True,
    )

    predictions: list[Path] = artifacts.get("predictions", [])
    c = st.columns(4)
    metric_card(c[0], "Predicciones", str(len(predictions)), "runs/detect/predict")
    metric_card(c[1], "mAP@50 mejor", f"{best_map:.3f}", f"Época {best_map_epoch}")
    metric_card(c[2], "mAP@50-95 mejor", f"{best_map_5095:.3f}", "Promedio más exigente")
    metric_card(c[3], "Peso activo", "best.pt" if project.get("weights") else "N/D", display_path(project.get("weights")))

    st.write("")
    if predictions:
        selected_name = st.selectbox("Imagen detectada", [path.name for path in predictions], label_visibility="collapsed")
        selected = next(path for path in predictions if path.name == selected_name)
        st.image(str(selected), use_container_width=True)
        st.caption(f"Fuente real: {display_path(selected)}")

        st.markdown("#### Galería rápida")
        image_grid(predictions, limit=6, columns=3)
    else:
        st.info("No se encontraron predicciones en runs/detect/predict.")

    st.divider()
    st.markdown("#### Interpretación de los resultados")
    left, right = st.columns(2)
    with left:
        st.markdown(
            f"- El mejor **mAP@50** registrado es **{best_map:.3f}** en la época **{best_map_epoch}**.\n"
            f"- La última época cierra con **precisión {precision:.3f}** y **recall {recall:.3f}**.\n"
            f"- El dataset conectado contiene **{int(dataset['total_objects'])} objetos anotados** en "
            f"**{int(dataset['total_images'])} imágenes**."
        )
    with right:
        st.markdown(
            "**Limitaciones observadas**\n"
            "- Residuos pequeños o parcialmente sumergidos siguen siendo difíciles.\n"
            "- La clase `unknown` puede introducir ambigüedad.\n\n"
            "**Mejoras futuras**\n"
            "- Ampliar datos y balancear clases.\n"
            "- Entrenar con mayor resolución o un backbone más grande.\n"
            "- Guardar predicciones con confianza para análisis por clase."
        )


# =========================================================================== #
# CONCLUSIONES
# =========================================================================== #
elif section == "Conclusiones":
    st.markdown('<div class="section-h">Conclusiones</div>', unsafe_allow_html=True)
    st.markdown(
        "- Se construyó un flujo completo de visión por computador con deep learning: preparación del dataset, entrenamiento, validación y análisis de resultados.\n"
        "- YOLO fue la elección adecuada por ser un detector de objetos rápido y preciso, capaz de localizar varios residuos por escena.\n"
        "- El proyecto tiene un impacto ambiental real: apoyar el monitoreo y la limpieza de basura marina mediante automatización.\n"
        f"- Con **{last_epoch} épocas** registradas, el mejor resultado es "
        f"**mAP@50 = {best_map:.3f}** y **mAP@50-95 = {best_map_5095:.3f}**.\n"
        "- El proyecto demuestra un flujo completo de visión por computador: preparación "
        "del dataset, entrenamiento, validación, inferencia y presentación."
    )
    st.divider()
    c = st.columns(4)
    metric_card(c[0], "mAP@50", f"{best_map:.3f}", f"Mejor · época {best_map_epoch}")
    metric_card(c[1], "Precisión", f"{precision:.3f}", "Última época")
    metric_card(c[2], "Recall", f"{recall:.3f}", "Última época")
    metric_card(c[3], "F1-score", f"{f1:.3f}", "Última época")
    st.write("")
    st.success("Juan Sebastian Castro Gomez - Maria Jose Arcila Cano ", icon="🐛")
