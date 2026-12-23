# GANs Condicionales para Síntesis de Radiografías de Tórax

[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andresespinoza-inf/cgan-chest-xray-synthesis/blob/main/notebooks/cgan_chest_xray_synthesis.ipynb)

🌐 **Idioma:** [English](README.md) | **Español**

**Del colapso de modos a la recuperación de diversidad, auditoría de memorización/privacidad y evaluación de utilidad en clasificadores con escasez de datos.**

> ⚠️ **Aviso:** Este es un proyecto académico y experimental. Las radiografías sintéticas generadas **no tienen validez clínica** y no deben utilizarse para diagnóstico médico.

---

## Resumen y Motivación

Los conjuntos de datos médicos suelen ser pequeños, costosos de etiquetar por especialistas y restringidos por privacidad. Las Redes Generativas Adversarias Condicionales (cGAN) se proponen con frecuencia para sintetizar ejemplos etiquetados, pero entrenar una GAN con apenas unos cientos de imágenes suele provocar **colapso de modos** o **memorización del entrenamiento** —y lograr muestras diversas tampoco garantiza mejorar un clasificador.

Este proyecto investiga tres preguntas concretas sobre **800 radiografías de tórax** (Normal vs. Anormal/Tuberculosis, `64×64` en escala de grises, combinando los datasets de Montgomery y Shenzhen):

1. **Diagnóstico y corrección:** ¿Cómo se manifiesta el colapso de modos en una cGAN entrenada con pocos datos y qué defensas acumulativas permiten corregirlo?
2. **Calidad y memorización:** ¿Las radiografías recuperadas son diversas, cercanas a la distribución real (FID) y libres de copia directa del entrenamiento?
3. **Utilidad en clasificación:** ¿Aumentar un clasificador CNN con radiografías sintéticas mejora su rendimiento en un conjunto de prueba real independiente, tanto con el **100% (`N = 640`)** como con el **25% (`N = 160`)** de los datos reales?

---

## Resultado Visual Clave: Cómo se Corrigió el Colapso de Modos

La cDCGAN base (**A**) colapsó prácticamente a una única imagen por clase pese a mostrar curvas de pérdida estables. Al añadir acumulativamente **Minibatch Standard Deviation (B)**, **Mode-Seeking Loss (C)** y **Upsampling + Convolución 3×3 (D)** se recuperó la diversidad visual y se redujeron los artefactos de tablero de ajedrez:

![Comparación de muestras generadas en las variantes A a D de la ablación](assets/03_variant_comparison.png)

---

## Metodología y Rigor Experimental

- **Partición sin fuga de datos (*data leakage*):** División 80/20 (`640` entrenamiento / `160` prueba) **estratificada conjuntamente por clase y por hospital de origen** (Montgomery vs. Shenzhen). El conjunto de prueba real nunca se usa durante el entrenamiento ni la selección de modelos.
- **Selección de modelo limpia:** La mejor variante de GAN (**D**) se elige mediante `FID vs. train`, sin mirar métricas de test.
- **Escenario estricto de escasez (25%):** En el experimento con el 25% de los datos (`160` radiografías reales), la cGAN se **reentrena desde cero únicamente con ese 25%** para evitar filtrar información del 75% restante.
- **Incertidumbre estadística:** Todos los experimentos de clasificación utilizan exactamente la misma CNN de 4 bloques repetida con **5 semillas aleatorias** (`media ± desv. est.`), contrastando las diferencias con el error estándar del test (`±0.032` para `N = 160`).

---

## Resultados

### 1. Estudio de Ablación: Diversidad y FID (100% de Datos)

*Referencia real: diversidad por píxel `0.390` (Normal) / `0.350` (Anormal); FID entre entrenamiento real y prueba real = `37.9`.*

| Variante | Defensas Acumulativas | Diversidad (Normal) | Diversidad (Anormal) | FID vs. Train ↓ | FID vs. Test ↓ |
|---|---|---:|---:|---:|---:|
| **A** | cDCGAN base (Spectral Norm + Label Smoothing + DiffAug) | `0.009` | `0.009` | `333.6` | `334.1` |
| **B** | A + Minibatch StdDev en el Discriminador | `0.315` | `0.304` | `245.5` | `256.3` |
| **C** | B + Mode-Seeking Loss en el Generador (`λ = 0.5`) | `0.384` | `0.354` | `134.9` | `155.5` |
| **D** | C + Upsample + Conv 3×3 (reemplaza ConvTranspose) | **`0.423`** | **`0.339`** | **`88.6`** | **`107.1`** |

<details>
<summary>Ver gráfica de diversidad y curvas de pérdida de la GAN</summary>

![Diversidad por variante](assets/04_variant_diversity.png)
![Curvas de pérdida por variante](assets/02_loss_curves.png)

</details>

### 2. Auditoría de Memorización / Copia (Espacio de Características Inception)

Para evaluar si el generador memoriza radiografías de entrenamiento, medimos la distancia euclídea al vecino real más cercano en el espacio de Inception (2048-d) y la comparamos contra las imágenes reales de prueba no vistas:

| Escenario | Variante | Dist. NN Media (Sintéticas) | Dist. NN Media (Test Real Ref.) | Sintéticas `< p5` del Test |
|---|---|---:|---:|---:|
| 100% Reales | A (Base) | `15.87` | `9.20` | `0.0%` |
| 100% Reales | B (+ Minibatch Std) | `15.31` | `9.20` | `0.0%` |
| 100% Reales | C (+ Mode Seeking) | `13.26` | `9.20` | `0.0%` |
| 100% Reales | D (+ Upsample) | `11.88` | `9.20` | `0.0%` |
| 25% Reales | A (Base) | `16.67` | `9.86` | `0.0%` |
| 25% Reales | D (+ Upsample) | `14.12` | `9.86` | `0.0%` |

No se detectaron señales de copia directa del entrenamiento (las sintéticas quedaron más lejos del conjunto de entrenamiento que las reales de prueba), aunque una mayor distancia también refleja artefactos y menor fidelidad visual.

<details>
<summary>Ver los 6 pares sintética–real más cercanos (Variante D)</summary>

![Pares sintética-real más cercanos](assets/05_nearest_neighbor_pairs.png)

</details>

### 3. Utilidad para el Clasificador (F1 Macro en Test Real, 5 Semillas)

*Nota: Con `N = 160` imágenes de prueba y una exactitud cercana a `0.80`, el error estándar es `±0.032`; diferencias menores caen dentro del ruido muestral.*

| Configuración | 100% Reales — Variante A | 100% Reales — Variante D | 25% Reales — Variante A | 25% Reales — Variante D |
|---|---|---|---|---|
| **Solo reales (Línea base)** | `0.801 ± 0.019` | `0.801 ± 0.019` | `0.754 ± 0.017` | `0.754 ± 0.017` |
| Reales + `0.5×` sintéticas | `0.796 ± 0.013` (`-0.006`) | `0.779 ± 0.008` (`-0.023`) | `0.736 ± 0.018` (`-0.018`) | `0.767 ± 0.013` (`+0.013`) |
| Reales + `1.0×` sintéticas | `0.772 ± 0.056` (`-0.029`) | `0.770 ± 0.047` (`-0.032`) | `0.749 ± 0.014` (`-0.005`) | `0.754 ± 0.014` (`+0.001`) |
| Reales + `2.0×` sintéticas | `0.779 ± 0.035` (`-0.022`) | `0.771 ± 0.020` (`-0.030`) | `0.743 ± 0.013` (`-0.011`) | `0.769 ± 0.009` (`+0.015`) |
| **Solo sintéticas (TSTR)** | `0.585 ± 0.014` (`-0.217`) | `0.653 ± 0.023` (`-0.149`) | `0.418 ± 0.063` (`-0.336`) | **`0.683 ± 0.017`** (`-0.070`) |

![Utilidad del clasificador con 25% de datos reales](assets/08_utility_25pct.png)

<details>
<summary>Ver gráfica de utilidad con 100% de datos reales y muestras generadas en el escenario del 25%</summary>

![Utilidad del clasificador con 100% de datos reales](assets/06_utility_100pct.png)
![Muestras generadas con el 25% de los datos reales](assets/07_variant_comparison_25pct.png)

</details>

---

## Conclusiones Principales

1. **Las curvas de pérdida ocultan el colapso de modos:** La variante A mostró pérdidas estables mientras su diversidad caía a `0.009`. Medir explícitamente la diversidad durante el entrenamiento es indispensable.
2. **Diversidad no equivale a calidad clínica ni mejora garantizada:** La variante D bajó el FID de `333.6` a `88.6`, pero aún presenta artefactos (suavizado y franjas negras ocasionales, posiblemente ligadas al relleno de ceros de la aumentación por traslación).
3. **Los datos sintéticos retienen señal de clase, pero su ganancia como aumento es limitada:**
   - Con **100% de datos reales**, añadir imágenes sintéticas no superó la línea base.
   - Con **25% de datos reales**, la variante D mostró una tendencia favorable (`+0.013` a `+0.015` de F1, mejorando en 4 de 5 semillas con `0.5×` y `2×`), pero inferior al error estándar del test (`±0.032`): una **tendencia no concluyente**.
   - En **TSTR (solo sintéticas)**, la variante D logró un F1 de `0.683` (frente a `0.418` de la variante colapsada A), confirmando que el generador recuperado sí captura información discriminativa real.

---

## Estructura del Repositorio

```text
├── README.md                                  # Documentación principal (Inglés)
├── README.es.md                               # Documentación completa (Español)
├── LICENSE                                    # Licencia MIT
├── requirements.txt                           # Dependencias de Python
├── notebooks/
│   └── cgan_chest_xray_synthesis.ipynb        # Notebook completo y reproducible (con salidas)
├── assets/                                    # Figuras de alta resolución exportadas
└── paper/
    └── cgan_chest_xray_paper_es.pdf           # Artículo completo de 9 páginas en formato IEEE
```

---

## Cómo Reproducirlo

### Opción 1: Google Colab (Recomendado — GPU T4 gratuita)
1. Abre [`notebooks/cgan_chest_xray_synthesis.ipynb`](notebooks/cgan_chest_xray_synthesis.ipynb) en Google Colab y activa GPU (*Entorno de ejecución → Cambiar tipo de entorno → GPU T4*).
2. Guarda tu token de Kaggle como secreto de Colab llamado `KAGGLE_API_TOKEN` (*Kaggle → Settings → API → Create New Token*).
3. Ejecuta todas las celdas de arriba abajo. El `.npz` procesado y los checkpoints se guardan automáticamente en Google Drive (`MyDrive/cgan_xray`).

### Opción 2: Entorno Local (GPU recomendada)
```bash
git clone https://github.com/andresespinoza-inf/cgan-chest-xray-synthesis.git
cd cgan-chest-xray-synthesis
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/cgan_chest_xray_synthesis.ipynb
```
Asegúrate de tener configurado `~/.kaggle/kaggle.json` o la variable `KAGGLE_API_TOKEN` para descargar el dataset [Pulmonary Chest X-Ray Abnormalities](https://www.kaggle.com/datasets/kmader/pulmonary-chest-xray-abnormalities) (Jaeger et al., 2014).

---

## Autor

**Andres Maximiliano Espinoza Romero**  
Carrera de Informática — Universidad Mayor de San Andrés (UMSA), La Paz, Bolivia  
Publicado bajo la [Licencia MIT](LICENSE).
