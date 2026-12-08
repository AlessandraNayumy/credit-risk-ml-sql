# Predicción de riesgo de incumplimiento
Pipeline de scoring crediticio con datos sintéticos: regresión logística, ROC-AUC, Brier y agregación por segmento de score en SQLite. Ejercicio de aprendizaje.

## Objetivo
Practicar un flujo completo de scoring: preparación de datos, modelo de clasificación, evaluación fuera de muestra y análisis por segmentos con SQL.

## Datos
Por defecto, **datos sintéticos** con semilla fija (4,000 registros; no son personas reales). La opción `python analisis.py --uci` descarga el conjunto público [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default) (Taiwán, 2005) sin variables demográficas; **este modo no se ha ejecutado**. No generalizar las métricas a la banca peruana.

## Metodología
Imputación por mediana, estandarización, regresión logística, división estratificada 75/25, ROC-AUC, average precision, Brier y matriz de confusión (umbral 0.5, ilustrativo). SQLite agrega la tasa de incumplimiento observada por segmento de score (`consultas.sql`).

## Herramientas
Python, pandas, scikit-learn, SQL (SQLite), Matplotlib.

## Resultados reproducidos (datos sintéticos, muestra de prueba)
| Métrica | Valor |
|---|---|
| ROC-AUC | 0.7485 |
| Average precision | 0.4886 |
| Brier | 0.1541 |
| Matriz de confusión [[VN, FP], [FN, VP]] | [[731, 31], [189, 49]] |

| Segmento de score | Clientes | PD media | Mora observada |
|---|---|---|---|
| 0–20 % | 526 | 0.1229 | 0.1065 |
| 20–40 % | 305 | 0.2854 | 0.3115 |
| 40–60 % | 127 | 0.4813 | 0.4488 |
| 60–80 % | 37 | 0.7038 | 0.7297 |
| 80–100 % | 5 | 0.8163 | 0.6000 |

Estos resultados provienen de datos generados por el propio script y **no representan una cartera real**. Los modelos de este tipo no garantizan equidad y no son aptos para aprobar o denegar créditos.

![ROC](roc.png)

## Reproducción
```bash
pip install -r requirements.txt
python analisis.py
```

## Autoría y estado de validación
Ejercicio de aprendizaje preparado con asistencia de IA y publicado con fines académicos y de portafolio. Los resultados de este repositorio se reprodujeron ejecutando el código incluido (8 de diciembre de 2026); la revisión y réplica personal de la autora continúa. No constituye asesoramiento financiero, modelo de decisión crediticia ni publicación científica.
