# Análisis de errores del modelo basal

Predicciones OOF de la validación cruzada agrupada 5-fold, modelo audio+demografía, umbral por fold fijado en validación interna para especificidad 90 %.

- TP 755, TN 7349, FP 841, FN 144.
- Sensibilidad 84.0 %, especificidad 89.7 %.
- El 41.3 % de los errores está a menos de 0,05 del umbral.
- Probabilidad mediana en FN 0.029; en FP 0.155.

## Por etiqueta de evento

| event_label | pacientes | eventos | positivos | prevalencia_pct | fn | fn_pct_positivos | fp | fp_pct_negativos | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Coarse Crackle | 21 | 66 | 0 | 0.0 | 0 | nan | 20 | 30.3 | nan |
| Fine Crackle | 101 | 1167 | 0 | 0.0 | 0 | nan | 232 | 19.88 | nan |
| Normal | 278 | 6887 | 0 | 0.0 | 0 | nan | 549 | 7.97 | nan |
| Rhonchi | 12 | 53 | 0 | 0.0 | 0 | nan | 23 | 43.4 | nan |
| Stridor | 3 | 17 | 0 | 0.0 | 0 | nan | 17 | 100.0 | nan |
| Wheeze | 70 | 865 | 865 | 100.0 | 137 | 15.84 | 0 | nan | nan |
| Wheeze+Crackle | 12 | 34 | 34 | 100.0 | 7 | 20.59 | 0 | nan | nan |

## Por edad

| age_group | pacientes | eventos | positivos | prevalencia_pct | fn | fn_pct_positivos | fp | fp_pct_negativos | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <2 años | 45 | 2169 | 568 | 26.19 | 67 | 11.8 | 394 | 24.61 | 0.816 |
| 2-5 años | 147 | 4216 | 221 | 5.24 | 40 | 18.1 | 375 | 9.39 | 0.722 |
| >=6 años | 96 | 2704 | 110 | 4.07 | 37 | 33.64 | 72 | 2.78 | 0.6493 |

## Por enfermedad registrada

| disease | pacientes | eventos | positivos | prevalencia_pct | fn | fn_pct_positivos | fp | fp_pct_negativos | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Asthma | 33 | 821 | 102 | 12.42 | 25 | 24.51 | 24 | 3.34 | 0.8338 |
| Bronchitis | 19 | 451 | 5 | 1.11 | 1 | 20.0 | 42 | 9.42 | 0.7307 |
| Control Group | 19 | 431 | 0 | 0.0 | 0 | nan | 19 | 4.41 | nan |
| Other respiratory diseases | 23 | 830 | 134 | 16.14 | 13 | 9.7 | 60 | 8.62 | 0.9046 |
| Pneumonia (non-severe) | 175 | 5756 | 512 | 8.9 | 87 | 16.99 | 570 | 10.87 | 0.7268 |
| Pneumonia (severe) | 19 | 800 | 146 | 18.25 | 18 | 12.33 | 126 | 19.27 | 0.7783 |

## Por localización de auscultación

| location_raw | pacientes | eventos | positivos | prevalencia_pct | fn | fn_pct_positivos | fp | fp_pct_negativos | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p1 | 262 | 2245 | 217 | 9.67 | 35 | 16.13 | 213 | 10.5 | 0.7807 |
| p2 | 269 | 2390 | 245 | 10.25 | 47 | 19.18 | 253 | 11.79 | 0.7416 |
| p3 | 259 | 2104 | 235 | 11.17 | 34 | 14.47 | 200 | 10.7 | 0.7805 |
| p4 | 267 | 2350 | 202 | 8.6 | 28 | 13.86 | 175 | 8.15 | 0.7666 |

## Por duración del evento

| duracion_cuartil | pacientes | eventos | positivos | prevalencia_pct | fn | fn_pct_positivos | fp | fp_pct_negativos | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q1 corta | 215 | 2279 | 706 | 30.98 | 116 | 16.43 | 392 | 24.92 | 0.8359 |
| Q2 | 247 | 2267 | 136 | 6.0 | 22 | 16.18 | 215 | 10.09 | 0.6252 |
| Q3 | 260 | 2272 | 45 | 1.98 | 4 | 8.89 | 128 | 5.75 | 0.5683 |
| Q4 larga | 255 | 2271 | 12 | 0.53 | 2 | 16.67 | 106 | 4.69 | 0.4144 |

## Concentración por paciente

- Los 10 pacientes con más FP concentran el 34.8 % de todos los FP.
- Los 10 pacientes con más FN concentran el 70.1 % de todos los FN.
- De 70 pacientes con alguna sibilancia anotada, 41 tienen al menos un FN y 4 no tienen ningún TP al umbral elegido.

## Agregación por grabación

- Grabaciones con eventos anotados: 2496; con alguna sibilancia: 340 (13.6 %).
- Probabilidad máxima del evento: PR-AUC 0.7988, ROC-AUC 0.9423.
- Probabilidad media: PR-AUC 0.7709, ROC-AUC 0.9344.

## Ejemplos para revisión clínica

En `reports/errores/` hay 6 FP de mayor probabilidad y 6 FN de menor probabilidad, con 0,25 s de contexto a cada lado, y `ejemplos.csv` con edad, etiqueta y enfermedad. La figura `errores_espectrogramas.png` los resume.
