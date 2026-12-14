# Exploración inicial SPRSound BioCAS2022

Generada solo desde anotaciones JSON y el CSV resumen de pacientes.

## Tamaño

- Pacientes únicos: 292
- Grabaciones únicas: 2683
- Eventos anotados: 9089
- Grabaciones sin evento anotado en la tabla: 187
- Edad por paciente: mediana 4.8 años, rango 0.2-16.2

## Particiones oficiales

| split_official | pacientes | grabaciones | filas | eventos_anotados |
| --- | --- | --- | --- | --- |
| inter_test_json | 41 | 355 | 1437 | 1429 |
| intra_test_json | 162 | 379 | 1006 | 1004 |
| train2022 | 251 | 1949 | 6833 | 6656 |

Solapamiento de pacientes entre particiones oficiales:

- inter_test_json ∩ intra_test_json: 0 pacientes
- inter_test_json ∩ train2022: 0 pacientes
- intra_test_json ∩ train2022: 162 pacientes

Lectura: `intra_test_json` comparte pacientes con entrenamiento; `inter_test_json` es disjunto en pacientes respecto a entrenamiento.

## Etiquetas de evento

| split_official | event_label | eventos | porcentaje_en_particion |
| --- | --- | --- | --- |
| inter_test_json | Coarse Crackle | 3 | 0.21 |
| inter_test_json | Fine Crackle | 80 | 5.6 |
| inter_test_json | Normal | 1040 | 72.78 |
| inter_test_json | Wheeze | 305 | 21.34 |
| inter_test_json | Wheeze+Crackle | 1 | 0.07 |
| intra_test_json | Coarse Crackle | 14 | 1.39 |
| intra_test_json | Fine Crackle | 175 | 17.43 |
| intra_test_json | Normal | 688 | 68.53 |
| intra_test_json | Rhonchi | 14 | 1.39 |
| intra_test_json | Stridor | 2 | 0.2 |
| intra_test_json | Wheeze | 108 | 10.76 |
| intra_test_json | Wheeze+Crackle | 3 | 0.3 |
| train2022 | Coarse Crackle | 49 | 0.74 |
| train2022 | Fine Crackle | 912 | 13.7 |
| train2022 | Normal | 5159 | 77.51 |
| train2022 | Rhonchi | 39 | 0.59 |
| train2022 | Stridor | 15 | 0.23 |
| train2022 | Wheeze | 452 | 6.79 |
| train2022 | Wheeze+Crackle | 30 | 0.45 |

## Edad

| age_group | pacientes | eventos | sibilancias | crepitantes_finos | adventicios | sibilancias_pct | crepitantes_finos_pct | adventicios_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <2 años | 43 | 2135 | 559 | 510 | 1105 | 26.18 | 23.89 | 51.76 |
| 2-5 años | 148 | 4233 | 230 | 411 | 699 | 5.43 | 9.71 | 16.51 |
| >=6 años | 98 | 2721 | 110 | 280 | 398 | 4.04 | 10.29 | 14.63 |

## Enfermedad registrada en el resumen de pacientes

| disease | pacientes | eventos | sibilancias_pct | crepitantes_finos_pct |
| --- | --- | --- | --- | --- |
| Pneumonia (non-severe) | 175 | 5756 | 8.9 | 17.62 |
| Asthma | 33 | 821 | 12.42 | 2.19 |
| Other respiratory diseases | 23 | 830 | 16.14 | 5.18 |
| Bronchitis | 19 | 451 | 1.11 | 1.33 |
| Control Group | 19 | 431 | 0.0 | 0.0 |
| Pneumonia (severe) | 19 | 800 | 18.25 | 15.0 |

## Partición propia por paciente

Asignación determinista 70/15/15 aproximada: {'train': 205, 'validation': 45, 'test': 42}.
Archivo: `data/processed/patient_splits.csv`.

## Duración de eventos en segundos

| event_label | count | median | mean |
| --- | --- | --- | --- |
| Coarse Crackle | 66 | 0.865 | 0.904 |
| Fine Crackle | 1167 | 0.909 | 0.953 |
| Normal | 6887 | 1.365 | 1.455 |
| Rhonchi | 53 | 0.778 | 0.792 |
| Stridor | 17 | 0.933 | 1.039 |
| Wheeze | 865 | 0.569 | 0.636 |
| Wheeze+Crackle | 34 | 1.061 | 1.112 |

## Auditoría de consistencia

- Pacientes con al menos un evento anotado: 288 de 292.
- Grabaciones Poor Quality: 187, correspondientes a 89 pacientes.
- El código de sexo del nombre de archivo coincide con el resumen: 0 = M, 1 = F.
- La edad del nombre de archivo varía dentro de 11 pacientes, con rango máximo de 0,2 años; conviene fijar una edad por paciente antes de estratificar.

## Decisiones para el primer modelo

- Objetivo principal: sibilancias frente a no sibilancias a nivel de evento.
- Objetivo secundario: crepitantes finos frente a normal.
- No entrenar primero un multiclase de siete etiquetas: roncus, estridor y crepitantes gruesos son escasos.
- Validación agrupada por paciente y bootstrap por paciente.
- Informar PR-AUC, sensibilidad a especificidad fijada, calibración y subgrupos de edad.
