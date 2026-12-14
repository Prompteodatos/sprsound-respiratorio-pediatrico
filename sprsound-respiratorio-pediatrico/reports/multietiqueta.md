# Multietiqueta de sonidos adventicios SPRSound

One-vs-rest con MFCC + edad/sexo/localización, mismos folds agrupados por paciente que el modelo basal. `Wheeze+Crackle` cuenta como sibilancias y como crepitantes. Lambda elegida con predicciones internas OOF en cada fold.

## Resultados por etiqueta

| etiqueta | pacientes_positivos | eventos_positivos | prevalencia_pct | pr_auc | pr_auc_ic95 | roc_auc | sens_espec90 | sensibilidad_umbral | especificidad_umbral | brier | lambdas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| normal | 278 | 6887 | 75.77 | 0.9392 | 0.922-0.955 | 0.8642 | 0.5422 | 0.5198 | 0.9092 | 0.109 | 0.1,0.1,0.1,0.01,0.1 |
| cualquier_adventicio | 132 | 2202 | 24.23 | 0.7518 | 0.673-0.810 | 0.8638 | 0.6635 | 0.6644 | 0.9017 | 0.1091 | 0.01,0.1,0.1,0.01,0.1 |
| sibilancias | 70 | 899 | 9.89 | 0.7662 | 0.687-0.832 | 0.9317 | 0.8331 | 0.8398 | 0.8968 | 0.0402 | 0.01,0.01,1.0,1.0,10.0 |
| crepitantes_finos | 102 | 1201 | 13.21 | 0.4861 | 0.358-0.601 | 0.8413 | 0.5853 | 0.5903 | 0.9053 | 0.0874 | 10.0,10.0,0.01,0.01,0.01 |
| crepitantes_gruesos | 21 | 66 | 0.73 | 0.04 | 0.015-0.099 | 0.8051 | 0.4242 | 0.4697 | 0.8783 | 0.0088 | 1.0,0.01,10.0,0.01,0.1 |
| cualquier_crepitante | 108 | 1267 | 13.94 | 0.5042 | 0.374-0.600 | 0.8413 | 0.5825 | 0.5959 | 0.9055 | 0.09 | 10.0,10.0,0.01,0.01,0.1 |
| roncus | 12 | 53 | 0.58 | 0.3272 | 0.098-0.567 | 0.9251 | 0.8302 | 0.8679 | 0.9013 | 0.0048 | 10.0,10.0,10.0,0.01,10.0 |
| estridor | 3 | 17 | 0.19 | 0.0361 | 0.000-0.095 | 0.9327 | 0.8824 | 0.8824 | 0.9159 | 0.0025 | 1.0,0.01,1.0,0.01,10.0 |
| tonal | 77 | 969 | 10.66 | 0.8189 | 0.747-0.875 | 0.9425 | 0.8566 | 0.8586 | 0.8963 | 0.0381 | 0.01,0.01,0.01,0.01,0.01 |

## Qué pasa con los falsos positivos de sibilancias

| etiqueta_real_fp_sibilancias | fp | pct_predicho_adventicio | pct_predicho_tonal |
| --- | --- | --- | --- |
| Normal | 552 | 56.2 | 77.5 |
| Fine Crackle | 232 | 92.7 | 77.2 |
| Rhonchi | 24 | 83.3 | 100.0 |
| Coarse Crackle | 20 | 90.0 | 90.0 |
| Stridor | 17 | 70.6 | 100.0 |

## Lectura

- Las etiquetas agrupadas, cualquier adventicio, tonal y cualquier crepitante, son tareas clínicas distintas de sibilancias estrictas y evitan castigar estridor o roncus como si fueran normal.
- Estridor tiene solo 17 eventos en 3 pacientes: su métrica es descriptiva, no una estimación fiable de generalización.
- Roncus y crepitantes gruesos también son escasos; sus intervalos por paciente son la parte importante del resultado.
- La comparación justa entre etiquetas usa PR-AUC frente a su prevalencia, marcada en la figura.
