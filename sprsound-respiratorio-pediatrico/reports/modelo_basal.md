# Modelo basal de sibilancias SPRSound

Regresión logística penalizada sobre MFCC, delta y delta-delta resumidos por evento, con rasgos espectrales. Objetivo: sibilancias (Wheeze o Wheeze+Crackle) frente al resto de eventos anotados.

## Resultados

| evaluacion | pacientes | eventos | prevalencia_pct | pr_auc | roc_auc | brier | calib_intercepto | calib_pendiente | sens_espec90 | sens_espec80 | umbral_validacion | sensibilidad | especificidad | vpp | vpn | lambda | pr_auc_validacion | pr_auc_ic95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| audio | validación propia | 45 | 1522 | 10.32 | 0.7515 | 0.917 | 0.0473 | 0.324 | 0.963 | 0.7962 | 0.879 | 0.0837 | 0.7962 | 0.9004 | 0.4789 | 0.9746 | 0.01 | 0.7515 | nan |
| audio | prueba propia | 42 | 986 | 8.52 | 0.8035 | 0.9656 | 0.0351 | -1.66 | 0.532 | 0.9286 | 0.9524 | 0.0837 | 0.9286 | 0.8792 | 0.4171 | 0.9925 | 0.01 | 0.7515 | 0.629-0.885 |
| audio+edad/sexo/localización | validación propia | 45 | 1522 | 10.32 | 0.7653 | 0.9304 | 0.0465 | 0.435 | 0.981 | 0.8471 | 0.9045 | 0.0783 | 0.8471 | 0.9011 | 0.4963 | 0.9809 | 0.01 | 0.7653 | nan |
| audio+edad/sexo/localización | prueba propia | 42 | 986 | 8.52 | 0.8055 | 0.9668 | 0.0341 | -1.683 | 0.525 | 0.9286 | 0.9524 | 0.0783 | 0.9405 | 0.867 | 0.397 | 0.9936 | 0.01 | 0.7653 | 0.618-0.914 |
| audio+edad/sexo/localización | inter oficial | 41 | 1429 | 21.41 | 0.8446 | 0.9301 | 0.0748 | 0.113 | 0.723 | 0.8333 | 0.8954 | 0.0783 | 0.8693 | 0.854 | 0.6186 | 0.96 | 0.01 | nan | 0.638-0.933 |
| audio+edad/sexo/localización | intra oficial | 160 | 1004 | 11.06 | 0.6819 | 0.8783 | 0.0573 | 0.163 | 0.777 | 0.7477 | 0.8018 | 0.0783 | 0.7387 | 0.9015 | 0.4824 | 0.9652 | 0.01 | nan | 0.558-0.779 |

## Subgrupos de edad

| evaluacion | edad | pacientes | eventos | prevalencia_pct | pr_auc | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| prueba propia | <2 años | 6 | 225 | 27.56 | 0.8595 | 0.9459 |
| prueba propia | 2-5 años | 22 | 545 | 3.67 | 0.6741 | 0.9494 |
| prueba propia | >=6 años | 14 | 216 | 0.93 | 0.2763 | 0.9136 |
| inter oficial | <2 años | 12 | 712 | 41.01 | 0.8913 | 0.9008 |
| inter oficial | 2-5 años | 23 | 578 | 1.38 | 0.2883 | 0.9404 |
| inter oficial | >=6 años | 6 | 139 | 4.32 | 0.9762 | 0.9987 |

## Lectura

- La comparación audio frente a audio+edad/sexo/localización cuantifica cuánto aporta la demografía, en especial la edad, más allá del sonido.
- Inter oficial es inter-paciente; intra oficial comparte pacientes con el entrenamiento oficial y puede sobrestimar el rendimiento en niños nuevos.
- PR-AUC debe leerse junto a la prevalencia de cada partición, muy distinta entre inter e intra.
- Es un modelo basal de eventos de auscultación, no un diagnóstico de asma ni una validación clínica.
