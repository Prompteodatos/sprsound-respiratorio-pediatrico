# Modelo jerárquico adventicio → subtipo

P(subtipo) = P(adventicio) × P(subtipo | adventicio). Etapa 1: modelo OOF de cualquier adventicio. Etapa 2: entrenada solo con eventos adventicios de cada fold de entrenamiento, lambda elegida con predicciones internas agrupadas.

## Directo frente a jerárquico

| subtipo | modelo | prevalencia_pct | pr_auc | pr_auc_ic95 | roc_auc | sens_espec90 | brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tonal | directo | 10.66 | 0.8189 | 0.744-0.881 | 0.9425 | 0.8566 | 0.0381 |
| tonal | jerárquico | 10.66 | 0.7888 | 0.708-0.856 | 0.9365 | 0.8266 | 0.0424 |
| sibilancias | directo | 9.89 | 0.7662 | 0.687-0.832 | 0.9317 | 0.8331 | 0.0402 |
| sibilancias | jerárquico | 9.89 | 0.7579 | 0.674-0.823 | 0.9329 | 0.8154 | 0.0416 |
| crepitantes_finos | directo | 13.21 | 0.4861 | 0.361-0.597 | 0.8413 | 0.5853 | 0.0874 |
| crepitantes_finos | jerárquico | 13.21 | 0.4757 | 0.354-0.568 | 0.8218 | 0.5554 | 0.089 |
| cualquier_crepitante | directo | 13.94 | 0.5042 | 0.371-0.616 | 0.8413 | 0.5825 | 0.09 |
| cualquier_crepitante | jerárquico | 13.94 | 0.4845 | 0.379-0.582 | 0.8199 | 0.547 | 0.093 |
| roncus | directo | 0.58 | 0.3272 | 0.093-0.539 | 0.9251 | 0.8302 | 0.0048 |
| roncus | jerárquico | 0.58 | 0.3255 | 0.100-0.559 | 0.946 | 0.8113 | 0.0047 |

## Puerta de adventicio y etapa condicional

| subtipo | positivos | pct_positivos_pasa_puerta | pr_auc_condicional_en_adventicios | prevalencia_en_adventicios_pct | lambdas_etapa2 |
| --- | --- | --- | --- | --- | --- |
| tonal | 969 | 79.8 | 0.9314 | 44.0 | 1.0,0.01,1.0,0.1,0.01 |
| sibilancias | 899 | 81.6 | 0.872 | 40.8 | 10.0,0.1,1.0,1.0,10.0 |
| crepitantes_finos | 1201 | 56.9 | 0.8683 | 54.5 | 10.0,0.01,0.01,0.01,0.01 |
| cualquier_crepitante | 1267 | 56.9 | 0.9058 | 57.5 | 10.0,0.01,0.01,0.01,0.01 |
| roncus | 53 | 50.9 | 0.6116 | 2.4 | 10.0,10.0,1.0,10.0,10.0 |

## Lectura

- La puerta se evalúa al umbral de especificidad 90 % de la etapa 1: el porcentaje de positivos que la pasa es el techo de sensibilidad si se usa como filtro duro.
- La probabilidad jerárquica no usa filtro duro; multiplica probabilidades, así que puede recuperar eventos con P(adventicio) moderada si el subtipo condicional es claro.
- La comparación principal es PR-AUC OOF frente al modelo directo multietiqueta con los mismos folds.
