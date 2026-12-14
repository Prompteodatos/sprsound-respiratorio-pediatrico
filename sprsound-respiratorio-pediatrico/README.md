# SPRSound: sonidos respiratorios pediátricos

Proyecto de Alejandro para estudiar detección de sibilancias en niños con validación estrictamente por paciente.

## Pregunta principal

¿Puede un modelo ligero detectar sibilancias a nivel de evento en niños no vistos durante el entrenamiento, con probabilidades bien calibradas y rendimiento estable por grupos de edad?

## Diseño

- Partición y validación cruzada agrupadas por paciente.
- Ningún niño en más de una partición.
- Intervalos de confianza mediante bootstrap por paciente.
- Comparación intra-paciente frente a inter-paciente para cuantificar fuga de datos.
- Métricas principales: PR-AUC, sensibilidad a especificidad fijada, calibración y análisis por edad.
- Revisión clínica de falsos positivos y falsos negativos.

## Datos

SPRSound, base abierta de sonidos respiratorios pediátricos de Shanghai Children's Medical Center, niños de 1 mes a 18 años.

- Repositorio oficial: https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound
- Licencia indicada en GitHub: CC-BY-4.0.
- Los datos brutos no se versionan en este repositorio; se guardan en `data/raw/`.

## Estructura

```text
src/sprsound/       código reutilizable
scripts/            pasos reproducibles
notebooks/          exploración
reports/            informes y figuras
tests/              pruebas con datos sintéticos propios
data/raw/           datos externos, no versionados
data/processed/     tablas derivadas
```

## Primeros pasos previstos

1. Construir tabla maestra evento-paciente desde anotaciones JSON.
2. Auditar solapamiento de pacientes entre particiones oficiales.
3. Generar particiones propias por paciente.
4. Explorar etiquetas, edad, sexo, localización y duración.
5. Entrenar modelo basal MFCC + regresión logística / SVM.

## Limitaciones

- Un solo centro y un solo tipo de fonendoscopio digital.
- Etiquetas de sonido adventicio no equivalen a diagnóstico.
- Clases raras con muy pocos eventos.
- El rendimiento en SPRSound no valida uso clínico.

## Estado 2026-12-14

- BioCAS2022 auditado: 292 pacientes, 2.683 grabaciones, 9.089 eventos anotados.
- WAV descargados y verificados por tamaño frente al manifiesto de GitHub.
- Modelo basal MFCC + regresión logística entrenado con partición estratificada por paciente.
- Informe: `reports/modelo_basal.md`; exploración: `reports/exploracion_inicial.md`.

## Reproducción

```bash
python3 scripts/download_wav.py
python3 scripts/build_event_table.py --root data/raw/SPRSound/BioCAS2022 --out data/processed
python3 scripts/explore_annotations.py
python3 scripts/extract_features.py
python3 scripts/train_baseline.py
```
- Validación cruzada agrupada estratificada 5-fold completada; informe en `reports/cv5.md`.
