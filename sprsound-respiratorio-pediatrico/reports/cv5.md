# Validación cruzada agrupada 5-fold SPRSound

Folds estratificados por paciente según grupo de edad y carga de sibilancias. Lambda y calibración de Platt se eligen solo con predicciones internas out-of-fold de cada fold externo.

## Folds

| fold | pacientes | eventos | positivos | prevalencia_pct |
| --- | --- | --- | --- | --- |
| 0.0 | 62.0 | 1755.0 | 237.0 | 13.5 |
| 1.0 | 59.0 | 2070.0 | 168.0 | 8.12 |
| 2.0 | 57.0 | 1783.0 | 192.0 | 10.77 |
| 3.0 | 56.0 | 1612.0 | 155.0 | 9.62 |
| 4.0 | 54.0 | 1869.0 | 147.0 | 7.87 |

## Métricas

| evaluacion | pacientes | eventos | prevalencia_pct | pr_auc | roc_auc | brier | calib_intercepto | calib_pendiente | sens_espec90 | sens_espec80 | umbral_validacion | sensibilidad | especificidad | vpp | vpn | lambda | pr_auc_ic95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| audio | fold 0 | 62 | 1755 | 13.5 | 0.7839 | 0.9149 | 0.0553 | 0.046 | 0.766 | 0.8143 | 0.8776 | 0.0658 | 0.827 | 0.8748 | 0.5078 | 0.9701 | 0.01 | nan |
| audio | fold 1 | 59 | 2070 | 8.12 | 0.7927 | 0.9458 | 0.032 | -0.106 | 0.972 | 0.8512 | 0.9048 | 0.0834 | 0.8393 | 0.9096 | 0.4505 | 0.9846 | 0.01 | nan |
| audio | fold 2 | 57 | 1783 | 10.77 | 0.724 | 0.8915 | 0.051 | 0.153 | 0.854 | 0.75 | 0.8385 | 0.0756 | 0.7552 | 0.9001 | 0.477 | 0.9682 | 1.0 | nan |
| audio | fold 3 | 56 | 1612 | 9.62 | 0.7592 | 0.9634 | 0.0361 | 0.002 | 0.946 | 0.8903 | 0.9548 | 0.0821 | 0.8903 | 0.8964 | 0.4775 | 0.9872 | 1.0 | nan |
| audio | fold 4 | 54 | 1869 | 7.87 | 0.8149 | 0.9736 | 0.0282 | -1.055 | 0.834 | 0.9524 | 0.9796 | 0.096 | 0.9524 | 0.8931 | 0.4321 | 0.9955 | 10.0 | nan |
| audio | OOF pooled sin calibrar | 288 | 9089 | 9.89 | 0.7664 | 0.9306 | 0.0402 | -0.199 | 0.854 | 0.8409 | 0.8988 | 0.0821 | 0.8443 | 0.8974 | 0.4747 | 0.9813 | 0.01,0.01,1.0,1.0,10.0 | 0.687-0.832 |
| audio | OOF pooled calibrada Platt | 288 | 9089 | 9.89 | 0.7624 | 0.9316 | 0.0406 | -0.026 | 1.008 | 0.8443 | 0.8999 | 0.0821 | 0.8565 | 0.8726 | 0.4247 | 0.9823 | 0.01,0.01,1.0,1.0,10.0 | 0.690-0.826 |
| audio+demografía | fold 0 | 62 | 1755 | 13.5 | 0.7865 | 0.9175 | 0.0554 | 0.102 | 0.781 | 0.8143 | 0.8819 | 0.0633 | 0.8439 | 0.865 | 0.4938 | 0.9726 | 0.01 | nan |
| audio+demografía | fold 1 | 59 | 2070 | 8.12 | 0.7847 | 0.938 | 0.0324 | -0.028 | 0.912 | 0.8155 | 0.8929 | 0.0867 | 0.7798 | 0.9311 | 0.5 | 0.9795 | 0.03 | nan |
| audio+demografía | fold 2 | 57 | 1783 | 10.77 | 0.7225 | 0.897 | 0.0517 | 0.186 | 0.866 | 0.75 | 0.8385 | 0.0751 | 0.7552 | 0.8944 | 0.4633 | 0.968 | 1.0 | nan |
| audio+demografía | fold 3 | 56 | 1612 | 9.62 | 0.7724 | 0.9691 | 0.0346 | -0.027 | 0.967 | 0.9032 | 0.9742 | 0.0805 | 0.9032 | 0.8936 | 0.4746 | 0.9886 | 1.0 | nan |
| audio+demografía | fold 4 | 54 | 1869 | 7.87 | 0.8076 | 0.9712 | 0.0286 | -1.057 | 0.815 | 0.9456 | 0.966 | 0.095 | 0.9456 | 0.8943 | 0.433 | 0.9948 | 10.0 | nan |
| audio+demografía | OOF pooled sin calibrar | 288 | 9089 | 9.89 | 0.7658 | 0.9318 | 0.0402 | -0.171 | 0.849 | 0.8331 | 0.901 | 0.0805 | 0.8343 | 0.8983 | 0.4738 | 0.9801 | 0.01,0.03,1.0,1.0,10.0 | 0.674-0.834 |
| audio+demografía | OOF pooled calibrada Platt | 288 | 9089 | 9.89 | 0.7616 | 0.9335 | 0.0406 | -0.025 | 1.015 | 0.8365 | 0.9021 | 0.0805 | 0.8643 | 0.8685 | 0.4191 | 0.9831 | 0.01,0.03,1.0,1.0,10.0 | 0.682-0.832 |

## Edad, OOF audio+demografía calibrada

| edad | pacientes | eventos | positivos | prevalencia_pct | pr_auc | roc_auc | brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <2 años | 45 | 2169 | 568 | 26.19 | 0.8101 | 0.906 | 0.0935 |
| 2-5 años | 147 | 4216 | 221 | 5.24 | 0.7258 | 0.936 | 0.0248 |
| >=6 años | 96 | 2704 | 110 | 4.07 | 0.6522 | 0.9125 | 0.023 |

## Lectura

- El resultado pooled OOF usa cada evento una sola vez como prueba, siempre con su paciente fuera del entrenamiento.
- La calibración de Platt se ajusta dentro de cada fold externo, sin usar el fold de prueba.
- Comparar PR-AUC con la prevalencia global de sibilancias, 9,89 %.
