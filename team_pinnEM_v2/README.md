# team_pinnEM_v2 : PINN amélioré + U-Net (sans LightGBM)

Par rapport à team_pinnEM (score public 2,58647) :
1. `daily_l1` : terme L1 sur la somme journalière dans la perte du PINN (la métrique est la MAE journalière) ; fenêtres d'entraînement alignées sur des journées entières.
2. Plus d'entraînement : 24 époques (au lieu de 12) et 3 PINN finaux moyennés (au lieu de 2).
3. `unet_ensemble` : moyenne 50/50 avec un U-Net 1D (15 époques, 3 graines, largeur 48), entraîné avec les mêmes poids EM.

Booléens : `fault_filter`, `fault_em`, `regime_flag`, `daily_l1`, `unet_ensemble`.
Durée estimée sur le T4 : environ 1 h 20 seul (étape hors-fold ~22 min, PINN finaux ~47 min, U-Net ~6 min).
