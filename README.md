# Symbolic-Representation-Learning

Les premières expériences ont montré des difficultés de reconnaissance des hexagones, principalement confondus avec les pentagones. L'augmentation du nombre maximal d'époques et l'étude de la résolution spatiale ont permis d'améliorer les performances. Les architectures 4 × 4 et 8 × 8 ont toutes deux atteint 100 % sur le jeu de test étudié. Le CNN 8 × 8 a cependant atteint 100 % plus tôt pendant l'entraînement. Ces résultats concernent uniquement la classification de cinq formes dans la configuration center_single d'I-RAVEN et devront être confirmés sur de nouvelles données indépendantes.

Modèle	        Résolution	    Époques max.	    Test Accuracy
CNN 4 × 4	      64 × 64	        5	                96,15 %
CNN 4 × 4	      160 × 160	        5	                83,33 %
CNN 4 × 4	      160 × 160	        20	                100 %
CNN 8 × 8	      160 × 160	        20	                100 %