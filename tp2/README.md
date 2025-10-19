# Author: Henrique Gundlach Lacerda



# 1. Prendre en main la structure du code et repérer les différents paramètres du filtre. Expliquer comment s’agencent les grandes parties du code (simulation du véhicule, des capteurs, de l’odométrie, du Filtre Particulaire...).

Le code implémente une simulation complète de localisation par filtre particulaire (PF) pour un robot.  
Le code se divise en quatre grandes parties :

---

## 🔹 1. Simulation de monde
Classe Simulation :
- Génère la trajectoire du robot (simulate_world, get_robot_control).
- Simule l’odométrie (get_odometry) et les mesures capteurs (get_observation).
- Utilise les matrices de bruit réels QTrue et RTrue.

---

## 🔹 2. Modèles du filtre
- `motion_model()` : modèle dynamique du robot (équation d’évolution).
- `observation_model()` : modèle de mesure (distance et angle vers un amer).  
Ces modèles correspondent aux équations des slides 33–34 du cours.

---

## 🔹 3. Filtre particulaire
Boucle principale :
1. **Prédiction** : propagation de chaque particule via `motion_model`.
2. **Correction** : mise à jour des poids selon la vraisemblance de la mesure.
3. **Rééchantillonnage** : suppression des particules faibles (`re_sampling`).
4. **Estimation** : calcul de la moyenne pondérée des particules.

---

## 🔹 4. Visualisation
- `plotParticles()` : affiche les trajectoires (vraie, odométrique, estimée).  
- Fonctions : `angle_wrap()`, `tcomp()` pour les calculs.

---

# 2. Compléter le code avec les équations du filtre PF (prédiction, correction, ré-échantillonnage slide 25), le modèle dynamique (motion_model), le modèle de mesure (observation_model) décrits dans la slide 33 et commenter les résultats.

Maintenant, l'on complète le code du simulateur pour obtenir les résultats du filtre particulaire.  

---

```python
# evolution model (f)
def motion_model(x, u_tilda, dt_pred, QEst):
    """
    x: current particle state (3x1) [x, y, heading]
    u_tilda: measured/noisy control input (3x1) [Vx, Vy, omega]
    dt_pred: prediction time step
    QEst: process noise covariance used by the filter (diagonal here)
    
    We sample zero-mean Gaussian process noise in control space
    and integrate using the same kinematics as the simulator (tcomp).
    """
    wk = (np.sqrt(QEst) @ np.random.randn(3)).reshape(3, 1)  # process noise sample
    u_eff = u_tilda + wk                                      # effective control
    xPred = tcomp(x, u_eff, dt_pred)                          # integrate one step
    xPred[2, 0] = angle_wrap(xPred[2, 0])                     # keep angle in [-pi, pi]
    return xPred
```

Cette fonction prédit la position du robot à partir de l’état précédent et de la commande u_tilda, en ajoutant un bruit de processus wk.

```python
# observation model (h)
def observation_model(xVeh, iFeature, Map):
    """
    xVeh: vehicle state (3x1)
    iFeature: observed landmark index
    Map: 2 x nLandmarks with landmark positions

    Measurement = [range; bearing], with bearing relative to vehicle heading.
    """
    dx = Map[0, iFeature] - xVeh[0, 0]
    dy = Map[1, iFeature] - xVeh[1, 0]
    r = np.sqrt(dx**2 + dy**2)
    phi = atan2(dy, dx) - xVeh[2, 0]
    phi = angle_wrap(phi)
    z = np.array([[r], [phi]])
    return z
```

Calcule la distance et l’angle entre le robot et un amer pour générer la mesure simulée.

```python
# ---- Correction: update weights using a random landmark measurement ----
    [z, iFeature] = simulation.get_observation(k)

    if z is not None:
        # work in log-weight to avoid underflow
        logw = np.log(wp + 1e-300)
        for p in range(nParticles):
            # Predict observation from the particle position
            zPred = observation_model(xParticles[:, p:p+1], iFeature, simulation.Map)

            # Innovation : perception error
            Innov = z - zPred
            Innov[1, 0] = angle_wrap(Innov[1, 0])

            # Gaussian likelihood (up to the normalization constant)
            quad = (Innov.T @ REst_inv @ Innov).item()  # scalar 0-D
            logw[p] += -0.5 * quad

        # Stabilize and go back to normal weights
        logw -= np.max(logw)
        wp = np.exp(logw)
    # Normalization (also covers case z is None)
    wp = wp / (np.sum(wp) + 1e-300)
```

Met à jour les poids wp selon la vraisemblance des observations, en utilisant les log-poids pour éviter les erreurs numériques.

```python
# ---- Estimation: weighted mean of particles ----
    xEst = np.average(xParticles, axis=1, weights=wp).reshape(3, 1)

    # ---- Empirical covariance and standard deviation ----
    PEst = np.zeros((3, 3))
    for p in range(nParticles):
        dxp = xParticles[:, p:p+1] - xEst
        dxp[2, 0] = angle_wrap(dxp[2, 0])  # keep angle consistent
        PEst += wp[p] * (dxp @ dxp.T)
    xSTD = np.sqrt(np.diag(PEst)).reshape(3, 1)
```

Calcule la moyenne pondérée xEst et la covariance empirique PEst des particules pour estimer la position et l’incertitude.

```python
# ---- Resampling (avoid degeneracy) ----
    theta_eff = 0.3
    Nth = nParticles * theta_eff
    Neff = 1.0 / np.sum(wp**2)
    if Neff < Nth:
        xParticles, wp = re_sampling(xParticles, wp)
```

Rééchantillonne les particules quand les poids deviennent trop déséquilibrés (dégénérescence).

---

Le premier résultat est le prochain :

![alt text](image.png)

Le graphique montre que le filtre particulaire fonctionne bien.

La trajectoire rouge (du filtre) suit très bien la trajectoire noire (vrai), tandis que la trajectoire verte (odométrie) dérive à cause du bruit cumulé.  

Sur les courbes d’erreur à droite, les lignes bleues représentent l’erreur réelle en position et orientation, et les lignes rouges les bornes de confiance à ±3σ.  
On observe que les erreurs sont centrées autour de zéro et contenues à l’intérieur des bandes rouges, ce qui signifie que le filtre estime correctement la position avec une incertitude cohérente.  

---

# 3. Faire varier le bruit de dynamique du filtre (matrice QEst) qu’observe-t-on ? Expliquer.

Le premier graphique généré a utilisé Qest = 1. Pour les tests, on va le varier pour 0.1, 10 et 100. Le résultat attendu est : Lorsque l’on l'augmente, les particules du filtre se dispersent plus à chaque étape de prédiction. Le filtre devient plus réactif aux incertitudes et aux erreurs d’odométrie, mais l'estimation devient plus bruitée. Une valeur trop faible de QEst rend le filtre trop confiant dans son modèle : les particules restent concentrées, la trajectoire estimée paraît plus lisse, mais le filtre réagit mal aux changements réels et peut diverger.

---

![alt text](image-1.png)

Qest = 0.1

---

![alt text](image-2.png)

Qest = 10

---

![alt text](image-3.png)

Qest = 100

---

On note que le résultat attendu est obtenu : à mesure que l'on augmente Qest, le résultat est plus adapté mais plus bruité, lorsque quando Qest est faible, le résultat est plus lisse mais moins adapté. Pour bien voir le bruit quand l'on utilise un Qest plus important, j'ai augmenté le Tf pour voir un chemin plus long :

![alt text](image-4.png)

Qest = 100

![alt text](image-5.png)

Qest = 0.1

---


# 4. Faire varier le bruit de mesure du filtre (matrice REst), qu’observe-t-on ? Expliquer.

Lorsque la matrice de bruit de mesure REst augmente, les observations sont considérées comme moins fiables.



![alt text](image-6.png)

Rest = 0.1

---

![alt text](image-7.png)

Rest = 10

---

![alt text](image-8.png)

Rest = 100

---

# 5. Faire varier le seuil de ré-échantillonnage theta_eff entre 0 et 1, tracer des histogrammes des poids en fonction de theta_eff et identifier le phénomène de dégénérescence et l’impact du ré-échantillonnage.

Le paramètre theta_eff contrôle le seuil à partir duquel le ré-échantillonnage est déclenché dans le filtre particulaire. Lorsque theta_eff est faible, le ré-échantillonnage est rare : les particules conservent leurs poids pendant plusieurs itérations, ce qui conduit à la dégénérescence. La majorité des particules voient leur poids tendre vers zéro, alors qu’une ou quelques-unes concentrent presque toute la probabilité. Ce phénomène provoque une perte de diversité et peut conduire à une divergence de l’estimation. À l’inverse, un theta_eff élevé provoque des ré-échantillonnages fréquents, maintenant une répartition plus homogène des poids et une meilleure couverture de l’espace d’état, mais au prix d’un bruit supplémentaire et d’une variabilité plus importante. Le réglage optimal se situe donc entre ces deux extrêmes, assurant un compromis.

---

![alt text](image-13.png)

![alt text](image-14.png)

# 6. Simuler un trou de mesures entre t = 250 s et t = 350 s en utilisant la variable notValidCondition et expliquer les résultats.

![alt text](image-11.png)

Durant cette période, le filtre de particules ne reçoit plus d’observations pour corriger sa position : il se base uniquement sur la modélisation de mouvement et l’odométrie. En conséquence, l’incertitude (les bandes rouges de ±3σ) augmente, surtout pour l’angle θ, tandis que l’erreur réelle (courbe bleue) dérive légèrement. Dès que les mesures reprennent, les observations permettent de réduire l’erreur et la covariance.

# 7. Modifier la fréquence des mesures (passer à 0.1 Hz) en utilisant la variable dt_meas et expliquer les résultats.

![alt text](image-12.png)

Le filtre de particules reçoit beaucoup moins d’informations de correction. Entre deux mesures, la prédiction repose uniquement sur l’odométrie, qui accumule progressivement des erreurs. Ainsi, les erreurs réelles augmentent lentement, et les incertitudes s’élargissent fortement au fil du temps. La trajectoire devient moins stable et plus divergente, illustrant l’importance d’une fréquence de mesure suffisante pour maintenir la précision du filtrage.


# 8. Faire varier le nombre d’amers (variable nLandmarks) et étudier les performances du filtre en fonction du nombre d’amers. Régler le filtre pour obtenir les meilleures performances possibles et expliquer les résultats.

![alt text](image-16.png)

nLandmarks = 5

---

![alt text](image-17.png)

nLandmarks = 10

---

![alt text](image-18.png)

nLandmarks = 15

---

![alt text](image-19.png)

nLandmarks = 20

---

![alt text](image-20.png)

nLandmarks = 40

---

![alt text](image-21.png)

nLandmarks = 60

---

![alt text](image-22.png)

nLandmarks = 100

---

# 9. Proposer une autre façon de ré-échantillonner les poids, en remplacement de la fonction re_sampling, le coder puis commenter les résultats. Vous pourrez vous aider de [12] (référence slide 36, pdf fourni avec le code).

![alt text](image-23.png)

![alt text](image-24.png)

