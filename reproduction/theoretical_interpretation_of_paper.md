# Theoretical interpretation of paper

My handwritten notes on CADE (Yang et al., USENIX Security 2021), transcribed.

## CADE Project

→ **problem:** concept drift → data too different from previously seen

**closed-world assumption:** the environment a machine learning model operates in is assumed to remain the same, but in reality they don't.

- → adversary mutations: attacker behaviour changes over time
- → benign software also evolves

**concept drift:** describes how patterns learned during training can become outdated.

**Existing solutions:** → retraining periodically

**Two types of concept drift:**

1. Introduction of a new class
2. Evolution of a known class

## Limitations of existing

→ **retraining:** in the meantime a model is retrained, it keeps making wrong predictions

→ **prediction confidence:**
softmax: converts raw outputs of neural networks (logits) into probabilities that sum to 1 or 100%.

→ when a new sample class comes, family N (new) is not among the possible outputs, so the model will classify it wrongly.

- → relative question: does this sample fit better into family A, B, or C?
- → absolute question: does this sample actually resemble the training samples belonging to family A?

→ **distance metrics in high dimensions:**

- we could measure the distance between a new sample and an existing sample
  - → example: Euclidean distance; small distance → similar, large distance → different samples
- ! however, in high-dimensional space, not reliable
  - high dimension → when you have too many features
  - **distance concentration:** under common statistical conditions, the distances become similar in large dimensionality.

**Instead:** an existing drift detection that checks how poorly a sample fits the training distribution.

## Vanilla Autoencoder

```
input → [ encoder ] → latent space → [ decoder ] → output
```

L = ‖x − x̂‖² → reconstruction error to minimize

→ **limitation:** doesn't normally use labels, so it learns to reconstruct, not to separate.

## CADE Architecture

→ **contrastive learning:** train a model by comparing similar and dissimilar samples.

In a normal autoencoder, dimension reduction happens by matrix multiplication.

### CADE Autoencoder

L = L_rec + λ L_con
(reconstruction + contrastive loss)

→ pairs of samples:

- → **positive pair:** same class → the distance is reduced
- → **negative pair:** different classes → push the distance until sufficient separation is achieved

L_con = (1 − y_ij) · d_ij² + y_ij · max(0, m − d_ij)²

- d_ij = Euclidean distance between the latent representations of the two samples
- y_ij = indicates if two samples belong to the same class: 0 = same, 1 = different

→ since the neural network is trying to minimize the loss, it learns to bring samples from the same class together.

→ the model is penalized when samples from different classes are too close.

m → margin (radius): determines the minimum distance between samples from different classes.

The total loss will be:

L_total = L_rec + λ L_con

λ → hyperparameter that controls the contrastive weight: the bigger, the more grouped.

## Drift detection

→ when an unfamiliar sample arrives, CADE measures its distance from the centroid of each known class.

**How far does a sample have to be to be considered an anomaly?**

→ instead of using a fixed threshold, because some classes might have more disparate values than others:

- calculate the Euclidean distance to the centroids
- calculate MAD: it's like a standard deviation but uses the median, making it less sensitive to extreme values

Steps:

- → calculate the distances, d̃ = median(d)
- → the absolute deviations from the median: |d_j − d̃|
- → calculate the median of the deviations: MAD_i = b · median(|d_j − d̃_i|)

**Anomaly score:**

A_i = |d_t,i − d̃_i| / MAD_i

- d_t,i = ‖z_t − c_i‖₂ → Euclidean distance between the new sample and the centroid of class i
- d̃_i → median distance of the training samples of class i

→ the sample is flagged as **drift** if A > T_MAD (the threshold), with T_MAD = 3.5 and b = 1.4826
→ A = min over all classes of A_i → we look at the closest class

## Explaining the drift

→ **goal:** find a small set of features that, if changed, would bring the drifting sample close to its nearest class centroid in the latent space. Tells the analyst *why* the sample is new.

→ **why not explain the decision boundary (traditional methods)?**
- drifting samples are far outside the training distribution, so small perturbations rarely push them across the boundary
- → no crossing → no useful gradient → bad explanation
- → so CADE explains the **distance**, not the boundary

→ **how:**
- reference sample = the training sample closest to the centroid of the nearest class
- mask m: one bit per feature, m_i ~ Bernoulli(p_i) → selected features get the value of the reference sample
- relaxed into a continuous distribution so it can be optimized with gradients (Adam)
- objective: minimize the latent distance between the perturbed sample and the centroid + λ1 · (L1 + L2 penalty on the mask)
  - → the penalty (elastic net) keeps the set of features small
- features where sample and reference already have the same value are filtered out (they can't explain anything)

## Their datasets

**Drebin** → Android malware family attribution.
- 5,560 malware samples in total → they keep the 8 families with at least 100 samples → 3,317 samples
- families: FakeInstaller 925, DroidKungFu 667, Plankton 625, GingerMaster 339, BaseBridge 330, Iconosys 152, Kmin 147, FakeDoc 132
- time-based split 80:20 (by creation time)
- 7,218 features → 1,340 after feature selection (VarianceThreshold, variance < 0.003)

**IDS2018** (CIC-IDS2018) → network intrusion detection.
- 10% of the traffic sampled → 130,702 flows
- 4 classes: Benign 66,245; SSH-Bruteforce 11,732; DoS-Hulk 43,487; Infiltration 9,238
- 83 features: categorical ones one-hot encoded, 77 statistical features min-max scaled
- split 80:20

→ **experiment:** one family is taken out of training at a time and only appears in the test set as the "new family" (drift). Results are averaged over all settings.
→ for the explanation case study they choose **FakeDoc** and take it out (Drebin), and Infiltration (IDS2018).

## Experimental setup

- encoder: 1340-512-128-32-7 (Drebin), 83-64-32-16-3 (IDS2018) → the last layer has one dimension per known class
- Adam, learning rate 0.0001, 250 epochs; batch size 32 (Drebin), 256 (IDS2018)
- λ = 0.1, m = 10, T_MAD = 3.5

**Baselines for detection:**
- → Vanilla AE: same architecture, no contrastive loss, same MAD detection
- → Transcend (Jordaney et al. 2017): uses the classifier's softmax probability as non-conformity measure (conformal prediction)

**Baselines for explanation:** random features, boundary-based explanation, COIN.

**Metric:** the detected samples are sorted by distance, like an analyst inspecting them one by one → precision, recall and F1 at the best point; "inspection effort" = how many samples need to be inspected.

## Results

**Detection** (average over all settings):

| Method | Drebin P / R / F1 | IDS2018 P / R / F1 |
|---|---|---|
| Vanilla AE | 0.63 / 0.88 / 0.72 | 0.61 / 0.99 / 0.74 |
| Transcend | 0.76 / 0.90 / 0.80 | 0.64 / 0.67 / 0.65 |
| **CADE** | **0.96 / 0.96 / 0.96** | **0.98 / 0.93 / 0.96** |

- → CADE also needs less inspection effort
- → weak case: FakeInstaller unseen → precision ~82% at 100% recall (variants of GingerMaster and Plankton under-represented in training because of the time split)
- → Transcend is good in some settings (DoS-Hulk F1 99.69%) but very unstable (high std)

**Explanation** (average latent distance to the nearest centroid, lower is better):

| Method | Drebin-FakeDoc | IDS2018-Infiltration |
|---|---|---|
| Original | 5.363 | 11.715 |
| Random | 5.422 | 11.546 |
| Boundary-based | 3.960 | 6.184 |
| COIN | 6.219 | 8.921 |
| **CADE** | **0.065** | **2.349** |

- → CADE reduces the distance by ~99% (Drebin) and ~80% (IDS2018)
- → only a few features needed: ~45 on Drebin (~3% of features), ~16 on IDS2018 (~20%)
- → **FakeDoc example:** closest family = GingerMaster; selected features are about SMS (SEND_SMS, READ_SMS, WRITE_SMS, sendTextMessage) + an ad library → matches premium-SMS billing fraud → semantically meaningful

## Real-world test (Blue Hexagon, security company)

- 20,613 Windows PE malware samples, 395 families, Aug 2019 – Feb 2020, 2,381 features (Ember-style)
- train on the top N families until Jan 10, 2020, test on the following month
- → N = 5: F1 0.97; N = 10: F1 0.95; N = 15: F1 0.87 (Transcend 0.76)
- → detects 140–161 of 155–165 unseen families

## Other experiments

- **hyperparameter sensitivity:**
  - T_MAD from 2.0 to 3.5 → Drebin F1 stays 0.96; IDS2018 0.94–0.96 → the paper's metric barely depends on the threshold
  - margin m (5, 10, 15, 20) and λ (1 → 0.001) change F1 more, especially on IDS2018 (e.g. m = 5 → 0.72)
  - Vanilla AE with T_MAD = 3.5 → precision and recall 0 (nothing flagged) → that's why it is run with threshold 0
- **evolution of a known class** (drift type 2): on the Marvin dataset the Drebin classifier drops to F1 0.70 → retraining with 150 samples chosen by CADE → 0.92 (Transcend 0.74), and much faster (1.2 h vs 10 h)

## Limitations (stated by the authors)

- → all drifting samples go into one ranked list, even if they come from several new families → clustering them is future work
- → some hyperparameters (like T_MAD) are set empirically, no systematic way to choose them
- → **assumes the training labels are clean**; mislabeled or poisoned labels are future work
- → mostly tested on new families, evolution of a known class only briefly
- → variants inside a family are a big source of false positives
- → adversarial attacks against CADE itself are future work
