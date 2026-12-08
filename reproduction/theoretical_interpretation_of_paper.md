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

## Their datasets

**Drebin** → malware family attribution.
They select 8 families, each 1,100 samples.
→ They choose FakeDoc and take it out.
