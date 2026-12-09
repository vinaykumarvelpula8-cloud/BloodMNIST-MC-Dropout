# Uncertainty-Aware Convolutional Neural Network with Monte Carlo Dropout for Blood Cell Classification

## Reproducibility

From the repository root, install the dependencies and execute the experiments:

```bash
pip install -r requirements.txt
python experiments.py
```

The script loads `config.yaml`, downloads the official BloodMNIST archive (Yang et al., 2024), verifies its MD5 checksum and exports checkpoints, metrics and figures. If automatic downloading fails, download [bloodmnist.npz](https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1) and place it in `data/`. The notebook `main.ipynb` documents the implementation. A CUDA-compatible PyTorch installation is recommended for GPU execution. The recorded environment and selected hyperparameters are available in [`results/run_metadata.json`](results/run_metadata.json). Exact numerical reproducibility across different hardware is not guaranteed.

## 1. Introduction

The automatic classification of blood cells provides a convenient environment for exploring the reliability of prediction in medical image classification. While the ability to classify the morphology of cells is possible using convolutional neural networks (CNNs), it is important to note that accuracy is not a sufficiently robust figure to stand alone. In this work, we explore whether the Monte Carlo (MC) Dropout can achieve better probability calibration and error identification than that of its deterministic CNN inference.

BloodMNIST is a subset of the MedMNIST benchmark consisting of 17,092 RGB microscopy images of 28 × 28 pixels for eight classes of blood cells ( Yang et al., 2023). It includes 11,959 training, 1,712 validation and 3,421 test images pre-defined in its partitions. The data set offers moderate experimental complexity, but is associated with normal blood cell morphology and not clinical diagnosis of a disease. Evaluation is also driven by class imbalance, as well.

This hypothesis is that the average of stochastic predictions makes for a more probable prediction without necessarily making it more accurate; and that the average of stochastic predictions identifies classifications that are not certain. The adapted Week 6 SimpleCNN serves as a baseline, whereas deterministic inference with dropout-trained weights allows the identification of the extra contribution of the stochastic inference.

![Representative BloodMNIST training images](results/sample_images.png)

*Figure 1. Representative training images across eight blood cell categories.*

## 2. Methodology

The architecture follows that of the SimpleCNN for week 6 of the teaching module (Sheffield Hallam University, 2026). The two convolutional layers have 16 and 32 filters, respectively, and a kernel size of 3 × 3, padding of 1, rectified linear unit activation, and 2 × 2 max pooling. The resulting 32 × 7 × 7 feature maps are flattened and fed into a 128 unit fully connected layer and an eight unit classification output. There are 206,952 trainable parameters in each architecture. The hidden dense activation is followed by a dropout.

Three conditions are evaluated:

| Condition | Training | Inference |
|---|---|---|
| A: SimpleCNN | No dropout | Deterministic |
| B: Dropout CNN | Dropout regularisation | Deterministic |
| C: MC Dropout | Same checkpoint as B | Stochastic |

MC Dropout estimates the predictive inference in the Bayesian way by repeatedly masking random inputs (Gawlikowski et al., 2023). The mean predictive probability for class $k$ is obtained over $T$ stochastic forward passes:

$$\bar p_k=\frac{1}{T}\sum_{t=1}^{T}p_{t,k}.$$

The overall uncertainty is captured by the predictiveness entropy $H(\bar p)=-\sum_k\bar p_k\log\bar p_k$. The difference between the mean individual prediction entropy and the predictive entropy is termed mutual information, and it is a good approximation to the uncertainty due to model disagreement. Both measures do not ensure that new data is recognized.

The sharing of trained weights between B and C controls for training differences. Comparing A and B also looks at regularisation but in a separate context and with different search spaces and hyperparameters chosen for each, restricting the strictly isolated causal interpretation.

## 3. Experimental Setup

Images are converted to channel-first tensors and normalised to the range of −1 to 1. The original partitions have not been changed. The parameters used in Adam optimisation are: Σ loss function, weight decay = 0.0001, batch size = 128, maximum number of epochs = 30 epochs. Early stopping is used for validation negative log-likelihood (NLL), patience is set to 5 epochs and the best checkpoint is restored.

There are eight configurations: learning rates of 0.001 and 0.0001; dropout rates of 0, 0.2, 0.3, and 0.5. The best configuration for each model family is found by validation NLL. Validation NLL is used to select the number of stochastic passes from the options of 10, 30 and 50. Seeds used in final evaluation: 42, 123 and 2026; seed 42 is also used for tuning. As a result of this the three-seed summary includes the tuning seed instead of three entirely separate selection experiments. The test set is not used for model selection.

Experiments ran on a Tesla T4 GPU using Python 3.13.16, PyTorch 2.14.1+cu130, NumPy 2.4.6, pandas 2.2.3 and scikit-learn 1.6.1. There are six trained checkpoints in `models/`.

Macro F1 and balanced accuracy correct for class imbalance while macro one-versus-rest ROC-AUC corrects for discrimination. Probability quality is judged using NLL and multiclass Brier score and ECE (15 bins). Entropy-based error AUROC and risk–coverage analysis evaluate uncertainty ranking. Robustness is evaluated with the use of Gaussian noise added to the original unit intensity scale with standard deviations of 0.1 and 0.2.

## 4. Results and Discussion

### 4.1 Hyperparameter selection

| Learning rate | Dropout | Validation NLL | Macro F1 |
|---:|---:|---:|---:|
| 0.001 | 0.0 | 0.2134 | 0.9242 |
| 0.001 | 0.2 | 0.1989 | 0.9278 |
| 0.001 | 0.3 | 0.2079 | 0.9164 |
| 0.001 | 0.5 | 0.1966 | 0.9341 |
| 0.0001 | 0.0 | 0.3595 | 0.8570 |
| 0.0001 | 0.2 | 0.3595 | 0.8501 |
| 0.0001 | 0.3 | 0.3658 | 0.8468 |
| 0.0001 | 0.5 | 0.3735 | 0.8426 |

A learning rate of 0.001 was chosen for both families, and dropout of 0.5 for B and C. The poor learning rate is not a problem of its nature, but was attributable to the limited learning budget. Thirty stochastic passes gave validation NLL of 0.2023 while 10 and 50 passes gave 0.2119 and 0.2041 respectively. A higher sample number did not result in a significant improvement in this search.

![Hyperparameter search](results/hyperparameters.png)

*Figure 2. Validation NLL across eight configurations.*

### 4.2 Comparative performance

| Test metric (mean ± SD) | A | B | C |
|---|---:|---:|---:|
| Accuracy | 0.9148 ± 0.0048 | 0.9145 ± 0.0139 | 0.9140 ± 0.0142 |
| Macro F1 | 0.9030 ± 0.0066 | 0.9011 ± 0.0182 | 0.9003 ± 0.0190 |
| Balanced accuracy | 0.9023 ± 0.0053 | 0.8986 ± 0.0204 | 0.8983 ± 0.0209 |
| ROC-AUC | 0.9930 ± 0.0007 | 0.9924 ± 0.0020 | 0.9923 ± 0.0021 |
| NLL | 0.2456 ± 0.0162 | 0.2476 ± 0.0320 | 0.2585 ± 0.0367 |
| Brier score | 0.1221 ± 0.0058 | 0.1237 ± 0.0166 | 0.1279 ± 0.0176 |
| ECE | 0.0137 ± 0.0036 | 0.0141 ± 0.0016 | 0.0393 ± 0.0109 |
| Error AUROC | 0.9151 ± 0.0016 | 0.9139 ± 0.0050 | 0.9108 ± 0.0056 |
| Risk at 80% coverage | 0.0171 ± 0.0002 | 0.0195 ± 0.0051 | 0.0209 ± 0.0078 |
| Inference ms/image | 0.0157 ± 0.0007 | 0.0164 ± 0.0003 | 0.1299 ± 0.0104 |

All models have good discrimination although slightly lower accuracy is achieved by MC Dropout than by both deterministic models. NLL is reduced by about 0.0109, Brier score by 0.0042 and ECE by 0.0251, with respect to B. This is in contradiction to the clean-image calibration hypothesis. Calibration is a crucial component to consider separately from the accuracy of classification as high discrimination does not necessarily ensure reliability of probabilities (Minderer et al., 2021).

There may also be lower variability across seeds indicating more consistent performance in these runs. But three seeds are not enough to make a statement of statistical significance. Results per class will reveal disparities not visible at the aggregate level: Class C has about 99.9% platelet recall and 80.2% monocyte recall. This indicates that it is not strictly valid to have equal confidence in the cells of a category.

![Reliability comparison](results/reliability.png)

*Figure 3. Reliability diagrams for seed 42.*

### 4.3 Uncertainty, robustness and efficiency

MC Dropout makes a mean entropy of 0.300 when it is correct and a mean entropy of 0.995 when it is incorrect. The error rate drops to about 2.09% when it retains the 80% least uncertain images. However, B gets 1.95% and A gets 1.71% at the same coverage. Thus, there is no specific improvement in the uncertainty information supplied by the stochastic inference over the deterministic one for error ranking. The mutual information has an error AUROC of 0.8505, which is lower than C's AUROC of error entropy 0.9108.

![Selective prediction](results/risk_coverage.png)

*Figure 4. Risk–coverage comparison for seed 42.*

If the noise standard deviation is 0.2 then the accuracy of C is 59.22% and the ECE is 0.2285. C has lower ECE than A and B (0.2800 and 0.3245 respectively), but A has better accuracy of 62.93%. Stochastic averaging thus provides some benefit of calibration in the case of synthetic corruption, but not discrimination. The high cost of measurement inference is about 7.9 times that of B, which restricts the efficiency of routine application. No measure was taken of energy consumption.

![Robustness comparison](results/robustness.png)

*Figure 5. Mean robustness results across three seeds.*

### 4.4 Limitations and responsible AI

Low resolution of images will limit morphological detail and Gaussian noise will not be able to capture true differences in staining, equipment or in populations. Demographic/patient identifiers are not included in the provided arrays, and so cannot be used to conduct a fairness analysis of subgroups and/or patient-level separation. The experiment does not rely on new records collected specifically for the experiment, but on a public set of records. However, for medical imaging AI (Tejani et al., 2024), external testing, transparency and human oversight are still needed. There is a lack of a clinically safe threshold here and uncertainty regarding classification that might lead to a specialist review.

Full evidence: [`metrics_summary.csv`](results/metrics_summary.csv), [`metrics_per_seed.csv`](results/metrics_per_seed.csv), [`class_metrics.csv`](results/class_metrics.csv), [`hyperparameter_results.csv`](results/hyperparameter_results.csv), [`mc_sample_tuning.csv`](results/mc_sample_tuning.csv) and [`robustness.csv`](results/robustness.csv).

## 5. Conclusion

The interpretable estimate of predictive uncertainty does not necessarily correspond to better performance than the deterministic CNN inference on clean BloodMNIST images as achieved by MC Dropout. It's improved performance under Gaussian corruption comes at a considerable cost to its performance and is conditional. In both cases, SimpleCNN outperforms the other competitors on clean images, and highlights the importance of uncertainty as a separate factor to be taken into account. We recommend more studies on the validation fitted temperature scaling, deep ensembles and more number of seeds and higher resolution external datasets. This is still a research system and is not a clinically tested classifier.

## References

- Gawlikowski, J. et al. (2023) ‘A survey of uncertainty in deep neural networks’, *Artificial Intelligence Review*, 56(Suppl. 1), pp. 1513–1589. https://doi.org/10.1007/s10462-023-10562-9
- Minderer, M. et al. (2021) ‘Revisiting the calibration of modern neural networks’, *Advances in Neural Information Processing Systems*, 34. https://papers.neurips.cc/paper_files/paper/2021/hash/8420d359404024567b5aefda1231af24-Abstract.html
- Sheffield Hallam University (2026) *Introduction to AI Technologies: Week 6 laboratory material (Importing_MedMNIST_Simple_CNN.ipynb)*. Internal teaching resource.
- Tejani, A.S. et al. (2024) ‘Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 update’, *Radiology: Artificial Intelligence*, 6(4), e240300. https://doi.org/10.1148/ryai.240300
- Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H. and Ni, B. (2023) ‘MedMNIST v2 – a large-scale lightweight benchmark for 2D and 3D biomedical image classification’, *Scientific Data*, 10, 41. https://doi.org/10.1038/s41597-022-01721-8
- Yang, J. et al. (2024) *MedMNIST+: 18x standardized datasets for 2D and 3D biomedical image classification with multiple size options*. Version 3.0. Zenodo. https://doi.org/10.5281/zenodo.10519652

## AI Transparency Declaration

**AITS Level 1 – No AI** Artificial Intelligence (AI) has not been used for any part of the activity.