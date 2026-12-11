# Appendix C: Annotated Bibliography of Foundational and Frontier Literature

This annotated bibliography curates fifty-seven numbered entries (sixty-six landmark peer-reviewed and archival works, 1951–2025) organized across Parts I through VI of *Foundations to Frontiers*.
Each entry pairs its exact published paper title, canonical publication venue, and persistent `DOI` or `arXiv` identifier with a concise synthesis of its enduring mathematical, architectural, or systems engineering contribution:

- **Part I (Entries 1–2):** Information-theoretic divergences and multiple-testing False Discovery Rate (`FDR`) foundations (`[Ch. 1]`–`[Ch. 3]`).
- **Part II (Entries 3–10):** Tree ensembles, second-order GBDTs, Shapley attributions, calibration, conformal coverage, and tabular foundation models (`[Ch. 4]`–`[Ch. 7]`).
- **Part III (Entries 11–16):** Residual highways, LayerNorm, decoupled `AdamW`, vision patchification (`ViT`), `CLIP` contrastive alignment, and `Mamba-2` State-Space Duality (`[Ch. 8]`–`[Ch. 11]`).
- **Part IV (Entries 17–38):** Modern Transformer attention (`RoPE`, `YaRN`, `FlashAttention-1/2/3`, `GQA`, `MLA`, `MoE`), `ZeRO` sharding, scaling laws, `LoRA`/`QLoRA`/`DPO`/`GRPO`, hybrid retrieval, and Roofline inference/quantization (`[Ch. 12]`–`[Ch. 16]`).
- **Part V (Entries 39–46):** Closed-loop tool reasoning, verbal reinforcement, tree search, `CodeAct` programmatic composition, unbiased `pass@k` vs. `pass^k`, and Dual-LLM prompt-injection defense (`[Ch. 17]`–`[Ch. 19]`).
- **Part VI (Entries 47–57):** Score-based SDEs, Rectified Flow `Reflow`, `DiT` / `MM-DiT` / $\pi_0$ flow policies, `SigLIP`, `NaViT`, `Mimi`/`Moshi` full-duplex speech, `I-JEPA` world models, kernel `MMD` drift tests, and MLOps governance (`[Ch. 20]`–`[Ch. 22]`).

---

## Part I — Mathematical, Statistical, and Data Foundations (Chapters 1–3)

1. **Kullback, S., & Leibler, R. A. (1951).** "On Information and Sufficiency." *The Annals of Mathematical Statistics*, 22(1), 79–86. [DOI:10.1214/aoms/1177729694](https://doi.org/10.1214/aoms/1177729694)
   Introduces relative entropy ($D_{\mathrm{KL}}(P \,\|\, Q)$) and characterizes its directional asymmetry, establishing the foundational divergence behind maximum-likelihood estimation, variational inference, RLHF/GRPO policy regularization, and Population Stability Index (`PSI`) drift detection.

2. **Benjamini, Y., & Hochberg, Y. (1995).** "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300. [DOI:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
   Replaces overly conservative family-wise Bonferroni bounds with rank-ordered False Discovery Rate (`FDR`) control, enabling high-power multi-metric online A/B experimentation and multi-feature production drift monitoring without false-alarm fatigue.

---

## Part II — Classical Machine Learning and Tabular Systems (Chapters 4–7)

3. **Breiman, L. (2001).** "Random Forests." *Machine Learning*, 45(1), 5–32. [DOI:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
   Proves that combining bootstrap aggregation with randomized split-feature subspaces lowers inter-tree correlation $\rho$, driving ensemble estimation variance toward $\rho\sigma^2$ without inflating structural approximation bias.

4. **Friedman, J. H. (2001).** "Greedy Function Approximation: A Gradient Boosting Machine." *The Annals of Statistics*, 29(5), 1189–1232. [DOI:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
   Formulates stagewise additive tree boosting as steepest functional gradient descent in prediction space, generalizing boosting to arbitrary differentiable regression, classification, and ranking losses.

5. **Chen, T., & Guestrin, C. (2016).** "XGBoost: A Scalable Tree Boosting System." *Proceedings of KDD 2016*, 785–794. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
   Combines second-order Newton-Taylor leaf objectives, explicit $L_1/L_2$ leaf-weight complexity penalties, sparsity-aware default split routing, and cache-conscious out-of-core column blocks for industrial tabular learning.

6. **Ke, G., Meng, Q., Finley, T., et al. (2017).** "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *Advances in Neural Information Processing Systems (NeurIPS 2017)*. [NeurIPS:6907](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)
   Introduces 256-bin histogram subtraction, leaf-wise best-first tree growth, Gradient-based One-Side Sampling (`GOSS`), and Exclusive Feature Bundling (`EFB`) for order-of-magnitude tabular training speedups.

7. **Lundberg, S. M., & Lee, S.-I. (2017).** "A Unified Approach to Interpreting Model Predictions." (`SHAP`). *Advances in Neural Information Processing Systems (NeurIPS 2017)*. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
   Unifies local feature attributions under cooperative-game Shapley axioms—local accuracy, missingness, and consistency—laying the mathematical foundation for polynomial-time exact `TreeSHAP`.

8. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** "On Calibration of Modern Neural Networks." *Proceedings of ICML 2017*, 1321–1330. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
   Demonstrates that deep overparameterized classifiers suffer severe confidence over-prediction (`ECE`) while retaining strong ranking accuracy, curable post-hoc via single-parameter Temperature Scaling.

9. **Romano, Y., Patterson, E., & Candès, E. J. (2019).** "Conformalized Quantile Regression." (`CQR`). *Advances in Neural Information Processing Systems (NeurIPS 2019)*. [arXiv:1905.03222](https://arxiv.org/abs/1905.03222)
   Marries heteroscedastic pinball-loss quantile regression with split-conformal residual calibration to deliver adaptive prediction intervals carrying exact finite-sample $\ge 1 - \alpha$ marginal coverage guarantees.

10. **Hollmann, N., Müller, S., Purucker, L., et al. (2025).** "Accurate Predictions on Small Data with a Tabular Foundation Model." (`TabPFN-v2`). *Nature*, 637, 319–326. [DOI:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6)
    Demonstrates that Transformers pretrained over millions of synthetic structural causal models perform amortized Bayesian inference via in-context learning, matching or surpassing tuned GBDTs on small-to-medium ($\le 10{,}000$-row) tabular datasets in one forward pass.

---

## Part III — Deep Learning and Geometric Representations (Chapters 8–11)

11. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** "Deep Residual Learning for Image Recognition." (`ResNet`). *Proceedings of CVPR 2016*, 770–778. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
    Establishes additive identity residual highways $\mathbf{y} = \mathbf{x} + \mathcal{F}(\mathbf{x})$ whose unit-diagonal Jacobian contribution prevents multiplicative gradient vanishing across arbitrarily deep networks.

12. **Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016).** "Layer Normalization." *arXiv preprint*. [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)
    Normalizes activation statistics per token across the hidden dimension independently of mini-batch size, becoming the structural backbone of sequence models and Pre-Norm Transformers.

13. **Loshchilov, I., & Hutter, F. (2019).** "Decoupled Weight Decay Regularization." (`AdamW`). *Proceedings of ICLR 2019*. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
    Proves that $L_2$ weight penalties coupled inside adaptive second-moment denominators distort effective regularization across coordinates, establishing decoupled `AdamW` as the standard foundation-model optimizer.

14. **Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al. (2021).** "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." (`ViT`). *Proceedings of ICLR 2021*. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
    Shows that tokenizing images into non-overlapping spatial patches processed by standard isotropic Transformers outperforms convolutional inductive biases once scaled on large pretraining corpora.

15. **Radford, A., Kim, J. W., Hallacy, C., et al. (2021).** "Learning Transferable Visual Models From Natural Language Supervision." (`CLIP`). *Proceedings of ICML 2021*, 8748–8763. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
    Aligns dual image and text encoders via large-batch bidirectional `InfoNCE` contrastive pretraining, unlocking zero-shot open-vocabulary visual recognition and cross-modal retrieval.

16. **Dao, T., & Gu, A. (2024).** "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality." (`Mamba-2`). *Proceedings of ICML 2024*. [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
    Proves exact algebraic equivalence between selective state-space models and semiseparable masked linear attention, enabling $O(L)$ Tensor-Core block-matrix scans running $2\text{–}8\times$ faster than recurrent scans.

---

## Part IV — Transformers and Large Language Models (Chapters 12–16)

17. **Vaswani, A., Shazeer, N., Parmar, N., et al. (2017).** "Attention Is All You Need." *Advances in Neural Information Processing Systems (NeurIPS 2017)*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
    Replaces sequential recurrence with parallelizable scaled dot-product Multi-Head Attention, launching modern foundation-model scaling.

18. **Su, J., Ahmed, M., Lu, Y., et al. (2024).** "RoFormer: Enhanced Transformer with Rotary Position Embedding." (`RoPE`). *Neurocomputing*, 568, 127063. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
    Encodes relative token offsets $(m - n)$ via orthogonal 2D complex-plane rotations of queries and keys that commute cleanly with autoregressive KV caching and extend naturally to axial `2D`/`3D-RoPE`.

19. **Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2024).** "YaRN: Efficient Context Window Extension of Large Language Models." *Proceedings of ICLR 2024*. [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)
    Combines NTK-by-parts wavelength-aware rotary interpolation with attention logit temperature scaling to extend pretrained `RoPE` context windows smoothly past $128\text{k}$ tokens.

20. **Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020).** "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models." *Proceedings of SC20*. [arXiv:1910.02054](https://arxiv.org/abs/1910.02054)
    Eliminates data-parallel memory redundancy by partitioning the $16\Psi$-byte static optimizer, gradient, and parameter state across `ZeRO-1/2/3` (`FSDP`) ranks via overlapped `AllGather` and `ReduceScatter` collectives.

21. **Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022)** "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)), **Dao, T. (2024)** "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning" ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)), & **Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., & Dao, T. (2024)** "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision" ([arXiv:2407.08608](https://arxiv.org/abs/2407.08608)). *NeurIPS 2022 / ICLR 2024 / NeurIPS 2024*.
    Tiles exact online-softmax attention inside on-chip SRAM ($O(L)$ HBM footprint) and exploits Hopper asynchronous `TMA`/`WGMMA` warp specialization and `FP8` block scaling near peak hardware TFLOP/s.

22. **Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022).** "Training Compute-Optimal Large Language Models." (`Chinchilla`). *Advances in Neural Information Processing Systems (NeurIPS 2022)*. [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
    Fits parametric loss laws $L(N, D)$ establishing that compute-optimal pretraining scales model parameters $N$ and training tokens $D$ proportionally ($D^* \approx 20N$ under $C \approx 6ND$).

23. **Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023).** "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints." *Proceedings of EMNLP 2023*. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
    Shares each Key/Value head across groups of $g$ query heads, cutting KV-cache HBM capacity and decode memory-bandwidth traffic by $4\text{–}8\times$ with negligible perplexity loss.

24. **Dai, D., Deng, C., Zhao, C., et al. (2024)** "DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models" ([arXiv:2401.06066](https://arxiv.org/abs/2401.06066)), **DeepSeek-AI (2024)** "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" (`MLA`, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)), & **DeepSeek-AI (2024)** "DeepSeek-V3 Technical Report" ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)). *ACL 2024 / arXiv*.
    Integrates fine-grained shared-plus-routed Mixture-of-Experts, low-rank Multi-Head Latent Attention (`MLA`) KV compression, auxiliary-loss-free router bias balancing, Multi-Token Prediction, and native `FP8` pretraining.

25. **Hu, E. J., Shen, Y., Wallis, P., et al. (2022).** "LoRA: Low-Rank Adaptation of Large Language Models." *Proceedings of ICLR 2022*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
    Freezes base weights while training rank-decomposed adapter updates $\Delta\mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ at $< 1\%$ parameter cost and zero merged-weight inference latency overhead.

26. **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** "QLoRA: Efficient Finetuning of Quantized LLMs." *Advances in Neural Information Processing Systems (NeurIPS 2023)*. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
    Introduces information-theoretically optimal `4-bit NormalFloat (NF4)` quantization, double-quantized scale factors, and CPU-paged optimizers to fine-tune $70\text{B}$ models on a single $48\text{–}80\text{ GB}$ GPU.

27. **Rafailov, R., Sharma, A., Mitchell, E., et al. (2023).** "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." (`DPO`). *Advances in Neural Information Processing Systems (NeurIPS 2023)*. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
    Derives a closed-form change of variables expressing Bradley-Terry reward modeling directly through policy-to-reference log-likelihood ratios, aligning models via supervised binary cross-entropy without PPO critics.

28. **Shao, Z., Wang, P., Zhu, Q., et al. (2024)** "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" (`GRPO`, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) & **DeepSeek-AI (2025)** "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)). *arXiv*.
    Replaces learned PPO value networks with group-normalized verifiable-reward advantages (`GRPO`), demonstrating that pure RLVR induces emergent self-verification, backtracking, and test-time reasoning scaling.

29. **Malkov, Y. A., & Yashunin, D. A. (2020).** "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs." (`HNSW`). *IEEE TPAMI*, 42(4), 824–836. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
    Constructs multi-layer navigable small-world proximity graphs achieving logarithmic-time high-recall vector retrieval across tens of millions of embeddings.

30. **Lewis, P., Perez, E., Piktus, A., et al. (2020).** "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." (`RAG`). *Advances in Neural Information Processing Systems (NeurIPS 2020)*. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
    Couples parametric sequence generators with non-parametric dense document indices for hot-updatable, citation-grounded knowledge synthesis.

31. **Khattab, O., & Zaharia, M. (2020).** "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT." *Proceedings of SIGIR 2020*, 39–48. [arXiv:2004.12832](https://arxiv.org/abs/2004.12832)
    Preserves token-level document representations scored via pre-indexable `MaxSim` late interaction, matching joint Cross-Encoder precision at sub-linear retrieval latency (and inspiring visual `ColPali`).

32. **Kusupati, A., Bhatt, G., Rege, A., et al. (2022).** "Matryoshka Representation Learning." (`MRL`). *Advances in Neural Information Processing Systems (NeurIPS 2022)*. [arXiv:2205.13147](https://arxiv.org/abs/2205.13147)
    Optimizes multi-granularity contrastive losses across nested vector prefixes ($d \in \{64, 128, \dots, 1024\}$), enabling coarse-to-fine ANN retrieval cascades that shrink index DRAM footprints by $4\text{–}16\times$.

33. **Kwon, W., Li, Z., Zhuang, S., et al. (2023).** "Efficient Memory Management for Large Language Model Serving with PagedAttention." (`vLLM`). *Proceedings of SOSP 2023*, 611–626. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
    Applies operating-system virtual block paging to autoregressive KV caches, slashing internal and external HBM fragmentation below $4\%$ and multiplying concurrent serving throughput.

34. **Zheng, L., Yin, L., Xie, Z., et al. (2024).** "SGLang: Efficient Execution of Structured Language Model Programs." (`RadixAttention`). *Advances in Neural Information Processing Systems (NeurIPS 2024)*. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
    Introduces content-addressed LRU Radix-tree KV prefix reuse alongside compressed jump-forward finite-state-machine constrained decoding for low-latency multi-turn agentic workloads.

35. **Leviathan, Y., Kalman, M., & Matias, Y. (2023).** "Fast Inference from Transformers via Speculative Decoding." *Proceedings of ICML 2023*, 19274–19286. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
    Verifies $\gamma$ fast draft tokens in a single parallel target forward pass via modified rejection sampling, accelerating HBM-bandwidth-bound decode $2\text{–}3\times$ while preserving the exact target distribution.

36. **Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023).** "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." *Proceedings of ICLR 2023*. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
    Uses blockwise Cholesky inverse-Hessian column error compensation to quantize $70\text{B}\text{–}175\text{B}$ models cleanly to `4-bit` weights in a few GPU-hours.

37. **Lin, J., Tang, J., Tang, H., et al. (2024).** "AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration." *Proceedings of MLSys 2024*. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
    Protects the $0.1\text{–}1\%$ of weight channels paired with salient activation magnitudes via hardware-friendly per-channel scaling prior to `W4A16` rounding, preventing calibration-set overfitting.

38. **Xiao, G., Lin, J., Seznec, M., et al. (2023).** "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models." *Proceedings of ICML 2023*, 38087–38099. [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
    Migrates emergent activation-channel outlier scales mathematically into weights ($\mathbf{Y} = (\mathbf{X}\mathrm{diag}(\mathbf{s})^{-1})(\mathrm{diag}(\mathbf{s})\mathbf{W})$) to enable low-loss `W8A8` `INT8`/`FP8` Tensor-Core GEMMs.

---

## Part V — Agentic AI and Autonomous Systems (Chapters 17–19)

39. **Yao, S., Zhao, J., Yu, D., et al. (2023).** "ReAct: Synergizing Reasoning and Acting in Language Models." *Proceedings of ICLR 2023*. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
    Interleaves explicit verbal reasoning traces with grounded tool invocations and environment observations, curbing open-loop chain-of-thought hallucination.

40. **Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023).** "Toolformer: Language Models Can Teach Themselves to Use Tools." *Advances in Neural Information Processing Systems (NeurIPS 2023)*. [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)
    Demonstrates self-supervised learning of calibrated tool invocation timing and argument formatting by retaining API calls that measurably lower future-token cross-entropy.

41. **Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., & Yao, S. (2023).** "Reflexion: Language Agents with Verbal Reinforcement Learning." *Advances in Neural Information Processing Systems (NeurIPS 2023)*. [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)
    Converts deterministic compiler or test-suite verifier failures into structured natural-language self-critiques persisted across episodic trials without parameter updates.

42. **Zhou, A., Yan, K., Shlapentokh-Rothman, M., Wang, H., & Wang, Y.-X. (2024).** "Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models." (`LATS`). *Proceedings of ICML 2024*. [arXiv:2310.04406](https://arxiv.org/abs/2310.04406)
    Embeds LLM action expansion and value reflection inside UCT Monte Carlo Tree Search over reversible execution environments.

43. **Wang, X., Chen, Y., Yuan, L., Zhang, Y., Li, Y., Peng, H., & Ji, H. (2024).** "Executable Code Actions Elicit Better LLM Agents." (`CodeAct`). *Proceedings of ICML 2024*. [arXiv:2402.01030](https://arxiv.org/abs/2402.01030)
    Replaces single-call JSON tool turns with sandboxed executable Python scripts composing loops, conditionals, and multi-tool pipelines in one action turn, cutting multi-step latency and context bloat.

44. **Chen, M., Tworek, J., Jun, H., et al. (2021).** "Evaluating Large Language Models Trained on Code." (`Codex` & `pass@k`). *arXiv preprint*. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374)
    Establishes functional unit-test execution grading for code generation and formalizes the unbiased combinatorial discovery estimator $\widehat{\mathrm{pass}@k} = 1 - \binom{n-c}{k}/\binom{n}{k}$.

45. **Yao, S., Shinn, N., Razavi, P., & Narasimhan, K. (2025).** "$\tau$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains." (`pass^k`). *Proceedings of ICLR 2025*. [arXiv:2406.12045](https://arxiv.org/abs/2406.12045)
    Introduces multi-turn policy-compliance agent evaluation and the all-trial production reliability metric `pass^k` (unbiasedly estimated by $\binom{c}{k}/\binom{n}{k}$), exposing steep reliability decay across repeated customer trials.

46. **Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023)** "Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection" (`Indirect Prompt Injection`, [arXiv:2302.12173](https://arxiv.org/abs/2302.12173)) & **Debenedetti, E., Shumailov, I., Fan, T., et al. (2025)** "Defeating Prompt Injections by Design" (`CaMeL`, [arXiv:2503.18813](https://arxiv.org/abs/2503.18813)). *AISec 2023 / arXiv*.
    Proves that untrusted retrieved documents hijack privileged agent tools and demonstrates how Dual-LLM capability-and-dataflow taint separation severs the Lethal Trifecta deterministically.

---

## Part VI — Multimodal Frontiers and Production Engineering (Chapters 20–22)

47. **Ho, J., Jain, A., & Abbeel, P. (2020).** "Denoising Diffusion Probabilistic Models." (`DDPM`). *Advances in Neural Information Processing Systems (NeurIPS 2020)*. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
    Establishes the reweighted $\boldsymbol{\epsilon}$-prediction score-matching objective and closed-form Gaussian corruption schedules underpinning modern continuous visual and audio synthesis.

48. **Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021).** "Score-Based Generative Modeling through Stochastic Differential Equations." *Proceedings of ICLR 2021*. [arXiv:2011.13456](https://arxiv.org/abs/2011.13456)
    Unifies discrete diffusion models under continuous-time Itô SDEs and derives the deterministic Fokker-Planck Probability-Flow ODE sharing identical time-marginal densities.

49. **Liu, X., Gong, C., & Liu, Q. (2023).** "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow." (`Reflow`). *Proceedings of ICLR 2023*. [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
    Proves that iterative deterministic ODE coupling (`Reflow`) untangles crossing linear interpolation chords via Picard-Lindelöf uniqueness, straightening marginal transport trajectories for $1\text{–}4$ step Euler generation.

50. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023)** "Flow Matching for Generative Modeling" ([arXiv:2210.02747](https://arxiv.org/abs/2210.02747)), **Peebles, W., & Xie, S. (2023)** "Scalable Diffusion Models with Transformers" (`DiT`, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)), & **Black, K., Brown, N., Driess, D., et al. (2024)** "$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control" ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)). *ICLR 2023 / ICCV 2023 / arXiv*.
    Unites continuous conditional velocity regression with `adaLN-Zero` patch Transformers and VLM-conditioned $50\text{-Hz}$ flow-matching robotic action-chunk experts.

51. **Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., Levi, Y., et al. (2024).** "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis." (`MM-DiT`). *Proceedings of ICML 2024*. [arXiv:2403.03206](https://arxiv.org/abs/2403.03206)
    Introduces Joint Multimodal Diffusion Transformers (`MM-DiT`) with modality-specific projections and `QK-Norm`, alongside logit-normal and resolution-shifted flow-matching schedules.

52. **Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023).** "Sigmoid Loss for Language Image Pre-Training." (`SigLIP`). *Proceedings of ICCV 2023*, 11975–11986. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
    Replaces `CLIP`'s global-batch softmax normalization with independent pairwise binary logistic losses, eliminating cross-node denominator synchronization bottlenecks to power modern VLM vision towers.

53. **Dehghani, M., Djolonga, J., Mustafa, B., Padlewski, P., Heek, J., Gilmer, J., Steiner, A. P., et al. (2023).** "Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution." *Advances in Neural Information Processing Systems (NeurIPS 2023)*. [arXiv:2307.06304](https://arxiv.org/abs/2307.06304)
    Packs arbitrary-resolution variable-aspect patch grids into sequence-packed Transformers without fixed-square geometric distortion or small-glyph OCR aliasing.

54. **Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., & Zeghidour, N. (2024).** "Moshi: a speech-text foundation model for real-time dialogue." (`Mimi` `RVQ` & `Moshi`). *arXiv preprint*. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)
    Combines a $12.5\text{ Hz}$ semantic-acoustic split `RVQ` neural audio codec (`Mimi`) with a simultaneous dual-stream Temporal-Depth + Inner Monologue Transformer for `< 200 ms` zero-`VAD` full-duplex dialogue.

55. **Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023).** "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture." (`I-JEPA`). *Proceedings of CVPR 2023*, 15619–15629. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
    Predicts masked target representations strictly in abstract latent space using an `EMA` target encoder, avoiding stochastic pixel-level nuisance reconstruction and grounding `JEPA` world models.

56. **Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A. (2012).** "A Kernel Two-Sample Test." (`MMD`). *Journal of Machine Learning Research (JMLR)*, 13, 723–773. [JMLR:v13/gretton12a](https://jmlr.org/papers/v13/gretton12a.html)
    Establishes unbiased reproducing-kernel Hilbert space Maximum Mean Discrepancy (`MMD`) U-statistics and permutation testing for high-dimensional multivariate and embedding drift detection.

57. **Sculley, D., Holt, G., Golovin, D., et al. (2015)** "Hidden Technical Debt in Machine Learning Systems" ([NeurIPS:5656](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)) & **Mitchell, M., Wu, S., Zaldivar, A., et al. (2019)** "Model Cards for Model Reporting" ([arXiv:1810.03993](https://arxiv.org/abs/1810.03993)). *NeurIPS 2015 / FAT\* 2019*.
    Diagnoses pipeline entanglement, training-serving skew, and hidden feedback loops while standardizing disaggregated subgroup governance reporting across production MLOps and LLMOps lifecycles.
