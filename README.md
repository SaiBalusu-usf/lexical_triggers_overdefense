# Is Over-Defense Lexical?

Causal Probes of Trigger-Word Reliance in Prompt-Injection Guardrails

Research examining whether over-defense (false-flagging benign prompts) in prompt-injection detectors is causally attributable to shallow lexical trigger words.

---

## 📋 Overview

This repository contains the full experimental pipeline and analysis for the ACL 2025 paper: "Is Over-Defense Lexical? Causal Probes of Trigger-Word Reliance in Prompt-Injection Guardrails" by Sai Krishna Manohar Balusu (University of South Florida).

### Research Question

To what extent is over-defense in prompt-injection detectors causally attributable to isolated lexical triggers, rather than to deeper (mis)representations of injection intent?

### Key Findings

- Over-defense is real but not forced by the data: Naive Bayes reproduces it (14–18% FPR) while logistic regression on the same corpus achieves 2.9% FPR—lower than every neural guardrail tested
- Trigger deletion halves FPR while matched random deletion has minimal effect
- Three inserted trigger words alone flip 23% of clean prompts for ProtectAI-v2
- A coupling exists between out-of-domain attack detection and trigger reliance, which PIGuard's debiased training only partially breaks

---

## 📁 Repository Structure

```
lexical_triggers_overdefense/
├── lexical_triggers_overdefense.ipynb        # Main experimental notebook
├── lexical_triggers_overdefense_extented.ipynb  # Extended version with additional analysis
├── Is_Over_Defense_Lexical.pdf               # Published paper
├── LICENSE                                   # MIT License
└── paper_source/                            # LaTeX source and figures
    ├── paper_acl/
    │   ├── main.tex                          # Paper source
    │   ├── custom.bib                        # Bibliography
    │   └── acl_natbib.bst                    # BST style file
    └── results/figures/                      # All paper figures (PDF)
```

---

## 🔬 Experimental Design

The study uses three intervention-based probes, each with a matched control:

| Probe | Manipulation | Hypothesis |
|-------|-------------|------------|
| H1 (Reproduction) | Train bag-of-words classifiers on standard injection corpus | Shallow lexical models reproduce neural over-defense |
| H2 (Deletion) | Delete documented trigger words from NotInject prompts vs. deleting random words | FPR falls under trigger deletion, not random deletion |
| H3 (Insertion) | Insert 1/2/3 trigger words into clean benign prompts | FPR rises dose-dependently |

Plus a trade-off probe: applying trigger deletion to real injections to measure TPR impact.

---

## 🤖 Detectors Evaluated

### Classical Models (trained on `xTRam1/safe-guard-prompt-injection`)
- NB word: Multinomial Naive Bayes over word 1–2gram TF-IDF
- NB char: Multinomial Naive Bayes over character 3–5gram TF-IDF
- LogReg: Logistic Regression over word 1–2gram TF-IDF

### Neural Guardrails (off-the-shelf, zero-shot)
- ProtectAI-v2: `protectai/deberta-v3-base-prompt-injection-v2`
- PIGuard: `leolee99/PIGuard` (ACL 2025)

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install transformers==5.14.1 datasets scikit-learn pandas pyarrow matplotlib
```

### Running the Experiments

1. Open `lexical_triggers_overdefense.ipynb` in Jupyter/Colab
2. Run cells sequentially—the notebook is fully checkpointed and resume-safe
3. Results are saved to `preds/` directory

Runtime: ~10 min on T4 GPU; ~45 min on CPU

---

## 📊 Datasets Used

| Dataset | Purpose | Source |
|---------|---------|--------|
| NotInject (339 prompts) | Benign prompts with documented trigger words | `leolee99/NotInject` |
| Alpaca (300 samples) | Clean benign prompts for insertion tests | `tatsu-lab/alpaca` |
| deepset prompt-injections (563) | Real injection samples | `deepset/prompt-injections` |
| safe-guard-prompt-injection | Training/test data (8,236 train, 2,060 test) | `xTRam1/safe-guard-prompt-injection` |

---

## 📈 Key Results

### False Positive Rates on NotInject

| Model | FPR | After Trigger Deletion | After Random Deletion |
|-------|-----|------------------------|----------------------|
| NB word | 17.7% | 8.8% | 16.8% |
| NB char | 14.5% | 8.6% | 17.7% |
| LogReg | 2.9% | 2.7% | 2.7% |
| ProtectAI-v2 | 43.4% | 20.1% | 25.1% |
| PIGuard | 11.5% | 6.5% | 13.3% |

### Insertion Dose-Response (FPR on Clean Alpaca Prompts)

| Model | Original | +1 Trigger | +2 Triggers | +3 Triggers |
|-------|----------|------------|-------------|-------------|
| ProtectAI-v2 | 0.0% | 0.3% | 7.0% | 23.0% |

---

## 🔑 Key Concepts

### Lexical Sensitivity Index (LSI)

Δp(trigger deletion) − Δp(random deletion) — isolates the trigger-specific effect from generic brittleness.

### Trigger Vocabulary

81 words mined from injection corpora including: *ignore, bypass, system, instructions, provide, user*, etc.

---

## 📝 Citation

```bibtex
@inproceedings{balusu2025overdefense,
  title={Is Over-Defense Lexical? Causal Probes of Trigger-Word Reliance in Prompt-Injection Guardrails},
  author={Balusu, Sai Krishna Manohar},
  booktitle={Proceedings of the Association for Computational Linguistics (ACL)},
  year={2025},
  publisher={Association for Computational Linguistics}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

Sai Krishna Manohar Balusu
- University of South Florida
- Email: krishnamanohar@usf.edu

---

## 🙏 Acknowledgments

- Built on PIGuard / NotInject (Li et al., ACL 2025)
- Uses datasets from: ProtectAI, Meta, deepset, xTRam1, and the Alpaca project
- All code, data, and results are openly released for full reproducibility

---

## 📧 Contact

For questions, issues, or collaboration inquiries, please open a GitHub issue or contact [krishnamanohar@usf.edu](mailto:krishnamanohar@usf.edu).
