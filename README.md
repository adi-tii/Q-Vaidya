# Q-Vaidya# Q-VAIDYA
### Memory-Efficient Optimization of LLaMA-4 Scout for Clinical Decision Support

**Domain:** Generative AI · Large Language Models · Model Optimization · Multimodal AI · Healthcare AI

## 1. Project Overview

Q-VAIDYA is a research-oriented engineering project focused on optimizing LLaMA-4 Scout, a 109-billion-parameter Mixture-of-Experts (MoE) language model, for clinical question answering under constrained computational resources.

The project combines **FP8 weight quantization and Quantized Low-Rank Adaptation (QLoRA)** to reduce model memory requirements while retaining its medical reasoning performance. It also incorporates multimodal medical data preparation and benchmark-based evaluation to study the effects of model compression on clinical and visual question-answering tasks.

The central objective is to address the gap between the capabilities of large-scale AI models and the hardware resources available in resource-constrained environments.

## 2. Problem Statement

Large language models offer potential for clinical decision support, but their computational requirements make local deployment challenging.

The LLaMA-4 Scout model presents several engineering constraints:

- High memory requirements for loading and running a large Mixture-of-Experts model.
- Expensive full-parameter fine-tuning.
- The need to preserve model performance when reducing numerical precision.
- Additional complexity when processing both clinical text and diagnostic images.
- Data privacy considerations when deploying AI systems in healthcare environments.

Q-VAIDYA explores a model optimization pipeline that addresses these constraints through quantization, parameter-efficient fine-tuning and systematic evaluation.

## 3. Solution and System Architecture

The framework is organized into three major stages.

### Stage 1 — Multimodal Data Preparation

Medical datasets are consolidated into a consistent instruction-following format for model adaptation and evaluation.

Key operations include:
- Integrating clinical question-context-answer datasets.
- Preparing medical image-text pairs from the Awesome Medical Dataset.
- Applying LLaMA-4 chat templates and tokenization.
- Processing visual inputs through the vision encoder and projection pipeline.
- Implementing instruction masking so that training loss is calculated on assistant responses rather than user prompts.
- Preparing training and validation partitions.

**Datasets used:**
- Awesome Medical Dataset — 2,991 image-text samples.
- PubMedQA — 1,000 biomedical question-answer samples.
- MedQA-USMLE — 1,000 clinical multiple-choice questions.
- VQA-RAD-100 — 100 medical visual question-answering samples for evaluation.

### Stage 2 — FP8 Quantization and QLoRA Optimization

This is the core engineering component of Q-VAIDYA.

**FP8 Weight Quantization**

The model's weights are converted to an 8-bit floating-point representation (E4M3), reducing memory requirements while attempting to preserve numerical behaviour.

The implementation also describes outlier handling and dynamic conversion to BF16 during computation to maintain numerical stability.

**Quantized Low-Rank Adaptation (QLoRA)**

Instead of updating the entire pretrained model, the framework freezes the quantized backbone and introduces trainable low-rank adapter matrices into selected attention and feed-forward layers.

The reported configuration includes:
- LoRA rank: 64
- LoRA alpha: 128
- Trainable parameters: approximately 94 million
- Trainable parameter proportion: approximately 0.09%

**Memory-Efficient Training**

The training pipeline incorporates:
- Gradient accumulation.
- Activation/gradient checkpointing.
- Paged AdamW 8-bit optimization.
- Mixed-precision computation.
- Adapter checkpoint management.

These techniques reduce the additional memory required for training and model adaptation.

### Stage 3 — Benchmark Evaluation

The optimized model is evaluated against its BF16 baseline to understand the trade-off between memory efficiency and task performance.

Evaluation covers:
- Biomedical question answering.
- Medical examination-style reasoning.
- Visual question answering.
- Multimodal response quality.
- Memory footprint and model performance retention.

Metrics include accuracy, Macro F1, Matthews Correlation Coefficient (MCC), ROUGE, BERTScore, Expected Calibration Error (ECE) and Brier Score, as applicable to the evaluation task.

## 4. Experimental Results

The project report presents the following results:

### Medical reasoning benchmarks

| Benchmark | FP8-QLoRA result | BF16 baseline |
|---|---:|---:|
| PubMedQA accuracy | 72.80% | 73.00% |
| MedQA-USMLE accuracy | 71.10% | Not specified in the reported comparison |

Additional reported results:
- PubMedQA Macro F1: 0.5540
- PubMedQA MCC: 0.4978
- MedQA-USMLE Macro F1: 0.6815

### Memory efficiency

| Measurement | Reported value |
|---|---:|
| Original model footprint | 252 GB |
| FP8-QLoRA model footprint | 109 GB |
| Reported reduction | Approximately 50% |
| Trainable parameters | Approximately 94 million |
| Adapter checkpoint size | Approximately 180 MB |

### Multimodal evaluation

On VQA-RAD-100:

| Metric | BF16 | FP8-QLoRA |
|---|---:|---:|
| ROUGE-L | 0.3840 | 0.3801 |
| Exact Match | 34.00% | 27.00% |
| BERTScore F1 | 0.7028 | 0.6549 |

The visual question-answering results reveal greater sensitivity to quantization than the text-based benchmarks. This highlights the importance of evaluating compressed multimodal models across different task types rather than relying on a single accuracy metric.

## 5. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, CUDA |
| Foundation Models | LLaMA-4 Scout, Mixture-of-Experts |
| Model Optimization | FP8 Quantization, QLoRA, LoRA, BF16 |
| Model Development | Hugging Face Transformers, PEFT |
| Distributed Training | DeepSpeed, Accelerate |
| Memory Optimization | Gradient Checkpointing, AdamW 8-bit |
| Data Processing | Hugging Face Datasets, NumPy, Pandas, Pillow |
| Evaluation | scikit-learn, ROUGE, BERTScore |
| Monitoring & Visualization | TensorBoard, Matplotlib |

*Technologies are drawn from the project report; exact library versions and implementation dependencies should be confirmed against the source code.*

## 6. Engineering and Industry Relevance

Q-VAIDYA explores engineering problems that are relevant to the development and deployment of large-scale AI systems.

**Large Model Optimization:** Demonstrates the use of numerical precision reduction and parameter-efficient adaptation to reduce the resource requirements of large language models.

**Efficient Fine-Tuning:** Explores how pretrained models can be adapted to specialized domains without updating all their parameters.

**Multimodal AI Pipelines:** Involves integrating text and image inputs, managing different data representations and preparing multimodal training samples.

**Distributed Model Training:** Addresses the memory and computational demands associated with training large models using GPU-based infrastructure.

**Performance Engineering:** Evaluates the relationship between model compression, memory consumption and task-specific performance.

**Privacy-Aware Deployment:** Investigates local inference as an approach to maintaining control over sensitive healthcare data, subject to appropriate security and regulatory safeguards.

These concepts are applicable beyond healthcare, including enterprise AI, edge-oriented inference, domain-specific foundation models and resource-efficient generative AI systems.

## 7. Technical Learnings

The project provided practical exposure to:

- Mixture-of-Experts architectures and sparse expert routing.
- Transformer model components, including attention and feed-forward layers.
- Floating-point precision and its impact on model memory and numerical behaviour.
- Weight quantization and parameter-efficient fine-tuning.
- LoRA adapter integration into pretrained architectures.
- Multimodal data preprocessing and vision-language alignment.
- Memory management during large-model training.
- Distributed GPU training and checkpoint management.
- Benchmark design, baseline comparison and model evaluation.
- Analysing accuracy and efficiency trade-offs in compressed models.

## 8. Limitations and Future Work

The evaluation also identifies areas requiring further investigation:

- Improve visual reasoning performance through hybrid-precision strategies.
- Explore specialty-specific adapters for medical domains.
- Investigate retrieval-augmented generation for better evidence grounding.
- Explore federated learning for collaborative model improvement while preserving local data.
- Improve model explainability and confidence assessment.
- Conduct broader clinical validation before considering real-world healthcare use.

## 9. Project Scope and Responsible Use

Q-VAIDYA is an experimental model optimization and evaluation project. Its benchmark results do not establish clinical effectiveness, diagnostic safety or regulatory approval.

The report does not establish production deployment, integration with electronic health records or certification under healthcare privacy regulations. On-premises processing can support data control, but does not by itself guarantee regulatory compliance.

## 10. Project Information

**Institution:** KLE Technological University, Hubballi

**Department:** Computer Science and Engineering

**Project Type:** Academic Research / Mini Project

**Academic Year:** 2025–2026

---

*Q-VAIDYA explores how large-scale AI models can be adapted and optimized to make advanced model capabilities more computationally accessible without overlooking the performance trade-offs involved.*
