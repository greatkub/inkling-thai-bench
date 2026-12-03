# Inkling 2 Mini on ThaiOCRBench

**Paused with 2,619 responses saved and 189 images remaining.** [Task counts, outstanding IDs and resume instructions](checkpoint-2619.md)

The 26-item smoke test passed. Two different control images produced the two expected codes under the same prompt. All 26 upstream reference scores reproduced within 1e-8. The table covers two examples per task and serves as a pipeline check. Full-run scores are pending.

| Task | Smoke items | Mean score |
|---|---:|---:|
| Chart parsing | 2 | 92.81% |
| Cognition VQA | 2 | 99.00% |
| Diagram VQA | 2 | 35.71% |
| Document classification | 2 | 100.00% |
| Document parsing | 2 | 34.73% |
| Fine-grained text recognition | 2 | 69.51% |
| Full-page OCR | 2 | 89.95% |
| Handwritten content extraction | 2 | 26.12% |
| Infographics | 2 | 98.53% |
| Key information extraction | 2 | 77.78% |
| Key information mapping | 2 | 50.00% |
| Table parsing | 2 | 85.12% |
| Text recognition | 2 | 45.41% |

[Smoke scores, IDs and controls](smoke.json) · [Reproduction instructions](../../README.md#thaiocrbench-image-understanding)
