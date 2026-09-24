# AIME 2026 evaluation data

`test.jsonl` contains all 30 problems in the MathArena AIME 2026 benchmark:
IDs 1–15 are AIME I problems 1–15; IDs 16–30 are AIME II problems 1–15.
It is an evaluation set, although the source Hugging Face split is named `train`.

## Source and reproducibility

- Original competition: American Invitational Mathematics Examination 2026,
  Mathematical Association of America (MAA).
- Dataset preparation: [MathArena](https://matharena.ai/),
  [MathArena/aime_2026](https://huggingface.co/datasets/MathArena/aime_2026).
- Pinned revision: `d2de22f3c656b4f56cf8981212186377d1e23bc3`.
- Source file: [`data/train-00000-of-00001.parquet`](https://huggingface.co/datasets/MathArena/aime_2026/resolve/d2de22f3c656b4f56cf8981212186377d1e23bc3/data/train-00000-of-00001.parquet).
- Retrieved: 2026-09-11.
- Source SHA-256: `d91db799651b4cc1f0734f52792a695c9cc60dac342524b3d8e5b2ff31c3e957`.
- Local JSONL SHA-256: `de3e17455a11f7bc3475519d32643515902972835b537ae36f1a5cd64d9ea60f`.

Conversion only renames `problem_idx` to `id` and serializes rows as UTF-8 JSONL
with fields `id`, `problem`, `answer`. Problem text, integer answers and row order
are unchanged. All 30 problem texts and answers were also compared with
[`math-ai/aime26`](https://huggingface.co/datasets/math-ai/aime26/tree/79037aebdb6580008fb960d17cb21fd3099083e3)
revision `79037aebdb6580008fb960d17cb21fd3099083e3` and match exactly. This checks
agreement between the releases, not an independent mathematical proof of each answer.
Evaluation manifests additionally hash the local JSONL at run time.

## Version and transcription notes

Use the problems and answers from this snapshot together. The source maintainer
explains [US/International differences](https://huggingface.co/datasets/MathArena/aime_2026/discussions/2):
AIME II #1 (local ID 16) uses first term 4 and answer 178; AIME II #10 (local ID 25)
uses sides 200 and 225 and answer 850. Answer keys for another variant can differ.

This is the unmodified MathArena text benchmark, including upstream transcription
issues. In particular, AIME I #10 has a questionable perpendicular-segment expression;
AIME I #13 mixes the summation variables `m` and `n` and excludes `r=0` in its opening
sentence despite using `S_0` later. The source also retains text/Asymptote diagram
representations (IDs 15 and 17). These are passed as text to the existing math prompt;
no image rendering is required. A future corrected dataset must be identified as a
different version and evaluated consistently for every baseline and checkpoint.

## License and attribution

The [pinned source dataset card](https://huggingface.co/datasets/MathArena/aime_2026/blob/d2de22f3c656b4f56cf8981212186377d1e23bc3/README.md)
licenses the dataset under [Creative Commons Attribution-NonCommercial-ShareAlike
4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en).
The data in this directory retains that license, including attribution,
noncommercial use and ShareAlike terms; the repository's code license does not
replace it. The format conversion above is the only local adaptation.

MathArena's requested citation:

```bibtex
@article{dekoninck2026matharena,
  title={Beyond Benchmarks: MathArena as an Evaluation Platform for Mathematics with LLMs},
  author={Jasper Dekoninck and Nikola Jovanović and Tim Gehrunger and Kári Rögnvaldsson and Ivo Petrov and Chenhao Sun and Martin Vechev},
  year={2026},
  eprint={2605.00674},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2605.00674}
}
```
