# Third-Party Data Notices — FITQ Default Corpora (v4)

The FITQ v4 7-domain corpora (`default_calib.jsonl.gz`, `default_eval.jsonl.gz`, and
`self_calib_seeds.jsonl.gz`, described by `default_corpora_manifest.json`) consist primarily of
**third-party permissively licensed open datasets**, plus 70 original Morrowmake safety/boundary
pairs (`Apache-2.0`). Third-party datasets remain governed by their original upstream licenses
listed below.

## Modifications Notice

All records were subsampled from the verified permissive upstream datasets below, filtered to
an explicit SPDX whitelist (`Apache-2.0`, `MIT`, `MIT-0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`,
`CC0-1.0`, `Unlicense`, `Public Domain`, `CC-BY-4.0`, `CC-BY-3.0`, `ODC-BY-1.0`), strictly
deduplicated across all three partitions and legacy `default_eval_v2` (zero exact or 150-char
shingle overlaps), screened against 7 public benchmarks (`HumanEval`, `MBPP`, `LiveCodeBench`,
`SWE-bench Verified`, `Multi-SWE-bench`, `BFCL`, `GSM8K-test`; zero 80-char overlaps + dual SWE
repo blocklists), and normalized into native OpenAI `tools`/`tool_calls`/`role:"tool"` JSONL.

## Required Attribution Notices

- **FineWeb-2 and FineWeb-Edu (ODC-BY 1.0):** Contains information from
  [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and
  [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), made
  available under [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) and subject to the
  [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use).
- **CC BY 4.0 Datasets:** Contains subsampled and normalized records from NVIDIA Nemotron,
  HelpSteer3, When2Call, OpenScience, Nebius SWE-rebench-V2, Argilla APIGen, AI4Bharat Sangraha,
  and Common Pile CC-BY subsets, licensed under
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Complete Source Dataset Provenance (All 3 Partitions Combined)

| Upstream Source | Domains | Verified SPDX License(s) | Records | URL |
|---|---|---|---:|---|
| `AI-MO/NuminaMath-CoT` | stem | Apache-2.0 | 472 | https://huggingface.co/datasets/AI-MO/NuminaMath-CoT |
| `AdaMLLab/smolkalam-arabic-conversational-sft` | multilingual | Apache-2.0 | 110 | https://huggingface.co/datasets/AdaMLLab/smolkalam-arabic-conversational-sft |
| `Agent-Ark/Toucan-1.5M` | agentic | Apache-2.0 | 476 | https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M |
| `CohereLabs/aya_collection_language_split` | multilingual | Apache-2.0 | 7 | https://huggingface.co/datasets/CohereLabs/aya_collection_language_split |
| `CohereLabs/aya_dataset` | multilingual | Apache-2.0 | 32 | https://huggingface.co/datasets/CohereLabs/aya_dataset |
| `HuggingFaceFW/fineweb-2` | multilingual | ODC-BY-1.0 | 306 | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |
| `HuggingFaceFW/fineweb-edu` | chat, long_context | ODC-BY-1.0 | 146 | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu |
| `HuggingFaceTB/smoltalk` | agentic, chat | Apache-2.0 | 1189 | https://huggingface.co/datasets/HuggingFaceTB/smoltalk |
| `Lego-X/LegoFlow-SWE` | agentic | Apache-2.0 | 109 | https://huggingface.co/datasets/Lego-X/LegoFlow-SWE |
| `LipengCS/Table-GPT` | structured | MIT | 179 | https://huggingface.co/datasets/LipengCS/Table-GPT |
| `NousResearch/hermes-function-calling-v1` | agentic, structured | Apache-2.0 | 838 | https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 |
| `ai4bharat/sangraha` | multilingual | CC-BY-4.0 | 11 | https://huggingface.co/datasets/ai4bharat/sangraha |
| `allenai/IF_multi_constraints_upto5` | chat | ODC-BY-1.0 | 25 | https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5 |
| `argilla/apigen-function-calling` | agentic | CC-BY-4.0 | 166 | https://huggingface.co/datasets/argilla/apigen-function-calling |
| `bigcode/the-stack-smol-xl` | code, long_context, structured | Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, MIT, Unlicense | 390 | https://huggingface.co/datasets/bigcode/the-stack-smol-xl |
| `cassanof/CodeEditSearch` | code | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, ISC, MIT, Unlicense | 1162 | https://huggingface.co/datasets/cassanof/CodeEditSearch |
| `common-pile/arxiv_papers_filtered` | long_context | CC-BY-3.0, CC-BY-4.0, Public Domain | 67 | https://huggingface.co/datasets/common-pile/arxiv_papers_filtered |
| `common-pile/caselaw_access_project` | chat | Public Domain | 54 | https://huggingface.co/datasets/common-pile/caselaw_access_project |
| `common-pile/peS2o_filtered` | long_context | CC-BY-4.0 | 41 | https://huggingface.co/datasets/common-pile/peS2o_filtered |
| `common-pile/project_gutenberg_filtered` | chat | Public Domain | 33 | https://huggingface.co/datasets/common-pile/project_gutenberg_filtered |
| `common-pile/pubmed_filtered` | chat, long_context | CC-BY-4.0, CC0-1.0 | 110 | https://huggingface.co/datasets/common-pile/pubmed_filtered |
| `common-pile/stackv2_edu_filtered` | long_context | Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC0-1.0, MIT, Unlicense | 124 | https://huggingface.co/datasets/common-pile/stackv2_edu_filtered |
| `deepmind/narrativeqa` | long_context | Apache-2.0 | 57 | https://huggingface.co/datasets/deepmind/narrativeqa |
| `gretelai/synthetic_text_to_sql` | structured | Apache-2.0 | 350 | https://huggingface.co/datasets/gretelai/synthetic_text_to_sql |
| `m-a-p/CodeFeedback-Filtered-Instruction` | code | Apache-2.0 | 470 | https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction |
| `morrowmake/original-safety-boundary-v4` | chat | Apache-2.0 | 70 | Original Morrowmake (`Apache-2.0`) |
| `nebius/SWE-rebench-V2` | agentic | CC-BY-4.0 | 75 | https://huggingface.co/datasets/nebius/SWE-rebench-V2 |
| `nvidia/HelpSteer3` | chat, code, multilingual | CC-BY-4.0 | 1372 | https://huggingface.co/datasets/nvidia/HelpSteer3 |
| `nvidia/Nemotron-Agentic-v1` | agentic | CC-BY-4.0 | 18 | https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1 |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | agentic, stem | CC-BY-4.0 | 290 | https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1 |
| `nvidia/Nemotron-SFT-Agentic-v2` | agentic | CC-BY-4.0 | 228 | https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2 |
| `nvidia/Nemotron-SFT-Multilingual-v2` | multilingual | CC-BY-4.0 | 4 | https://huggingface.co/datasets/nvidia/Nemotron-SFT-Multilingual-v2 |
| `nvidia/Nemotron-SFT-SWE-v3.5` | agentic | CC-BY-4.0 | 1 | https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v3.5 |
| `nvidia/Nemotron-Terminal-Corpus` | agentic | CC-BY-4.0 | 1 | https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus |
| `nvidia/OpenScience` | stem | CC-BY-4.0 | 523 | https://huggingface.co/datasets/nvidia/OpenScience |
| `nvidia/When2Call` | agentic | CC-BY-4.0 | 279 | https://huggingface.co/datasets/nvidia/When2Call |
| `open-r1/OpenR1-Math-220k` | stem | Apache-2.0 | 349 | https://huggingface.co/datasets/open-r1/OpenR1-Math-220k |
| `open-thoughts/OpenThoughts-114k` | stem | Apache-2.0 | 29 | https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k |
| `tahaio/arabicpoetry` | multilingual | MIT | 6 | https://huggingface.co/datasets/tahaio/arabicpoetry |
