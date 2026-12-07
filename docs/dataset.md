# Dataset card

The **original smoke corpus** contains 40 English instruction–answer pairs across Python Q&A, concepts, debugging, errors, tutorials, code generation and algorithms. The examples were written for this project and carry the repository's MIT license. Each example has a manually assigned task family. Six CPU smoke updates consume a subset of the training split.

The **expanded corpus** adds public API documentation from the Python 3.12.8 standard library. The preparation command downloads the release archive, validates its SHA-256 digest and parses its syntax trees without importing its modules. It selects docstrings of public functions, methods, classes and modules, then formats them as questions about the documented symbol. These examples mostly teach API reference knowledge. They do not provide a balanced collection of realistic debugging conversations. A reviewer should audit the intended specialization before a longer run.

| Collection | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Original | 32 | 4 | 4 | 40 |
| Expanded | 2,101 | 258 | 181 | 2,540 |

**Preprocessing.** Strip surrounding whitespace, require a prompt, answer, family and license, and parse fenced Python. Reject exact normalized copies and samples whose prompt or answer shares at least 75% Jaccard similarity across three-word shingles with an accepted example. Tokenize with the pinned Qwen chat template. Drop over-length samples rather than silently discarding part of an answer. The training collator masks system and user tokens.

**Splitting.** Shuffle task families deterministically with seed 42. Allocate whole families toward an 80/10/10 target. Public documentation uses the top-level package as its family. Large families change the final percentages. Similarity filtering cannot rule out semantically equivalent paraphrases or overlap with pretraining.

**Evaluation.** Four independently authored function tasks have three test cases each. They are stored outside both training collections. Optional sanitized MBPP evaluation uses only its test split at revision 4bb6404fdc6cacfda99d4ac4205087b89d32030c. MBPP is distributed under CC BY 4.0 by the benchmark authors. The bundled results use the four project tasks only.

**Licensing and attribution.** Every expanded row identifies its originating source file. CPython carries the PSF license and additional notices for incorporated components. The repository includes the release license and extracts of source notices. Refer to the original file for its complete terms.

- [CPython 3.12.8 source release](https://www.python.org/ftp/python/3.12.8/Python-3.12.8.tgz)
- [CPython release license](../datasets/CPython-LICENSE.txt)
- [Source notices](../datasets/CPython-NOTICES.txt)
- [MBPP dataset card](https://huggingface.co/datasets/google-research-datasets/mbpp)
