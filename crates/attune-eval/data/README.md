# attune eval question sets (`attune-eval/1`)

These files are fixed subsets of public benchmarks. They are compiled into attune, so an eval run never downloads anything and the question set cannot change. **Do not edit them.** A different set means a new eval version (`attune-eval/2`), because results across versions cannot be compared.

The rows were fetched once on 2026-12-02 from the Hugging Face datasets-server (`/rows`) at the revisions below. Each set was then sampled with Python `random.Random("20261202-<name>").sample(rows, n)`. The sample order is kept, so **Quick = the first N rows** of each file (50 / 25 / 25 / 25).

MMLU-Pro was first narrowed to 200 rows with `random.Random(20261202).sample(range(12032), 200)` and then shuffled the same way. GSM8K gold answers are the text after `####`, with commas removed. IFEval rows are drawn only from the 464 of 541 prompts whose instructions are all supported. `language:response_language` and `length_constraints:number_sentences` are excluded, because they need language detection or nltk sentence splitting. `null` kwargs are dropped.

| File | Source | Split | Revision | Licence | Rows (of) |
|---|---|---|---|---|---|
| `mmlu_pro.jsonl` | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | default/test | `b189ec765aa7` | MIT | 200 (12032) |
| `gsm8k.jsonl` | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | main/test | `740312add88f` | MIT | 100 (1319) |
| `math_500.jsonl` | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | default/test | `6e4ed1a2a79a` | MIT (derived from MATH by Hendrycks et al., MIT) | 100 (500) |
| `ifeval.jsonl` | [google/IFEval](https://huggingface.co/datasets/google/IFEval) | default/train | `966cd89545d6` | Apache-2.0 | 100 (541) |

## Original row indices (file order)

- `mmlu_pro`: 2624, 9365, 7199, 9326, 1854, 1518, 6283, 191, 6703, 4356, 10301, 7651, 11240, 10524, 8711, 4567, 12029, 6176, 7375, 7339, 4383, 6209, 9335, 9134, 4063, 6638, 2217, 4794, 6871, 7424, 10413, 11766, 1627, 10015, 2851, 1289, 2496, 7922, 9081, 11522, 2925, 10151, 1961, 6767, 4325, 11612, 9411, 1479, 10040, 8954, 7297, 11041, 9162, 102, 2859, 3197, 5127, 8780, 4298, 6970, 11021, 2475, 10695, 7760, 1096, 6876, 10948, 5802, 6862, 0, 1684, 6635, 5119, 6610, 6753, 6978, 5460, 11732, 10892, 5287, 10056, 10454, 8373, 7726, 1908, 404, 7417, 3402, 8989, 5086, 5089, 8326, 2173, 963, 10171, 5808, 9138, 2709, 2745, 5532, 7550, 6515, 8163, 7747, 3488, 7008, 3283, 11233, 11217, 6081, 9207, 4940, 684, 7034, 8831, 1093, 10622, 7769, 3733, 5713, 11963, 2298, 436, 3596, 4529, 3006, 4553, 1460, 8934, 765, 5043, 3226, 5397, 6858, 1172, 3877, 5597, 9886, 5376, 3298, 7695, 120, 2484, 3339, 484, 4486, 6994, 4398, 5468, 1226, 6175, 6634, 9994, 6983, 3870, 6268, 8510, 7636, 11974, 4400, 4647, 2547, 6480, 3201, 11403, 4918, 3314, 10014, 10531, 4749, 1084, 10409, 1729, 8295, 5754, 11790, 2594, 4192, 3677, 6455, 3753, 2922, 1279, 2671, 10982, 9849, 9503, 7244, 6446, 1812, 3760, 5142, 11989, 8692, 1779, 591, 8946, 572, 139, 11078

- `gsm8k`: 885, 491, 240, 604, 1297, 433, 140, 441, 163, 1081, 1035, 745, 673, 762, 1172, 1107, 285, 1291, 854, 1009, 23, 995, 1027, 516, 36, 1060, 290, 709, 135, 900, 317, 1023, 806, 170, 884, 271, 444, 320, 1275, 1102, 811, 236, 25, 274, 807, 997, 489, 239, 1016, 405, 412, 1111, 638, 132, 403, 347, 4, 1121, 862, 724, 19, 166, 755, 1103, 697, 470, 1136, 1115, 218, 437, 760, 690, 965, 1156, 168, 131, 190, 932, 1289, 1274, 387, 1134, 1097, 390, 1158, 1026, 10, 1177, 94, 1074, 95, 812, 509, 249, 480, 1017, 92, 139, 269, 996

- `math_500`: 373, 234, 423, 128, 116, 379, 407, 63, 475, 61, 279, 367, 139, 57, 415, 467, 337, 312, 18, 233, 94, 8, 270, 428, 197, 53, 269, 391, 161, 5, 488, 461, 152, 33, 2, 342, 24, 203, 261, 322, 490, 29, 316, 193, 113, 278, 262, 121, 12, 327, 217, 377, 191, 333, 437, 91, 330, 406, 224, 351, 220, 163, 226, 382, 44, 19, 435, 365, 15, 290, 190, 248, 255, 3, 43, 141, 414, 263, 496, 122, 332, 108, 413, 445, 338, 425, 166, 282, 240, 266, 146, 7, 344, 390, 372, 54, 105, 246, 52, 35

- `ifeval`: 227, 478, 164, 538, 118, 452, 405, 183, 288, 123, 99, 249, 42, 357, 119, 430, 496, 298, 166, 265, 534, 197, 91, 108, 100, 81, 48, 493, 171, 368, 178, 360, 526, 342, 376, 120, 536, 167, 185, 271, 223, 207, 259, 441, 146, 374, 4, 537, 199, 426, 137, 276, 29, 453, 500, 531, 429, 252, 292, 375, 220, 266, 366, 466, 392, 175, 64, 54, 226, 473, 523, 347, 172, 267, 103, 270, 222, 535, 501, 47, 471, 101, 301, 203, 315, 105, 381, 131, 204, 497, 66, 406, 420, 352, 174, 345, 102, 432, 391, 45
