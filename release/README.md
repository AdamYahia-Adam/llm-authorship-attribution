# Released data

**`paraphrased_test_set.csv`**: the 967 paraphrased test texts (Section 3.4 of the paper).
Columns: `text` (paraphrase), `label` (original generator, kept as the target), `domain`,
`doc_id` (M4 document the original text came from), `source`, and the three quality-filter
scores `similarity`, `word_overlap` and `len_ratio`. Paraphrases were generated with
Qwen2.5-7B-Instruct (4-bit, MLX-LM) from seed-13 in-distribution test texts; see
`scripts/make_paraphrases.py` and `scripts/check_paraphrases.py`.

**`splits.csv.gz`**: document-level split definitions. One row per M4 document id, with the
seed (13, 42, 2027) and split (`train`, `validation`, `test`); `unseen_domain` rows (arXiv and
PeerRead) are the same for every seed. Recreate the texts by running `scripts/prepare_m4.py` on
the original M4 release and joining on `doc_id`.

Both files derive from M4 (Wang et al., EACL 2024) and are released for research use under the
same terms as M4.
