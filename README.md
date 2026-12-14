# Which prompt works for Kazakh? Task-adaptive prompting for a low-resource language

**Uldana Kanibek** · M.S. Computer Engineering thesis, Dongseo University (2026) · [한국어 요약](README.ko.md)

LLM products usually ship one prompt template for every language. I tested whether that works for Kazakh, a low-resource language, by running **OpenAI GPT-4o models on 9 tasks with up to 7 prompting strategies** (about 5,000 Kazakh test items, 16,500+ scored predictions).

**Answer: no single strategy wins.** The same trick that lifts math accuracy from 37% to 94% drops question-answering accuracy from 67% to 9%.

![Best vs. worst prompting strategy per task](figures/strategy_spread.png)

## Key findings

1. **Choose the strategy per task.** On Kazakh math (NIS Math), translating to English and reasoning step by step raised accuracy from **37% → 94%**. On Kazakh extractive QA (KazQAD), the same translation step collapsed accuracy to **9%**, because the answer must be copied from the original Kazakh text.
2. **The English–Kazakh gap depends on task difficulty.** On identical questions, classification loses only 1.6–2.0 pp in Kazakh, while commonsense reasoning loses 14.6 pp and reading QA 12.1 pp F1.
3. **A free, small improvement.** English instructions with Kazakh input (cross-lingual) scored best on 6 of 9 tasks, at no extra cost, though usually by only 0.2–2 pp.

![English vs. Kazakh on the same questions](figures/en_vs_kz_gap.png)

## Recommended strategy by task type

| Task type | Use | Avoid |
| --- | --- | --- |
| Classification (sentiment, topic) | Cross-lingual prompt (English instruction, Kazakh input) | Translating input to English |
| Extractive QA / reading | Cross-lingual or native prompt | Translate-to-English (answer spans break) |
| Math / multi-step reasoning | Translation-Based Chain-of-Thought | Direct answer without reasoning |
| Commonsense / causal reasoning | Translate-to-English or cross-lingual | Chain-of-Thought written in Kazakh |
| Spelling / surface edits | Few-shot examples | Long reasoning prompts |

## Method

- **Models:** OpenAI API, temperature 0. GPT-4o for the translated benchmarks and KazQAD; GPT-4o-mini for Belebele, kkCOPA, NIS Math, kkWikiSpell and FLORES. Strategies are compared within each dataset, on the same model.
- **Data:** 4 English benchmarks machine-translated to Kazakh (IMDB, AG News, CommonsenseQA, SQuAD) and 5 native Kazakh datasets (Belebele, kkCOPA, NIS Math, KazQAD, kkWikiSpell). FLORES-101 translation was also run (BLEU in notebook 10).
- **Strategies:** En-Basic (English baseline), Native-Basic, Cross-lingual, Translate-En, Chain-of-Thought, Translation-Based CoT, Few-shot.
- **Metrics:** accuracy, macro F1, Exact Match / token F1 (SQuAD), relaxed answer match (KazQAD), BLEU (FLORES).

All scores: [`results/summary.csv`](results/summary.csv). Model outputs per example: [`results/predictions/`](results/predictions/).

## Limitations

- 100–1,000 examples per task; small differences (under ~3 pp) are within noise.
- Translated benchmarks inherit machine-translation errors; native Kazakh datasets were added to check this.
- Only OpenAI models (GPT-4o, GPT-4o-mini); results may differ for other LLMs.

## Repository

```
notebooks/   00–10: one notebook per dataset (prompting, API calls, evaluation)
results/     summary.csv + per-example predictions
figures/     charts used in this README
scripts/     make_figures.py rebuilds the charts from summary.csv
```

Run: `pip install -r requirements.txt`, set `OPENAI_API_KEY` as an environment variable, then open a notebook. Rebuild charts: `python scripts/make_figures.py`.

Datasets belong to their original authors; see each notebook for the source.
