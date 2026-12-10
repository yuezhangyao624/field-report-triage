# Field report triage: a small prototype with an LLM API and embeddings

*Built in Dec.10 2026 by Yuezhang Yao, with help from an AI coding assistant. I ran every step myself and can walk through each one.*

## Why I built this

In my interview I was asked about hands-on experience with APIs and embeddings. I hadn't used them hands-on before, so I wanted to demonstrate them properly. I turned my answer to case-study Q1 (using AI to help with field reports) into a small working prototype.

**Question:** a team receives about 300 field reports a month in English and French. Can we tag each report by sector and flag reports whose figures don't match the monitoring system, safely and reliably?

## What it does

| Step | Method | Why |
|---|---|---|
| 1 | **Pseudonymise** names before any processing | No personal names reach a model or API |
| 2 | **Keyword rules** (English + French) | Cheap, transparent baseline |
| 3 | **Multilingual embeddings**, run locally (`paraphrase-multilingual-MiniLM-L12-v2`) | Semantic search across languages; tagging by similarity to labelled reports; no text leaves the computer |
| 4 | **LLM API** (DeepSeek, through the OpenAI-compatible API) returning JSON | Multi-label tagging and figure extraction in a fixed format. The same code works with OpenAI |
| 5 | **Fixed rule** for mismatches | A report is flagged when no extracted figure is within 10% of the monitoring system's value. The LLM never decides |
| 6–7 | **Error analysis**, then the same LLM with a short **codebook** of sector definitions | Find out why it fails, fix the cause, measure again |

## Results (40 synthetic reports: 20 English, 20 French)

F1 score for sector tagging (1.0 = perfect):

| | Keywords | Embeddings (kNN) | LLM | LLM + codebook* |
|---|---|---|---|---|
| English | 0.74 | 0.69 | 0.93 | 1.00 |
| French | 0.81 | 0.76 | 0.96 | 1.00 |
| Reports with at least one tag wrong or missing | 17 / 40 | 21 / 40 | 5 / 40 | 0 / 40 |

\*Optimistic: I wrote the codebook after seeing the LLM's errors and tested it on the same 40 reports. A fair test needs new reports.

**Mismatch check:** found all 7 real mismatches, with no false alarms. Near-misses within 10% (700 vs 650, 890 vs 980) were correctly not flagged.

## What I learned building this

Before this project I had never called an API myself. Building it taught me:

- **How an API call works.** The code sends a request with the model name and a message, and gets a response back. DeepSeek uses the same format as OpenAI, so the same code works for both: only the web address, the key and the model name change.
- **How to keep the API key safe.** The key lives in an environment variable on my computer. It is never written in the code, and `.gitignore` stops private files from being uploaded.
- **Not to trust model output blindly.** I ask for JSON in a fixed format, then check it in code: only the five allowed sector names are kept, and figures must be numbers. A fixed rule, not the model, decides what gets flagged.
- **Caching and repeatability.** Each answer is saved the first time, so re-running the notebook costs nothing and gives the same results. Temperature is set to 0 to keep answers as stable as possible.
- **What embeddings are.** An embedding model turns each report into 384 numbers. Reports with similar meaning get similar numbers, even across English and French, and cosine similarity measures how close they are. The model is open-source and runs on my own laptop, which matters for data protection.
- **Troubleshooting.** The embedding model wouldn't download automatically from my network, so I downloaded the files directly and loaded the model from a local folder.
- **How to evaluate fairly.** Precision, recall and F1 by sector and by language; leave-one-out so a report never sees its own label; and not trusting a score when the prompt was written after seeing the errors on the same data.

## What the results show

- **The LLM tagged best.** Every tag it gave was correct; all five errors were missing tags.
- **Those errors came from unclear definitions, not from the model.** All five sat between two sectors: cash transfers for "basic needs", nutrition screening, and psychosocial support for families of missing persons. The first prompt only listed sector names. With a short codebook there were no errors left, which shows that agreeing on definitions with programme colleagues matters as much as choosing a model.
- **Embeddings worked for search, not for classification here.** An English query about drinking water returned five water-related reports, and the top three were in French. As a classifier with only 40 labelled examples, they scored below simple keywords, partly because the reports share very similar sentence structures.
- **Keywords are transparent but brittle.** "House" matches "households" and "tent" matches "detention", which created false shelter tags; the list also missed cash and vouchers.
- **Extraction by the LLM plus a fixed rule worked well.** On reports saying "no deliveries were possible", the model returned no figure instead of inventing one, and it read the French "Douze" as 12.

## Data protection

- All data is synthetic; places are "District A–F" and people are fictional.
- Names are replaced with codes **before** any processing.
- Embeddings run **locally**. Only synthetic, pseudonymised text was sent to the LLM API. With real data, only an organisation-approved deployment that does not retain or train on the data, or an on-premise model, would be used.
- The API key is read from an environment variable and is never stored in the code.

## Limitations

- 40 short reports is a very small test set, and synthetic reports are cleaner than real ones. These results are not evidence of real-world performance.
- The codebook was written after seeing the errors (see above).
- The embedding classifier uses leave-one-out on the same 40 reports; real use needs a larger labelled set.

## What I would do with real data

1. Agree the sector definitions (codebook) with programme teams first.
2. Test on a larger set of new, hand-tagged reports that were not used to write the prompt, separately for each sector and language.
3. Keep a person in the loop: review every flag and a monthly random sample of tags.
4. Re-test whenever the prompt, model or report template changes.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export DEEPSEEK_API_KEY="your-key"   # or OPENAI_API_KEY; never commit this
jupyter notebook demo.ipynb
```

The embedding model is loaded from `models/mini` (download the files of `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` there), or pass the model name to `t.embed()` to download it automatically. LLM answers are cached in `results/`, so the notebook re-runs without calling the API.

**Files:** `data/` (synthetic reports, labels, monitoring table, name registry) · `triage.py` (all functions) · `demo.ipynb` (step-by-step run with outputs) · `results/` (cached LLM answers and scores)