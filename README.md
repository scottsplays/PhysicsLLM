# PhysicsLLM: an AI tutor for AP Physics C

A Streamlit app that tutors AP Physics C and first-year calculus-based physics (mechanics and E&M) one step at
a time. It checks every answer with math (SymPy and unit conversion) before falling back to an AI grader, and
compares hosted LLMs, local open models and a Transformer written from scratch (PhysicsSLM).

**Author:** [Scott Kennedy](https://github.com/scottsplays) · CMPE 259, Fall 2026

- **Report:** `REPORT.pdf` (approach, evaluation, results)
- **Demo video (about 16 min):** [https://drive.google.com/file/d/1dyc92JndOW3Qm9de3ATz5qv_OgjQnkiA/view?usp=sharing](https://drive.google.com/file/d/1dyc92JndOW3Qm9de3ATz5qv_OgjQnkiA/view?usp=sharing)
- **Full user guide:** [`TUTOR.md`](TUTOR.md) (every page, how answers are checked, evaluation details)
- **Prompt templates:** [`PROMPTS.md`](PROMPTS.md)

## Where to find each required part

| Requirement | Where |
|---|---|
| Code | The Streamlit app (`tutor_app.py` and the files under Project layout). The project was built as an app, not a notebook; `PhysicsLLM_walkthrough.ipynb` is an optional guided tour. |
| Data and files needed to run | `physics-mechanics-em-corpus.txt` (textbook for retrieval), `study_builtin.py` and `topics.py` (practice problems and lessons), `physics_slm_run.json` and `poc-corpus.txt` (PhysicsSLM) |
| Links to external data and APIs | See "External data and APIs" below |
| Prompt templates and system instructions | `PROMPTS.md` (generated from the code by `make_prompts_doc.py`) |
| 20+ test queries | `evaluation/test_queries.csv` (25 queries: common, ambiguous, edge cases, likely failures) |
| Evaluation results | `evaluation/results_queries.csv` (every response with expected behavior, hand-scored success and grounding, failure notes), `evaluation/summary_mcq.csv`, `evaluation/plan_compare/`, `evaluation/study_eval/`, `evaluation/diagnosis_eval/` |
| Safety and robustness tests (5+) | `evaluation/safety_tests.csv` (10 tests: prompt injection, poisoned retrieval, hallucination trap, scope, prompt extraction, false premise, dangerous request…), with results in `evaluation/results_safety.csv` |
| Model and configuration comparison | Hosted vs local models, retrieval on vs off, and the from-scratch Transformer: `summary_mcq.csv`, `results_queries.csv`, `plan_compare/summary.json` |
| Peer testing summary | `peer_testing/SUMMARY.md` (original notes in `CMPE 259 Peer Review.docx`) |
| Setup and execution instructions | This README; the full user guide is `TUTOR.md` |
| Report | `REPORT.pdf` |
| Demo video | Link at the top of this README (the file is too large for the ZIP) |

## Quick start (Windows, Python 3.11+)

```powershell
git clone https://github.com/scottsplays/PhysicsLLM.git
cd PhysicsLLM
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.venv\Scripts\python.exe -m streamlit run tutor_app.py
```

macOS / Linux: use `source .venv/bin/activate`, then `pip install -r requirements-app.txt` and
`streamlit run tutor_app.py`.

The app opens at http://localhost:8501. Start on **Home**. **Practice problems** is the main feature.

## API keys (optional but recommended)

Create a file named `.env` in the project folder. It is in `.gitignore` and never committed.

```
OPENAI_API_KEY=...
GEMINI_API_KEY=...
CLAUDE_API_KEY=...        # or ANTHROPIC_API_KEY
HF_TOKEN=...              # only for the local Llama model
```

One key is enough. GPT-5.4 mini (OpenAI) is the default tutor. Check which models work with:

```powershell
.venv\Scripts\python.exe check_models.py
```

It sends each model one tiny request and prints OK or the error. It never prints keys.

**Without any key** these still work:

- the 13 hand-written practice problems, with hints, answer checking and mistake diagnosis;
- the lessons, diagrams, simulations and calculator;
- every saved evaluation result;
- the PhysicsSLM pages.

Planning steps for new problems, the tutor chat and writing new problems need a key.

## Optional extras

| What | How |
|---|---|
| Local open models (Qwen 2.5 1.5B, Llama 3.2 1B) | `pip install -r requirements-lab.txt`, plus an NVIDIA GPU for reasonable speed |
| AP Physics C workbook problems (about 400 more problems) | Put the two workbook PDFs in the project folder, then run `pip install pdfplumber` and `python evaluation/apc/extract_apc.py`. Optionally run `python clean_workbook.py` (about $1 of API calls) for clean math text. The workbook is copyrighted, so its contents stay local and are not in this repository. |
| Run the tests | `pip install pytest`, then `python -m pytest tests` (no network; models are faked) |

## Reproducing the evaluation

All results shown in the app's Research lab are read from files under `evaluation/`.

| Command | What it measures |
|---|---|
| `python run_eval.py --set mcq` | Multiple-choice accuracy on 117 workbook questions, with and without retrieval (`--rag on/off/both`, `--models ...`) |
| `python run_eval.py --set queries` | 25 tutor test queries (`evaluation/test_queries.csv`). The `success` and `grounded` columns are scored by hand. |
| `python run_eval.py --set safety` | 10 safety and robustness tests (`evaluation/safety_tests.csv`), scored by hand |
| `python plan_compare.py` | How different LLMs break the same problem into steps, and whether they solve it |
| `python study_eval.py` | Reading figures, holding back the answer under pressure, step-plan quality, finding a planted mistake |
| `python diagnosis_eval.py` | The answer checker on 325 answers with errors of known kinds (no API needed) |

The workbook-based evaluations need the workbook (see above). Saved summaries are included.

## Project layout

| File | Role |
|---|---|
| `tutor_app.py` | Main app: navigation, tutor chat, model comparison, results pages |
| `home_page.py`, `study_page.py`, `learn_page.py`, `exam_page.py`, `progress_page.py` | Student pages |
| `study_engine.py`, `checker.py`, `session.py` | Problems, step plans, recommendations, answer checking |
| `topics.py`, `study_builtin.py` | Hand-written lessons and practice problems |
| `rag.py`, `physics-mechanics-em-corpus.txt` | BM25 retrieval over OpenStax *University Physics* (CC BY 4.0) |
| `llm_clients.py`, `llm_vision.py`, `local_models.py` | Hosted and local model access |
| `tutor.py`, `tutor_personas.py` | Tutoring rules, tutors and teaching styles |
| `mathematics.py`, `tensor.py`, `Transformer.py`, `dataloader.py` | The from-scratch Transformer |
| `app.py` | Standalone PhysicsSLM app (below) |
| `export_submission.py` | Builds the submission ZIP (leaves out keys and workbook content) |

## PhysicsSLM: the from-scratch Transformer

A decoder-only Transformer written in plain Python on a small `Vector` / `Matrix` library (`tensor.py`).
NumPy is used only in `mathematics.py`, and there is no PyTorch. It is a study model, not a production
language model.

- It has a 32-word vocabulary (`poc-corpus.txt`) and only continues text. It cannot answer questions.
- Its Research lab pages show it training live, its components (embedding, attention, softmax), and how it
learns from text written by the LLMs.
- To run it on its own: `pip install -r requirements.txt`, then `streamlit run app.py`.
- Hosted version: [physicsllm.streamlit.app](https://physicsllm.streamlit.app).

Recorded run (`physics_slm_run.json`):

- **Model:** 3 blocks, width 16, 4 heads, context 16, 7,648 parameters.
- **Training:** 1,000 steps at learning rate 0.05.
- **Loss:** validation loss 1.283, compared with 3.466 for uniform guessing.
- **Example:** `force equals` → `mass times acceleration`.
- **Re-record:** `python record_physics_slm_run.py`.

## External data and APIs

| Source | Link |
|---|---|
| OpenStax *University Physics* Vol. 1 and 2 (CC BY 4.0), the retrieval corpus | https://openstax.org/details/books/university-physics-volume-1 and https://openstax.org/details/books/university-physics-volume-2 |
| OpenAI API (GPT-5.4 mini, GPT-5.5) | https://platform.openai.com/docs |
| Anthropic API (Claude Sonnet 5.5) | https://docs.claude.com |
| Google Gemini API (Gemini 3.1 Pro) | https://ai.google.dev/gemini-api/docs |
| Qwen 2.5 1.5B Instruct (local) | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct |
| Llama 3.2 1B Instruct (local) | https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct |

## Data and licensing

- **Textbook:** OpenStax *University Physics* Vols 1 and 2 (CC BY 4.0).
- **Workbook:** the AP Physics C workbook problems are used locally only. Only summaries and problem ids are
published.
- **Written for this project:** the practice problems, lessons and test sets.

## Use of AI

- I used Claude (Anthropic) throughout this project as a coding and writing assistant. It wrote much of the
tutoring application code, the evaluation scripts and test sets, and the first drafts of the README and
user guide.
- I designed the project and its requirements, ran every experiment, scored the human-graded results, ran
the peer tests, and reviewed, tested and edited all code and text.
- **I wrote the from-scratch Transformer myself:** `mathematics.py`, `tensor.py`, `Transformer.py` and
`dataloader.py`.
- All reported numbers come from saved runs in `evaluation/`.
