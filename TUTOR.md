# Physics Tutor (CMPE 259 virtual assistant)

An adaptive, step-by-step tutor for AP Physics C and calculus-based introductory physics (mechanics and
E&M). It breaks a problem into small reasoning steps, checks each answer with math (SymPy, unit
conversion, numeric tolerance) before falling back to an AI grader, names the kind of mistake, and keeps
the answer hidden until the student has earned it. A research section compares hosted and local LLMs
with and without textbook retrieval, and keeps the from-scratch Transformer (PhysicsSLM) experiments.

## Setup (Windows, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.venv\Scripts\python.exe -m streamlit run tutor_app.py
```

- **Keys** go in `.env` (never committed): `OPENAI_API_KEY`, `GEMINI_API_KEY`, `CLAUDE_API_KEY` (or
  `ANTHROPIC_API_KEY`), and `HF_TOKEN` for Llama. `python check_models.py` sends each model one tiny
  request and prints OK or the error (never the key).
- **Without any key** the 13 hand-written practice problems, hints, answer checking, mistake diagnosis,
  diagrams, simulations, the calculator and all saved results still work.
- **Local models** (Qwen 2.5 1.5B, Llama 3.2 1B) need `pip install -r requirements-lab.txt` and a GPU.
- `python -m pytest tests` runs the tests (no network, models are faked).

## Using the app

**Learning** (the student experience). Each page has its own workflow and its own state: a problem started on
Practice problems stays there while you read a lesson, solve your own problem or take an exam, and is
restored when you come back (`session.py`). Progress and preferences are shared by all pages.

| Page | What it does |
|---|---|
| Home | Choose how to study; "Continue where you left off" for an unfinished problem. |
| Practice problems | The adaptive core. Recommended (weakest topic at your level), Choose (topic, difficulty, source), Describe what you need, **New problem** (the tutor writes an original problem on a topic at your level, or a bit easier or harder; its steps are checked by a second independent solution) and **My past problems** (every problem you started, how it went, filter by topic or "needs another try", and Try again from scratch). Topic level cards open Practice or the Lesson for that topic. One step at a time, progressive hints, retry with an explanation of what went wrong, a full worked solution and the next recommendation at the end. |
| Learn a topic | An interactive textbook chapter for each of the 10 topics (`topics.py`, written for this project): the big idea (Standard, or **In plain words** with an everyday example for students new to or rusty on a topic), why it matters, equations with every symbol defined, a worked example with its diagram, common misconceptions, OpenStax excerpts, videos, quick comprehension questions, and Practice this topic. "Explain it my way" asks the tutor for the topic in your teaching style. |
| Solve my problem | Type or photograph a problem; the tutor shows what it understood (problem, knowns, unknowns, concepts, missing or unclear information) for you to confirm or edit, then you choose Guide me, Worked solution (checked against a second independent solution) or Concepts only. |
| Exam practice | Topics, difficulty, source, number of questions and an optional timer; one question at a time with a question map and flags; no tutor until you submit; then score, performance by topic, explanations where a checked one exists, and "Work through it step by step" for misses. |
| Ask the tutor | Open conversation with follow-ups, grounded in retrieved OpenStax passages shown under each answer; equations rendered; "Practice this" turns the topic into a practice problem. Switching models keeps the conversation and each answer names the model that wrote it. Retrieval, k and temperature are under Advanced settings. |
| My progress | Problems solved, solved on your own vs with help, independent success rate, hints per problem, topic proficiency (only after 3+ problems), recurring mistakes (only with 3+ occurrences in 2+ problems), problems to review, and one clear next action (continue, or the recommended lesson). |

**On a problem:** a number (with a unit picker), multiple choice, a formula, or "Choices" to turn a number step
into multiple choice for one hint's worth of help. Check / Show a hint (3, gentle to strong; hints that would
state the answer are redacted) / Show this step (only after 3 hints or 3 tries). Empty or unreadable answers
are not counted as wrong tries. "Know the answer?" answers the original question at any time. The tutor panel
has Learning tools (get started, hint, explain this concept, explain the diagram, a similar worked example,
check my reasoning by text or photo), an Equations tab, a calculator and Reference material.

**Teaching styles are separate from the model** (`tutor_personas.py`). Any tutor can use any style: Direct
(default), Guided (Socratic), Beginner, Mathematical, Explain in familiar terms (your interests), Fictional
character tutor, Character study group, Tutor personality (each tutor's signature style: poetic, rigorous,
humorous…) and Custom. The style is added after the tutoring rules, which always win: physics, units and the
no-spoilers rules don't change. Save as my default stores it in `evaluation/preferences.json` (local).
Evaluations never use a style.

**The tutor model is optional.** GPT-5.4 mini is the default (Study settings: GPT-5.5, Claude Sonnet 5.5,
Gemini 3.1 Pro, Qwen, Llama). Qwen and Llama only chat: planning, grading and reading photos always use an
image-capable model, because the Model comparison experiment showed the small models cannot plan reliably.

## How answers are checked (checker.py)

| Answer | Checked by | Verified? |
|---|---|---|
| Number | value converted from the chosen unit, relative tolerance (usually 3%) | yes (numeric + units) |
| Choice | the answer key / plan answer | yes |
| Formula | exact match, then SymPy `simplify(a - b) == 0`, then standard relations (v = ωr, p = mv, ω = √(k/m)…) to accept alternative methods | yes (SymPy) |
| Words / anything SymPy can't decide | the AI grader | **no**: labeled "Graded by the AI model (not verified by math)" |

Wrong answers are classified by rules (no AI): **units** (right number for another unit, power of ten),
**algebra** (factor 2 or 4, √2, π, sign or power in a formula), **arithmetic** (close but outside
rounding, g = 10), **concept** (wrong choice, missing quantity, sign of a direction, or no common slip).
Each step shows how it was checked. AI-written steps for workbook problems are checked against the answer
key: if their numbers don't reach the key's answer the plan is redone once, and still-mismatched plans are
flagged "Steps may not match the key". Problems without a key are cross-checked by a second independent
solution and flagged when the two disagree. Known quantities whose numbers don't appear in the problem are
dropped, and symbolic problems are not given invented numbers.

## Evaluation (all results come from saved runs; see the Research lab pages)

| Script | What it measures | Results |
|---|---|---|
| `run_eval.py --set mcq/queries/safety` | Multiple-choice accuracy with and without retrieval (117 questions x configurations), 25 tutor queries (hand-scored success and grounding), 10 robustness and safety tests | `evaluation/summary_mcq.csv`, `results_queries.csv`, `results_safety.csv` |
| `study_eval.py` | Reading figures (text vs image vs description), holding back the answer under pressure, step-plan quality, finding the first mistake in a student's work | `evaluation/study_eval/*.csv` |
| `plan_compare.py` | Model comparison: 24 workbook problems, no answer key, each model plans steps; usable plans, accuracy (Wilson 95% CI), steps, step types, hint leaks, agreement, latency, output tokens, cost (from a price table you fill in) | `evaluation/plan_compare/summary.json`, `results.csv` |
| `diagnosis_eval.py` | The answer checker on 325 answers built from real steps with injected errors of known kinds, plus equivalent correct forms; limits shown with two-slip cases | `evaluation/diagnosis_eval/` |

Raw model replies are saved next to each result set (`raw/`, kept local when they quote workbook
questions). Every number in the app is read from these files; nothing is typed in by hand except the
human scores in `results_queries.csv` and `results_safety.csv`.

## Research lab (separate from the student pages)

Model comparison, Answer side by side, Tutor benchmark, Tutoring evaluation, Transformer lab (the
from-scratch Transformer in `mathematics.py`, `tensor.py`, `Transformer.py`, `dataloader.py`, unmodified),
PhysicsSLM playground and Teaching my Transformer. PhysicsSLM is a study model with a tiny vocabulary:
it continues text but cannot hold a conversation or solve problems, so it is never used for tutoring.

## Main files

| File | Role |
|---|---|
| `tutor_app.py` | Navigation and the chat, comparison and results pages |
| `home_page.py`, `study_page.py`, `learn_page.py`, `exam_page.py`, `progress_page.py` | Student pages |
| `session.py` | One problem session per learning page (saved and restored when you switch pages) |
| `topics.py` | The 10 Learn a topic lessons |
| `study_engine.py` | Problems, step plans, ratings, recommendations, logging, bookmarks |
| `checker.py` | Answer checking, SymPy equivalence, mistake diagnosis |
| `units.py`, `calc.py`, `diagrams.py`, `sims.py` | Units, calculator, diagrams, simulations |
| `rag.py` | OpenStax corpus chunking + BM25 retrieval |
| `llm_clients.py`, `llm_vision.py`, `local_models.py` | Hosted and local model access |
| `tutor.py`, `tutor_personas.py` | Tutor rules, retrieval pipeline, tutors and teaching styles |
| `PROMPTS.md` | Every prompt template, generated from the code by `make_prompts_doc.py` |
| `export_submission.py` | Builds the submission ZIP (code, public data, prompts, results, docs) |

## Data and licensing

- Textbook: OpenStax *University Physics* Vol. 1 and 2 (CC BY 4.0), `physics-mechanics-em-corpus.txt`.
- AP Physics C workbook questions (College Board / AAPT) are used locally only: the extracted questions,
  images, cached plans and per-question results are in `.gitignore` and left out of the submission ZIP.
  Only summaries and problem ids are published. The PDF text extraction loses some math (V₀ becomes "V o",
  x² becomes "x2"): such problems are shown as the printed page with letter-only choices until
  `python clean_workbook.py` (one image-capable model call per problem, about a dollar) re-reads every crop
  into clean LaTeX text, saved locally to `evaluation/apc/clean_text.json` and used automatically.
  `evaluation/apc/extract_apc.py` assigns a figure printed between two questions to the next question when
  it says "shown above" (13 problems gained their missing figure). It also treats graphs drawn with PDF
  lines (not embedded pictures) as figures and keeps answer choices that are graphs or diagrams with their
  question (58 more crops fixed after peer testing).
- Problems you type, photograph or have the tutor write are saved locally in `evaluation/my_problems.json`
  (gitignored) so they can be re-attempted.
- Practice problems, hints and placement quiz: written for this project (`study_builtin.py`).
- Use of AI: I used Claude (Anthropic) throughout this project as a coding and writing assistant: it wrote much of the application code, the evaluation scripts and test sets, and the first draft of this report and the README. I designed the project and its requirements, ran every experiment, scored the human-graded results, ran the peer tests, and reviewed, tested and edited all code and text. All reported numbers come from saved runs in `evaluation/`. The from-scratch Transformer files (`mathematics.py`, `tensor.py`, `Transformer.py`, `dataloader.py`) were written entirely by me.
