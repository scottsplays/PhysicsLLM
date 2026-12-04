# Peer testing summary

PhysicsLLM was tested by two classmates, **Serey Roth** and **Tri Vo**. Each used the app, mainly Practice
problems, Learn a topic and the tutor, and gave written feedback. The original notes are in
`CMPE 259 Peer Review.docx`.

## Feedback

**Serey Roth**
- Make it easier to toggle between topics of study
- Explain questions and topics in simpler terms for users who aren't as familiar with the concepts
- Generate more practice problems outside of the workbook
- Fix problems that don't show the images that go with them
- Be able to go back to previous questions

**Tri Vo**
- Mostly good and easy to use
- Make the interface a little more intuitive

Suggestions also raised in conversation during testing: user accounts for an online (SaaS) version, and a
canvas or sketchpad for drawing work.

The standard questions (better or worse than a Google search? would you use it as a full product?) were not
asked directly. The feedback above covers what worked and what didn't.

## What changed as a result

| Feedback | Change | Status |
|---|---|---|
| Problems missing their images (Serey) | The workbook extractor missed graphs drawn with PDF lines and answer choices that are pictures. It now treats drawn graphs as figures and keeps picture choices with their question. 58 problem images were re-cropped; for example, "Which graph shows…" questions now show all five graphs. | Fixed |
| Toggle between topics (Serey) | Each card in "Your topic levels" now has **Practice** (a problem on that topic at your level) and **Lesson** buttons, on Practice problems and on My progress. | Fixed |
| Simpler explanations (Serey) | Every lesson has a **Standard / In plain words** switch: a no-equations explanation with an everyday example. The Beginner teaching style is still available for the tutor. | Fixed |
| More practice problems beyond the workbook (Serey) | New **New problem** tab: the tutor writes an original problem on a chosen topic at the student's level (or a bit easier or harder). With no answer key, its steps are checked by a second, independent solution and flagged if the two disagree. | Fixed |
| Go back to previous questions (Serey) | New **My past problems** tab: every problem started, how it went, filters, and **Try again** from scratch. | Fixed |
| A more intuitive interface (Tri) | Topic cards now link straight to practice and lessons, the Practice tabs have shorter names, and past problems are one click away. A full redesign was not attempted this late. | Partly addressed |
| Accounts for an online version | Out of scope for a local course project: progress is saved in a local file, and accounts would need hosted storage and sign-in. | Future work |
| A drawing canvas | Not built. "Check my reasoning" already accepts a photo of handwritten work. | Future work |
