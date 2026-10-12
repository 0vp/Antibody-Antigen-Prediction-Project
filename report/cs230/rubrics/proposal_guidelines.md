# CS230 Project Proposal Guidelines

Source: CS230 Ed post (source of truth; course website is outdated).

**Due:** Tuesday, October 13th, 11:59 PM PT

## Deliverables

- Project proposal submission on Gradescope
- Project topic form (one per team): https://forms.gle/pVeqLHeBuEkAB7e67
- Template: `proposal_template.zip` (from Ed)
- Past projects: http://cs230.stanford.edu/past-projects/

**LLM note:** Simply prompting LLMs without additional training does not qualify. Projects must involve substantive deep learning training work aligned with course concepts.

## Feasibility

- Can it be done by end of quarter by at most 3 people? (Scope scales with team size.)
- How hard is it to obtain/clean the data? If too time-intensive relative to modeling/experiments, use a pre-existing dataset or adjust the idea.
- Can you leverage pre-trained models (PyTorch, HuggingFace, etc.)?

## Novelty / Creativity

**Not novel:**
- Only fine-tuning a pre-trained model on a different dataset
- Only hyperparameter tuning a pre-trained model
- Only re-creating a published paper's results (or checking them on a different dataset)

**Novel (flavors, can be combined):**
- **Application:** apply an existing model to a new task (not just transfer learning). Full "Novelty" credit, but need more than trivial transfer learning for full "Methods" credit.
- **Algorithm/method:** new model or training procedure, justified (architecture tweaks, different pre-training tasks, non-trivial post-processing, new loss function, etc.)
- **Theory:** new ML/DL theory with proof.

The "not novel" items can serve as **baselines** to compare against.

## Category (list below the title)

Computer Vision · Natural Language Processing · Generative Modeling · Speech Recognition · Reinforcement Learning · Others (specify)

## Required Content

1. What problem are you investigating? Why is it interesting?
2. What are the challenges?
3. What dataset? How will you collect it?
4. How will you preprocess the data? (optional if not relevant)
5. What method/algorithm? Existing implementations — will you use them, and how will you improve/modify them?
6. What reading provides context/background? Relevant papers?
7. How will you evaluate? Qualitative (plots/figures) and quantitative (metrics, statistical tests).

Optional but valuable: a pointer to one relevant dataset and one example of prior research.

## Format

- PDF
- Title, project category, full names and SUNet IDs of all team members
- 300–500 word description
- At most 2 pages excluding references

Joint projects with another class require approval from both instructors (discuss at project office hours).

## Grading

Mainly to lock in a topic and get early TA feedback. Following the instructions with a reasonable, thought-out plan should do well.

## Project TAs

| TA | Email | Interests |
|---|---|---|
| Bassem Akoush | bakoush@stanford.edu | LLM, ML systems, Evaluation, DRL, MMLM, Agents |
| Hengyuan Hu | hengyuan@stanford.edu | RL, Robotics, LLM |
| Zhen Jia | zhenjia1@stanford.edu | Multimodal learning, Agent system, Post-train |
| Yash Kankariya | yash.kankariya@stanford.edu | NLP, post-training, AI safety, Robotics |
| Tyler Lum | tylerlum@stanford.edu | Robotics, RL, simulation |
| Lei Shu | leishu@stanford.edu | CG, CV, AI, Robotics |
| Isha Sinha | sinhai@stanford.edu | NLP, computational social science, interpretability |
| Haotian Ye | haotianye@stanford.edu | AutoResearch, Post-train, AI for Science, Diffusion |
