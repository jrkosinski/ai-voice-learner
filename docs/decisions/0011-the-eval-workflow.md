# 0011: The Eval Runs in Actions, by Hand

Decided 2026-12-05. Running by hand only, and 20 messages by default, were the owner's choices.

## Decision

`.github/workflows/eval.yml` runs PRELUDE's benchmark when someone starts it from the Actions tab,
with the task (or both), the voice, the count, the seed and the models as inputs. Nothing triggers
it on its own: no schedule, no push, no pull request. A run draws 20 messages a task unless the
form says otherwise.

The Anthropic key is a secret of the `eval` environment, which lets only main deploy to it, and
which only this workflow's job names. The job checks for the key first. The data sets are
downloaded by a step of their own (`--fetch-only`) and saved to the cache before the benchmark runs,
which reads them with the Hub switched off. The benchmark step stops twenty minutes short of the
job's six hours. The records go up as an artifact whatever happened to the run, and the summary
goes into the job's summary page, even for a run that broke off. The records leave the articles out
(`--no-articles`); each names its source and row, and a fingerprint of the article that says
whether the row still finds it.

## Why

- Every run spends the owner's money; one that runs only when started spends only when someone
  means it to. A schedule can come once the learner changes from week to week
- 20 messages show the whole run working and what a message costs, for a small part of the 200 the
  paper drew
- A key in an environment that only main may deploy to can't be read from a branch: not by a pull
  request's CI, and not by a workflow changed on the branch and dispatched from it. A fork's pull
  request never sees it
- The data sets take minutes to download and never change. Saving them before the benchmark keeps
  them for the next run even when this one fails
- A run that times out or is cancelled has paid for every message it finished
- Artifacts on a public repo are public. The articles belong to CNN, the Daily Mail, IMDb's
  reviewers and the rest; the source and the row find each again in the data set

## Consequences

- The `eval` environment, its rule and its key are set up by hand once; `eval/README.md` has the
  commands. Until the key is there, a run fails at its first step
- A full run with a voice may take most of the six hours GitHub allows a job
- The cache holds a few gigabytes of data sets, part of the repo's allowance
