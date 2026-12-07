"""Mining a writer's past edits out of a git repo's history, into a private eval set.

The repo is one where a model drafts Markdown documents, each draft is committed, and the writer
then edits it in place: the loop the owner's `learn-tone` skill runs. The history doesn't say who
wrote what; code sorts it. `edits` keeps the changes that only swap or cut words in a paragraph;
`patterns` reads the pairs a person curated by hand; `sanitize` keeps named terms out of all of it;
`git` reads the history; `mine` puts them together. Nothing here holds any repo's content.
"""
