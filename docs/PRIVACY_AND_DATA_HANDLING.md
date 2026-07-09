# Privacy and Data Handling

## Public-tree policy

- Repository fixtures must be fictional, clearly marked as synthetic, and free of direct identifiers.
- Runtime FAISS indexes, metadata JSONL, temporary stores, uploaded documents, and model caches are ignored by Git.
- CI checks tracked text, PDF, and DOCX content for common direct identifiers and rejects committed runtime retrieval data.

## Historical residual

Earlier public commits may still contain a previously tracked real-world sample document and derived retrieval artifacts. Removing those files from the current tree does not erase immutable Git history, forks, clones, or external caches. This change intentionally does not rewrite shared history.

If complete historical removal is required, the repository owner must coordinate a separate history rewrite, force-push, collaborator re-clone, and cache/fork follow-up. That operation should be reviewed before execution because it changes commit identities for every consumer.

No credential is required by this local prototype. If a future deployment introduces secrets, store them outside Git and rotate any value that is ever committed.
